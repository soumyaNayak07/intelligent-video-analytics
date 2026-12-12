"""ByteTrack object tracking for existing Stage 2 PostgreSQL detections."""

from __future__ import annotations

import argparse
import logging
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np
from dotenv import load_dotenv
from sqlalchemy.engine import Engine
from sqlalchemy.exc import SQLAlchemyError

from src.database.database import (
    get_continuous_tracking_videos,
    get_detections_for_frame,
    get_engine,
    get_tracking_frame_rows,
    get_tracking_video_rows,
    record_continuous_tracking_failure,
    record_video_tracking_failure,
    replace_continuous_tracking,
    replace_video_tracking,
    test_connection,
    verify_continuous_tracking_schema,
    verify_tracking_schema,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
TRACK_NAMESPACE = uuid.UUID("f4e66ec2-c1cc-4f36-ae4f-1dfd5a1c7f30")
logger = logging.getLogger("object_tracking")


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def setup_logging(log_dir: Path, level: str = "INFO") -> Path:
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"tracking_{utc_now().strftime('%Y%m%d_%H%M%S')}.log"
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
    )
    root = logging.getLogger()
    root.setLevel(numeric_level)
    root.handlers.clear()
    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setFormatter(formatter)
    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    root.addHandler(file_handler)
    root.addHandler(stream_handler)
    return log_path


def load_tracking_config(env_file: Path | None = None) -> dict[str, Any]:
    load_dotenv(env_file or (PROJECT_ROOT / ".env"))
    try:
        high = float(os.getenv("BYTETRACK_HIGH_THRESH", "0.25"))
        low = float(os.getenv("BYTETRACK_LOW_THRESH", "0.10"))
        new_track = float(os.getenv("BYTETRACK_NEW_TRACK_THRESH", "0.25"))
        match = float(os.getenv("BYTETRACK_MATCH_THRESH", "0.8"))
        buffer = int(os.getenv("BYTETRACK_TRACK_BUFFER", "30"))
        stride = int(os.getenv("CONTINUOUS_TRACK_FRAME_STRIDE", "1"))
        continuous_confidence = float(
            os.getenv("CONTINUOUS_TRACK_CONFIDENCE", os.getenv("YOLO_CONFIDENCE", "0.25"))
        )
        continuous_image_size = int(
            os.getenv("CONTINUOUS_TRACK_IMAGE_SIZE", os.getenv("YOLO_IMAGE_SIZE", "640"))
        )
    except ValueError:
        raise ValueError(
            "ByteTrack threshold and buffer settings must contain valid numbers."
        ) from None
    if not 0 <= low <= 1 or not 0 <= high <= 1 or not 0 <= new_track <= 1:
        raise ValueError("ByteTrack thresholds must be between 0 and 1.")
    if buffer < 1:
        raise ValueError("BYTETRACK_TRACK_BUFFER must be at least 1.")
    if stride < 1:
        raise ValueError("CONTINUOUS_TRACK_FRAME_STRIDE must be at least 1.")
    if not 0 <= continuous_confidence <= 1:
        raise ValueError("CONTINUOUS_TRACK_CONFIDENCE must be between 0 and 1.")
    if continuous_image_size < 32:
        raise ValueError("CONTINUOUS_TRACK_IMAGE_SIZE must be at least 32.")

    reprocess_raw = os.getenv("REPROCESS_TRACKING", "false")
    return {
        "track_high_thresh": high,
        "track_low_thresh": low,
        "new_track_thresh": new_track,
        "match_thresh": match,
        "track_buffer": buffer,
        "fuse_score": True,
        "stride": stride,
        "continuous_confidence": continuous_confidence,
        "continuous_image_size": continuous_image_size,
        "model_name": os.getenv("YOLO_MODEL", "yolo11n.pt").strip() or "yolo11n.pt",
        "device": os.getenv("YOLO_DEVICE", "cpu").strip() or "cpu",
        "reprocess": reprocess_raw.strip().lower() in {"1", "true", "yes", "y"},
        "log_level": os.getenv("LOG_LEVEL", "INFO").upper(),
    }


def create_bytetrack_tracker(config: dict[str, Any]) -> Any:
    """Create one Ultralytics BYTETracker instance for a video."""
    from ultralytics.trackers.byte_tracker import BYTETracker

    args = SimpleNamespace(
        track_high_thresh=config["track_high_thresh"],
        track_low_thresh=config["track_low_thresh"],
        new_track_thresh=config["new_track_thresh"],
        track_buffer=config["track_buffer"],
        match_thresh=config["match_thresh"],
        fuse_score=config["fuse_score"],
    )
    return BYTETracker(args)


def make_track_id(video_id: str, tracker_id: int) -> str:
    return str(uuid.uuid5(TRACK_NAMESPACE, f"{video_id}:track:{tracker_id}"))


def make_tracked_detection_id(
    frame_id: str,
    detection_id: str,
    tracker_id: int,
) -> str:
    return str(
        uuid.uuid5(
            TRACK_NAMESPACE,
            f"{frame_id}:detection:{detection_id}:track:{tracker_id}",
        )
    )


def decimal_to_float(value: Any) -> float:
    if value is None:
        return 0.0
    return float(value)


def detections_to_ultralytics_boxes(
    detections: list[dict[str, Any]],
    orig_shape: tuple[int, int],
) -> tuple[Any, list[dict[str, Any]]]:
    """Convert PostgreSQL detections to Ultralytics Boxes without YOLO inference."""
    from ultralytics.engine.results import Boxes

    if not detections:
        tensor = np.empty((0, 6), dtype=np.float32)
        return Boxes(tensor, orig_shape), detections

    rows = []
    for detection in detections:
        rows.append(
            [
                decimal_to_float(detection["x1"]),
                decimal_to_float(detection["y1"]),
                decimal_to_float(detection["x2"]),
                decimal_to_float(detection["y2"]),
                decimal_to_float(detection["confidence"]),
                int(detection["class_id"]),
            ]
        )
    tensor = np.asarray(rows, dtype=np.float32)
    return Boxes(tensor, orig_shape), detections


def update_tracker(
    tracker: Any,
    detections: list[dict[str, Any]],
    frame_image: Any | None,
) -> list[dict[str, Any]]:
    """Run one ByteTrack update and return database-ready tracked observations."""
    if frame_image is None:
        orig_shape = (1000, 1000)
    else:
        orig_shape = (int(frame_image.shape[0]), int(frame_image.shape[1]))

    boxes, ordered_detections = detections_to_ultralytics_boxes(
        detections,
        orig_shape,
    )
    tracked = tracker.update(boxes, img=frame_image)
    if tracked is None or len(tracked) == 0:
        return []

    observations: list[dict[str, Any]] = []
    for row in np.asarray(tracked):
        x1, y1, x2, y2, tracker_id, score, class_id, detection_idx = row
        idx = int(detection_idx)
        if idx < 0 or idx >= len(ordered_detections):
            continue
        original = ordered_detections[idx]
        observations.append(
            {
                "tracker_id": int(tracker_id),
                "class_id": int(class_id),
                "class_name": str(original["class_name"]),
                "detection_id": str(original["detection_id"]),
                "confidence": round(decimal_to_float(original["confidence"]), 4),
                "score": round(float(score), 4),
                "x1": round(float(x1), 4),
                "y1": round(float(y1), 4),
                "x2": round(float(x2), 4),
                "y2": round(float(y2), 4),
            }
        )
    return observations


def update_track_summary(
    summaries: dict[int, dict[str, Any]],
    video_id: str,
    frame_timestamp: float,
    observations: list[dict[str, Any]],
) -> None:
    """Merge tracked observations into aggregate track rows."""
    for observation in observations:
        tracker_id = observation["tracker_id"]
        if tracker_id not in summaries:
            summaries[tracker_id] = {
                "track_id": make_track_id(video_id, tracker_id),
                "video_id": video_id,
                "tracker_id": tracker_id,
                "class_id": observation["class_id"],
                "class_name": observation["class_name"],
                "first_seen_timestamp": frame_timestamp,
                "last_seen_timestamp": frame_timestamp,
                "total_detections": 0,
                "created_at": utc_now(),
            }
        summary = summaries[tracker_id]
        summary["first_seen_timestamp"] = min(
            summary["first_seen_timestamp"],
            frame_timestamp,
        )
        summary["last_seen_timestamp"] = max(
            summary["last_seen_timestamp"],
            frame_timestamp,
        )
        summary["total_detections"] += 1


def validate_tracking_frame(frame_row: dict[str, Any]) -> tuple[Any | None, str | None]:
    frame_path = Path(str(frame_row["frame_path"]))
    if not frame_path.is_file():
        return None, f"Missing extracted frame image: {frame_path}"
    image = cv2.imread(str(frame_path), cv2.IMREAD_COLOR)
    if image is None:
        return None, f"OpenCV could not read the frame image: {frame_path}"
    return image, None


def run_tracking_for_video(
    engine: Engine,
    video_row: dict[str, Any],
    config: dict[str, Any],
) -> dict[str, Any]:
    """Track all chronological Stage 1 frames for one video."""
    video_id = str(video_row["video_id"])
    tracker = create_bytetrack_tracker(config)
    frame_rows = get_tracking_frame_rows(engine, video_id)

    track_summaries: dict[int, dict[str, Any]] = {}
    tracked_records: list[dict[str, Any]] = []
    frame_status_records: list[dict[str, Any]] = []

    for frame_row in frame_rows:
        frame_id = str(frame_row["frame_id"])
        frame_timestamp = round(decimal_to_float(frame_row["timestamp_seconds"]), 4)
        image, frame_error = validate_tracking_frame(frame_row)

        if frame_error:
            logger.error("Tracking frame %s failed: %s", frame_id, frame_error)
            frame_status_records.append(
                {
                    "frame_id": frame_id,
                    "video_id": video_id,
                    "processing_status": "failed",
                    "tracked_object_count": 0,
                    "processing_timestamp": utc_now(),
                    "error_message": frame_error[:5000],
                }
            )
            empty_detections = get_detections_for_frame(engine, frame_id)
            try:
                update_tracker(tracker, [], image)
            except Exception:
                logger.exception("ByteTrack could not advance for missing frame %s.", frame_id)
            del empty_detections
            continue

        detections = get_detections_for_frame(engine, frame_id)
        try:
            observations = update_tracker(tracker, detections, image)
            update_track_summary(
                track_summaries,
                video_id,
                frame_timestamp,
                observations,
            )

            created_at = utc_now()
            for observation in observations:
                tracker_id = observation["tracker_id"]
                summary = track_summaries[tracker_id]
                tracked_records.append(
                    {
                        "tracked_detection_id": make_tracked_detection_id(
                            frame_id,
                            observation["detection_id"],
                            tracker_id,
                        ),
                        "track_id": summary["track_id"],
                        "video_id": video_id,
                        "frame_id": frame_id,
                        "detection_id": observation["detection_id"],
                        "tracker_id": tracker_id,
                        "frame_timestamp": frame_timestamp,
                        "x1": observation["x1"],
                        "y1": observation["y1"],
                        "x2": observation["x2"],
                        "y2": observation["y2"],
                        "confidence": observation["confidence"],
                        "created_at": created_at,
                    }
                )

            frame_status_records.append(
                {
                    "frame_id": frame_id,
                    "video_id": video_id,
                    "processing_status": "success",
                    "tracked_object_count": len(observations),
                    "processing_timestamp": created_at,
                    "error_message": None,
                }
            )
            logger.info(
                "Tracked frame %s (%s): %s object(s).",
                frame_row["frame_number"],
                frame_id,
                len(observations),
            )
        except Exception as exc:
            logger.exception("Tracking failed for frame %s.", frame_id)
            frame_status_records.append(
                {
                    "frame_id": frame_id,
                    "video_id": video_id,
                    "processing_status": "failed",
                    "tracked_object_count": 0,
                    "processing_timestamp": utc_now(),
                    "error_message": str(exc)[:5000],
                }
            )
        finally:
            del image

    replace_video_tracking(
        engine,
        video_id,
        list(track_summaries.values()),
        tracked_records,
        frame_status_records,
    )
    return {
        "video_id": video_id,
        "processed_frames": sum(
            1
            for row in frame_status_records
            if row["processing_status"] == "success"
        ),
        "failed_frames": sum(
            1
            for row in frame_status_records
            if row["processing_status"] == "failed"
        ),
        "unique_tracks": len(track_summaries),
        "tracked_detections": len(tracked_records),
    }


def run_sparse_tracking_pipeline(
    project_root: Path | None = None,
    reprocess: bool | None = None,
    video_id: str | None = None,
    engine: Engine | None = None,
) -> dict[str, Any]:
    root = project_root or PROJECT_ROOT
    config = load_tracking_config(root / ".env")
    do_reprocess = config["reprocess"] if reprocess is None else reprocess
    db_engine = engine or get_engine(root / ".env")

    if not test_connection(db_engine):
        raise RuntimeError("Could not connect to PostgreSQL. Check .env credentials.")
    verify_tracking_schema(db_engine)

    videos = get_tracking_video_rows(
        db_engine,
        reprocess=do_reprocess,
        video_id=video_id,
    )
    summary = {
        "found": len(videos),
        "processed_videos": 0,
        "failed_videos": 0,
        "processed_frames": 0,
        "failed_frames": 0,
        "unique_tracks": 0,
        "tracked_detections": 0,
        "skipped_videos": 0,
    }
    logger.info(
        "Tracking pipeline found %s applicable video(s); reprocess=%s.",
        len(videos),
        do_reprocess,
    )

    for video_row in videos:
        try:
            result = run_tracking_for_video(db_engine, video_row, config)
            summary["processed_videos"] += 1
            summary["processed_frames"] += result["processed_frames"]
            summary["failed_frames"] += result["failed_frames"]
            summary["unique_tracks"] += result["unique_tracks"]
            summary["tracked_detections"] += result["tracked_detections"]
        except (SQLAlchemyError, RuntimeError, ValueError) as exc:
            logger.exception("Tracking failed for video %s.", video_row["video_id"])
            record_video_tracking_failure(
                db_engine,
                str(video_row["video_id"]),
                str(exc),
            )
            summary["failed_videos"] += 1
        except Exception as exc:  # noqa: BLE001 - isolate one video
            logger.exception("Unexpected tracking error for video %s.", video_row["video_id"])
            record_video_tracking_failure(
                db_engine,
                str(video_row["video_id"]),
                str(exc),
            )
            summary["failed_videos"] += 1

    logger.info(
        "Tracking pipeline completed. found=%s processed_videos=%s "
        "failed_videos=%s processed_frames=%s failed_frames=%s "
        "unique_tracks=%s tracked_detections=%s",
        summary["found"],
        summary["processed_videos"],
        summary["failed_videos"],
        summary["processed_frames"],
        summary["failed_frames"],
        summary["unique_tracks"],
        summary["tracked_detections"],
    )
    return summary


CONTINUOUS_TRACK_NAMESPACE = uuid.UUID("91bd37e1-0f29-4ef4-b3e2-8f3f3fdb2d7a")


def make_continuous_track_id(video_id: str, tracker_id: int) -> str:
    return str(
        uuid.uuid5(
            CONTINUOUS_TRACK_NAMESPACE,
            f"{video_id}:continuous-track:{tracker_id}",
        )
    )


def make_continuous_observation_id(
    video_id: str,
    frame_number: int,
    tracker_id: int,
) -> str:
    return str(
        uuid.uuid5(
            CONTINUOUS_TRACK_NAMESPACE,
            f"{video_id}:frame:{frame_number}:track:{tracker_id}",
        )
    )


def load_tracking_model(model_name: str, device: str) -> Any:
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError(
            "Ultralytics is not installed. Run "
            "python -m pip install -r requirements.txt."
        ) from exc
    logger.info("Loading continuous YOLO model %s on device=%s.", model_name, device)
    model = YOLO(model_name)
    if hasattr(model, "to"):
        model.to(device)
    return model


def detect_and_track_frame(
    model: Any,
    tracker: Any,
    frame: Any,
    config: dict[str, Any],
) -> list[dict[str, Any]]:
    from ultralytics.engine.results import Boxes

    predictions = model.predict(
        source=frame,
        conf=config["continuous_confidence"],
        imgsz=config["continuous_image_size"],
        device=config["device"],
        verbose=False,
    )
    if not predictions:
        tracked = tracker.update(
            Boxes(np.empty((0, 6), dtype=np.float32), frame.shape[:2]),
            img=frame,
        )
        return []

    result = predictions[0]
    boxes_result = getattr(result, "boxes", None)
    names = getattr(result, "names", {})
    names = names if isinstance(names, dict) else {}

    detections: list[dict[str, Any]] = []
    rows: list[list[float]] = []
    if boxes_result is not None and len(boxes_result) > 0:
        for box in boxes_result:
            xyxy = box.xyxy[0]
            if hasattr(xyxy, "detach"):
                xyxy = xyxy.detach()
            if hasattr(xyxy, "cpu"):
                xyxy = xyxy.cpu()
            if hasattr(xyxy, "numpy"):
                xyxy = xyxy.numpy()

            confidence = box.conf[0]
            class_id = box.cls[0]
            if hasattr(confidence, "detach"):
                confidence = confidence.detach()
            if hasattr(confidence, "cpu"):
                confidence = confidence.cpu()
            if hasattr(confidence, "numpy"):
                confidence = confidence.numpy()
            if hasattr(class_id, "detach"):
                class_id = class_id.detach()
            if hasattr(class_id, "cpu"):
                class_id = class_id.cpu()
            if hasattr(class_id, "numpy"):
                class_id = class_id.numpy()

            x1, y1, x2, y2 = (float(value) for value in xyxy)
            confidence_value = float(np.asarray(confidence).reshape(-1)[0])
            class_value = int(np.asarray(class_id).reshape(-1)[0])
            detections.append(
                {
                    "class_id": class_value,
                    "class_name": str(names.get(class_value, f"class_{class_value}")),
                    "confidence": round(confidence_value, 4),
                }
            )
            rows.append([x1, y1, x2, y2, confidence_value, class_value])

    tensor = (
        np.asarray(rows, dtype=np.float32)
        if rows
        else np.empty((0, 6), dtype=np.float32)
    )
    ultralytics_boxes = Boxes(tensor, frame.shape[:2])
    tracked = tracker.update(ultralytics_boxes, img=frame)
    if tracked is None or len(tracked) == 0:
        return []

    observations: list[dict[str, Any]] = []
    for row in np.asarray(tracked):
        x1, y1, x2, y2, tracker_id, score, class_id, detection_idx = row
        idx = int(detection_idx)
        if idx < 0 or idx >= len(detections):
            continue
        detection = detections[idx]
        observations.append(
            {
                "tracker_id": int(tracker_id),
                "class_id": int(class_id),
                "class_name": detection["class_name"],
                "confidence": round(float(score), 4),
                "x1": round(float(x1), 4),
                "y1": round(float(y1), 4),
                "x2": round(float(x2), 4),
                "y2": round(float(y2), 4),
            }
        )
    return observations


def draw_continuous_tracking(
    frame: Any,
    observations: list[dict[str, Any]],
) -> Any:
    annotated = frame.copy()
    for observation in observations:
        x1 = int(round(observation["x1"]))
        y1 = int(round(observation["y1"]))
        x2 = int(round(observation["x2"]))
        y2 = int(round(observation["y2"]))
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
        label = (
            f"ID {observation['tracker_id']} "
            f"{observation['class_name']} "
            f"{observation['confidence']:.2f}"
        )
        cv2.putText(
            annotated,
            label,
            (x1, max(20, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            1,
            cv2.LINE_AA,
        )
    return annotated


def run_continuous_tracking_for_video(
    engine: Engine,
    video_row: dict[str, Any],
    model: Any,
    config: dict[str, Any],
    project_root: Path,
) -> dict[str, Any]:
    video_id = str(video_row["video_id"])
    video_path = Path(str(video_row["video_path"]))
    if not video_path.is_file():
        raise FileNotFoundError(f"Original video does not exist: {video_path}")

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        capture.release()
        raise ValueError(f"OpenCV could not open the original video: {video_path}")

    fps = float(capture.get(cv2.CAP_PROP_FPS) or 0)
    if fps <= 0:
        fps = float(video_row.get("fps") or 30)
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    reported_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if width <= 0 or height <= 0:
        capture.release()
        raise ValueError(f"Invalid video dimensions for {video_path}")

    output_dir = project_root / "data" / "processed" / "tracking" / video_id
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{video_path.stem}_tracked.mp4"
    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    if not writer.isOpened():
        capture.release()
        raise RuntimeError(f"Could not create annotated output video: {output_path}")

    tracker = create_bytetrack_tracker(config)
    track_summaries: dict[int, dict[str, Any]] = {}
    observation_records: list[dict[str, Any]] = []
    frame_number = 0
    processed_frames = 0
    total_frames = 0

    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            total_frames = frame_number + 1

            if frame_number % config["stride"] == 0:
                observations = detect_and_track_frame(model, tracker, frame, config)
                timestamp = round(frame_number / fps, 4)
                annotated = draw_continuous_tracking(frame, observations)
                writer.write(annotated)
                processed_frames += 1

                created_at = utc_now()
                for observation in observations:
                    tracker_id = observation["tracker_id"]
                    if tracker_id not in track_summaries:
                        track_summaries[tracker_id] = {
                            "continuous_track_id": make_continuous_track_id(
                                video_id,
                                tracker_id,
                            ),
                            "video_id": video_id,
                            "tracker_id": tracker_id,
                            "class_id": observation["class_id"],
                            "class_name": observation["class_name"],
                            "first_frame_number": frame_number,
                            "last_frame_number": frame_number,
                            "first_seen_timestamp": timestamp,
                            "last_seen_timestamp": timestamp,
                            "total_observations": 0,
                            "created_at": created_at,
                            "updated_at": created_at,
                        }
                    summary = track_summaries[tracker_id]
                    summary["first_frame_number"] = min(
                        summary["first_frame_number"],
                        frame_number,
                    )
                    summary["last_frame_number"] = max(
                        summary["last_frame_number"],
                        frame_number,
                    )
                    summary["first_seen_timestamp"] = min(
                        summary["first_seen_timestamp"],
                        timestamp,
                    )
                    summary["last_seen_timestamp"] = max(
                        summary["last_seen_timestamp"],
                        timestamp,
                    )
                    summary["total_observations"] += 1
                    summary["updated_at"] = created_at

                    observation_records.append(
                        {
                            "observation_id": make_continuous_observation_id(
                                video_id,
                                frame_number,
                                tracker_id,
                            ),
                            "continuous_track_id": summary["continuous_track_id"],
                            "video_id": video_id,
                            "frame_number": frame_number,
                            "timestamp_seconds": timestamp,
                            "tracker_id": tracker_id,
                            "class_id": observation["class_id"],
                            "class_name": observation["class_name"],
                            "confidence": observation["confidence"],
                            "x1": observation["x1"],
                            "y1": observation["y1"],
                            "x2": observation["x2"],
                            "y2": observation["y2"],
                            "created_at": created_at,
                        }
                    )
                del annotated
            else:
                writer.write(frame)

            if processed_frames == 1 or processed_frames % 25 == 0:
                logger.info(
                    "Continuous tracking %s: processed frame %s (stride=%s).",
                    video_row["video_name"],
                    frame_number,
                    config["stride"],
                )
            del frame
            frame_number += 1
    finally:
        capture.release()
        writer.release()

    if reported_count > 0:
        total_frames = max(total_frames, reported_count)

    status_record = {
        "video_id": video_id,
        "processing_status": "success",
        "total_frames": total_frames,
        "frames_processed": processed_frames,
        "frame_stride": config["stride"],
        "fps": round(fps, 4),
        "confidence": round(config["continuous_confidence"], 4),
        "image_size": config["continuous_image_size"],
        "unique_track_count": len(track_summaries),
        "observation_count": len(observation_records),
        "output_video_path": str(output_path.resolve()),
        "processing_timestamp": utc_now(),
        "error_message": None,
    }
    replace_continuous_tracking(
        engine,
        video_id,
        list(track_summaries.values()),
        observation_records,
        status_record,
    )
    return {
        "video_id": video_id,
        "total_frames": total_frames,
        "frames_processed": processed_frames,
        "unique_tracks": len(track_summaries),
        "observations": len(observation_records),
        "output_video": str(output_path.resolve()),
    }


def run_tracking_pipeline(
    project_root: Path | None = None,
    reprocess: bool | None = None,
    video_id: str | None = None,
    engine: Engine | None = None,
) -> dict[str, Any]:
    root = project_root or PROJECT_ROOT
    config = load_tracking_config(root / ".env")
    do_reprocess = config["reprocess"] if reprocess is None else reprocess
    db_engine = engine or get_engine(root / ".env")

    if not test_connection(db_engine):
        raise RuntimeError("Could not connect to PostgreSQL. Check .env credentials.")
    verify_continuous_tracking_schema(db_engine)

    videos = get_continuous_tracking_videos(
        db_engine,
        reprocess=do_reprocess,
        video_id=video_id,
    )
    summary = {
        "found": len(videos),
        "processed_videos": 0,
        "failed_videos": 0,
        "total_frames": 0,
        "frames_processed": 0,
        "unique_tracks": 0,
        "observations": 0,
    }
    if not videos:
        logger.info("No videos require continuous tracking.")
        return summary

    model = load_tracking_model(config["model_name"], config["device"])
    for video_row in videos:
        try:
            result = run_continuous_tracking_for_video(
                db_engine,
                video_row,
                model,
                config,
                root,
            )
            summary["processed_videos"] += 1
            summary["total_frames"] += result["total_frames"]
            summary["frames_processed"] += result["frames_processed"]
            summary["unique_tracks"] += result["unique_tracks"]
            summary["observations"] += result["observations"]
            logger.info(
                "Continuous tracking completed for %s: output=%s",
                video_row["video_name"],
                result["output_video"],
            )
        except Exception as exc:
            logger.exception("Continuous tracking failed for video %s.", video_row["video_name"])
            fps = decimal_to_float(video_row.get("fps") or 30)
            record_continuous_tracking_failure(
                db_engine,
                str(video_row["video_id"]),
                {
                    "video_id": str(video_row["video_id"]),
                    "total_frames": int(video_row.get("total_frames") or 0),
                    "frames_processed": 0,
                    "frame_stride": config["stride"],
                    "fps": round(fps, 4),
                    "confidence": round(config["continuous_confidence"], 4),
                    "image_size": config["continuous_image_size"],
                    "processing_timestamp": utc_now(),
                    "error_message": str(exc)[:5000],
                },
            )
            summary["failed_videos"] += 1

    logger.info(
        "Continuous tracking completed. found=%s processed_videos=%s "
        "failed_videos=%s total_frames=%s frames_processed=%s "
        "unique_tracks=%s observations=%s",
        summary["found"],
        summary["processed_videos"],
        summary["failed_videos"],
        summary["total_frames"],
        summary["frames_processed"],
        summary["unique_tracks"],
        summary["observations"],
    )
    return summary


def parse_args() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Stage 3 continuous ByteTrack tracking for original videos."
    )
    parser.add_argument(
        "--reprocess",
        action="store_true",
        help="Replace Stage 3 tracking results for selected/applicable videos.",
    )
    parser.add_argument(
        "--video-id",
        default=None,
        help="Process only this UUID video_id.",
    )
    return parser


def main() -> int:
    args = parse_args().parse_args()
    config = load_tracking_config()
    log_path = setup_logging(PROJECT_ROOT / "logs", config["log_level"])
    logger.info("Tracking pipeline start. Log file: %s", log_path)
    try:
        run_tracking_pipeline(
            reprocess=True if args.reprocess else None,
            video_id=args.video_id,
        )
        logger.info("Tracking pipeline finished.")
        return 0
    except Exception:
        logger.exception("Tracking pipeline stopped because of an unrecoverable error.")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
