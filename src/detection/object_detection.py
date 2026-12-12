"""Stage 2 YOLO object detection for Stage 1 extracted frames."""

from __future__ import annotations

import argparse
import logging
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
from dotenv import load_dotenv
from sqlalchemy.engine import Engine
from sqlalchemy.exc import SQLAlchemyError

from src.database.database import (
    get_engine,
    get_unprocessed_frame_rows,
    record_frame_detection_failure,
    replace_frame_detections,
    test_connection,
    verify_detection_schema,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DETECTION_NAMESPACE = uuid.UUID("2d8e16c9-7f58-4d32-a02e-6de7c9a2d4f1")
logger = logging.getLogger("object_detection")


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def setup_logging(log_dir: Path, level: str = "INFO") -> Path:
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"detection_{utc_now().strftime('%Y%m%d_%H%M%S')}.log"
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


def load_detection_config(env_file: Path | None = None) -> dict[str, Any]:
    load_dotenv(env_file or (PROJECT_ROOT / ".env"))
    try:
        confidence = float(os.getenv("YOLO_CONFIDENCE", "0.25"))
        image_size = int(os.getenv("YOLO_IMAGE_SIZE", "640"))
    except ValueError:
        raise ValueError(
            "YOLO_CONFIDENCE must be numeric and YOLO_IMAGE_SIZE must be an integer."
        ) from None
    if confidence < 0 or confidence > 1:
        raise ValueError("YOLO_CONFIDENCE must be between 0 and 1.")
    if image_size < 32:
        raise ValueError("YOLO_IMAGE_SIZE must be at least 32.")

    reprocess_raw = os.getenv("REPROCESS_DETECTION_FRAMES", "false")
    return {
        "model_name": os.getenv("YOLO_MODEL", "yolo11n.pt").strip() or "yolo11n.pt",
        "confidence": confidence,
        "image_size": image_size,
        "device": os.getenv("YOLO_DEVICE", "cpu").strip() or "cpu",
        "reprocess": reprocess_raw.strip().lower() in {"1", "true", "yes", "y"},
        "log_level": os.getenv("LOG_LEVEL", "INFO").upper(),
    }


def load_yolo_model(model_name: str, device: str) -> Any:
    """Load one Ultralytics YOLO model once per pipeline run."""
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError(
            "Ultralytics is not installed. Run "
            "python -m pip install -r requirements.txt."
        ) from exc

    logger.info("Loading YOLO model %s on device=%s.", model_name, device)
    model = YOLO(model_name)
    if hasattr(model, "to"):
        model.to(device)
    return model


def load_frame_image(frame_path: str) -> Any:
    path = Path(frame_path)
    if not path.is_file():
        raise FileNotFoundError(f"Extracted frame image does not exist: {path}")
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"OpenCV could not read the frame image: {path}")
    return image


def make_detection_id(
    frame_id: str,
    class_id: int,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
) -> str:
    identity = (
        f"{frame_id}:{class_id}:{x1:.1f}:{y1:.1f}:{x2:.1f}:{y2:.1f}"
    )
    return str(uuid.uuid5(DETECTION_NAMESPACE, identity))


def convert_detection_result(
    frame_row: dict[str, Any],
    result: Any,
    detection_timestamp: datetime,
) -> list[dict[str, Any]]:
    """Convert one YOLO result into database-ready detection dictionaries."""
    boxes = getattr(result, "boxes", None)
    if boxes is None:
        return []

    names = getattr(result, "names", None)
    model_names = names if isinstance(names, dict) else {}

    def as_numpy(value: Any) -> Any:
        if hasattr(value, "detach"):
            value = value.detach()
        if hasattr(value, "cpu"):
            value = value.cpu()
        if hasattr(value, "numpy"):
            value = value.numpy()
        return value

    def first_float(value: Any) -> float:
        array_value = as_numpy(value)
        try:
            return float(array_value.reshape(-1)[0])
        except AttributeError:
            return float(array_value)

    records: list[dict[str, Any]] = []
    for box in boxes:
        xyxy = as_numpy(box.xyxy[0])
        confidence_tensor = as_numpy(box.conf[0])
        class_tensor = as_numpy(box.cls[0])

        x1, y1, x2, y2 = (float(value) for value in xyxy)
        confidence = first_float(confidence_tensor)
        class_id = int(first_float(class_tensor))
        class_name = str(model_names.get(class_id, f"class_{class_id}"))

        records.append(
            {
                "detection_id": make_detection_id(
                    str(frame_row["frame_id"]),
                    class_id,
                    x1,
                    y1,
                    x2,
                    y2,
                ),
                "video_id": str(frame_row["video_id"]),
                "frame_id": str(frame_row["frame_id"]),
                "class_id": class_id,
                "class_name": class_name[:128],
                "confidence": round(confidence, 4),
                "x1": round(x1, 4),
                "y1": round(y1, 4),
                "x2": round(x2, 4),
                "y2": round(y2, 4),
                "detection_timestamp": detection_timestamp,
            }
        )
    return records


def draw_detections(
    image: Any,
    detection_records: list[dict[str, Any]],
) -> Any:
    """Draw boxes and labels on a copy of the original frame."""
    annotated = image.copy()
    for record in detection_records:
        x1, y1, x2, y2 = (
            int(round(record["x1"])),
            int(round(record["y1"])),
            int(round(record["x2"])),
            int(round(record["y2"])),
        )
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
        label = f"{record['class_name']} {record['confidence']:.2f}"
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


def save_annotated_image(
    frame_row: dict[str, Any],
    annotated_image: Any,
    output_root: Path,
) -> Path:
    video_dir = output_root / str(frame_row["video_id"])
    video_dir.mkdir(parents=True, exist_ok=True)
    frame_number = int(frame_row["frame_number"])
    output_path = video_dir / f"{frame_row['frame_id']}_frame_{frame_number:08d}.jpg"
    if not cv2.imwrite(str(output_path), annotated_image):
        raise IOError(f"Failed to save annotated frame: {output_path}")
    return output_path.resolve()


def run_detection_for_frame(
    model: Any,
    frame_row: dict[str, Any],
    engine: Engine,
    output_root: Path,
    confidence: float,
    image_size: int,
    device: str,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "frame_id": str(frame_row["frame_id"]),
        "detections": 0,
        "success": False,
        "annotated_path": None,
        "error": None,
    }
    try:
        image = load_frame_image(str(frame_row["frame_path"]))
        predictions = model.predict(
            source=image,
            conf=confidence,
            imgsz=image_size,
            device=device,
            verbose=False,
        )
        if not predictions:
            raise RuntimeError("YOLO returned no prediction result.")

        result_model_names = getattr(predictions[0], "names", None)
        if isinstance(result_model_names, dict):
            predictions[0].names = result_model_names

        timestamp = utc_now()
        detections = convert_detection_result(frame_row, predictions[0], timestamp)
        annotated = draw_detections(image, detections)
        output_path = save_annotated_image(frame_row, annotated, output_root)

        replace_frame_detections(engine, frame_row, detections)
        del image
        del annotated
        del predictions

        result["detections"] = len(detections)
        result["success"] = True
        result["annotated_path"] = str(output_path)
        logger.info(
            "Processed frame %s: %s object(s), annotated=%s",
            frame_row["frame_id"],
            len(detections),
            output_path,
        )
        return result
    except (SQLAlchemyError, OSError, ValueError, RuntimeError, IOError) as exc:
        logger.exception("Detection failed for frame %s.", frame_row["frame_id"])
        result["error"] = str(exc)
        try:
            record_frame_detection_failure(engine, frame_row, str(exc))
        except SQLAlchemyError:
            logger.exception(
                "Could not record detection failure for frame %s.",
                frame_row["frame_id"],
            )
        return result
    except Exception as exc:  # noqa: BLE001 - isolate one frame from the batch
        logger.exception("Unexpected detection error for frame %s.", frame_row["frame_id"])
        result["error"] = str(exc)
        try:
            record_frame_detection_failure(engine, frame_row, str(exc))
        except SQLAlchemyError:
            logger.exception(
                "Could not record detection failure for frame %s.",
                frame_row["frame_id"],
            )
        return result


def run_detection_pipeline(
    project_root: Path | None = None,
    reprocess: bool | None = None,
    engine: Engine | None = None,
    model: Any | None = None,
) -> dict[str, Any]:
    root = project_root or PROJECT_ROOT
    config = load_detection_config(root / ".env")
    do_reprocess = config["reprocess"] if reprocess is None else reprocess
    output_root = root / "data" / "processed" / "detections"
    output_root.mkdir(parents=True, exist_ok=True)

    summary = {
        "found": 0,
        "processed": 0,
        "skipped": 0,
        "failed": 0,
        "detections": 0,
        "annotated": 0,
    }

    db_engine = engine or get_engine(root / ".env")
    if not test_connection(db_engine):
        raise RuntimeError(
            "Could not connect to PostgreSQL. Check .env credentials."
        )
    verify_detection_schema(db_engine)

    frames = get_unprocessed_frame_rows(db_engine, reprocess=do_reprocess)
    summary["found"] = len(frames)
    logger.info(
        "Detection pipeline found %s unprocessed frame(s); reprocess=%s.",
        len(frames),
        do_reprocess,
    )
    if not frames:
        logger.info("No frames require Stage 2 detection.")
        return summary

    active_model = model or load_yolo_model(config["model_name"], config["device"])

    for frame_row in frames:
        frame_path = Path(str(frame_row["frame_path"]))
        if not frame_path.is_file():
            logger.error("Missing extracted frame image: %s", frame_path)
            record_frame_detection_failure(
                db_engine,
                frame_row,
                f"Missing extracted frame image: {frame_path}",
            )
            summary["failed"] += 1
            continue

        outcome = run_detection_for_frame(
            model=active_model,
            frame_row=frame_row,
            engine=db_engine,
            output_root=output_root,
            confidence=config["confidence"],
            image_size=config["image_size"],
            device=config["device"],
        )
        if outcome["success"]:
            summary["processed"] += 1
            summary["detections"] += int(outcome["detections"])
            summary["annotated"] += 1
        else:
            summary["failed"] += 1

    logger.info(
        "Detection pipeline completed. found=%s processed=%s failed=%s "
        "detections=%s annotated=%s",
        summary["found"],
        summary["processed"],
        summary["failed"],
        summary["detections"],
        summary["annotated"],
    )
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stage 2 YOLO detection for Stage 1 extracted frames."
    )
    parser.add_argument(
        "--reprocess",
        action="store_true",
        help="Process successful frames again and replace their detections.",
    )
    parser.add_argument(
        "--confidence",
        type=float,
        default=None,
        help="Override YOLO_CONFIDENCE.",
    )
    parser.add_argument(
        "--image-size",
        type=int,
        default=None,
        help="Override YOLO_IMAGE_SIZE.",
    )
    return parser


def main() -> int:
    args = parse_args().parse_args()
    config = load_detection_config()
    log_path = setup_logging(PROJECT_ROOT / "logs", config["log_level"])
    logger.info("Detection pipeline start. Log file: %s", log_path)

    try:
        engine = get_engine()
        if args.confidence is not None:
            os.environ["YOLO_CONFIDENCE"] = str(args.confidence)
        if args.image_size is not None:
            os.environ["YOLO_IMAGE_SIZE"] = str(args.image_size)
        run_detection_pipeline(
            engine=engine,
            reprocess=True if args.reprocess else None,
        )
        logger.info("Detection pipeline finished.")
        return 0
    except Exception:
        logger.exception("Detection pipeline stopped because of an unrecoverable error.")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
