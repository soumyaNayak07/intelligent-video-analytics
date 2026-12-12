"""Stage 1 video ingestion ETL: discover, validate, extract, and load."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import shutil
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
    get_video_by_hash,
    record_failed_video,
    test_connection,
    upsert_video_and_frames,
    verify_schema,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SUPPORTED_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}
HASH_NAMESPACE = uuid.UUID("6ba7b810-9dad-11d1-80b4-00c04fd430c8")

logger = logging.getLogger("video_ingestion")


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def iso_now() -> str:
    return utc_now().isoformat()


def load_pipeline_config(env_file: Path | None = None) -> dict[str, Any]:
    """Read pipeline settings from .env. Database secrets stay in database.py."""
    load_dotenv(env_file or (PROJECT_ROOT / ".env"))
    interval_raw = os.getenv("FRAME_INTERVAL_SECONDS", "2")
    reprocess_raw = os.getenv("REPROCESS_VIDEOS", "false")
    try:
        interval = float(interval_raw)
        if interval <= 0:
            raise ValueError
    except ValueError:
        raise ValueError(
            "FRAME_INTERVAL_SECONDS must be a positive number. "
            f"Received: {interval_raw!r}"
        ) from None
    return {
        "frame_interval_seconds": interval,
        "reprocess_videos": reprocess_raw.strip().lower() in {"1", "true", "yes", "y"},
        "log_level": os.getenv("LOG_LEVEL", "INFO").upper(),
    }


def setup_logging(log_dir: Path, level: str = "INFO") -> Path:
    """Log to the console and to a timestamped file under logs/."""
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"ingestion_{utc_now().strftime('%Y%m%d_%H%M%S')}.log"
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


def get_file_hash(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """SHA-256 of the file contents. Read in chunks to keep memory use low."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def make_video_id(file_hash: str) -> str:
    """Stable UUID derived from the file hash so reruns keep the same id."""
    return str(uuid.uuid5(HASH_NAMESPACE, file_hash))


def make_frame_id(video_id: str, frame_number: int) -> str:
    return str(uuid.uuid5(HASH_NAMESPACE, f"{video_id}:{frame_number}"))


def calculate_duration_seconds(total_frames: int, fps: float) -> float | None:
    if fps <= 0:
        return None
    return round(total_frames / fps, 4)


def calculate_timestamp_seconds(frame_number: int, fps: float) -> float:
    if fps <= 0:
        raise ValueError("FPS must be greater than 0 to calculate a timestamp.")
    return round(frame_number / fps, 4)


def discover_videos(raw_dir: Path) -> list[Path]:
    """Return supported video files in the raw directory (non-recursive)."""
    if not raw_dir.exists():
        raw_dir.mkdir(parents=True, exist_ok=True)
        logger.warning("Raw directory did not exist. Created %s.", raw_dir)
        return []

    discovered: list[Path] = []
    skipped: list[str] = []
    for item in sorted(raw_dir.iterdir()):
        if not item.is_file():
            continue
        if item.name.startswith(".") or item.name.lower() in {"readme.md", ".gitkeep"}:
            continue
        if item.suffix.lower() in SUPPORTED_EXTENSIONS:
            discovered.append(item)
        else:
            skipped.append(item.name)

    logger.info("Discovered %s supported video file(s) in %s.", len(discovered), raw_dir)
    for video in discovered:
        logger.info("  - %s", video.name)
    if skipped:
        logger.info("Skipped %s unsupported file(s): %s", len(skipped), ", ".join(skipped))
    if not discovered:
        logger.info("Raw directory is empty of supported videos. Nothing to process.")
    return discovered


def _open_capture(path: Path) -> cv2.VideoCapture | None:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        capture.release()
        return None
    return capture


def validate_video(path: Path) -> tuple[bool, str, dict[str, Any] | None]:
    """
    Validate that a video exists and OpenCV can read basic properties.

    Returns (is_valid, error_message, properties).
    """
    if not path.exists() or not path.is_file():
        return False, f"File does not exist: {path}", None

    capture = _open_capture(path)
    if capture is None:
        return False, "OpenCV could not open the file as a video.", None

    try:
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0)
        total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

        ok, first_frame = capture.read()
        if not ok or first_frame is None:
            return False, "The video does not contain readable frames.", None

        if fps <= 0:
            return False, f"Invalid FPS value: {fps}.", None
        if width <= 0 or height <= 0:
            return False, f"Invalid dimensions: {width}x{height}.", None
        if total_frames <= 0:
            # Some writers omit frame count; count by scanning without storing frames.
            total_frames = 1
            while True:
                ok, _frame = capture.read()
                if not ok:
                    break
                total_frames += 1
                del _frame

        duration = calculate_duration_seconds(total_frames, fps)
        if duration is None:
            return False, "Duration could not be calculated because FPS is invalid.", None

        properties = {
            "fps": round(fps, 4),
            "total_frames": total_frames,
            "width": width,
            "height": height,
            "duration_seconds": duration,
        }
        logger.info(
            "Validation passed for %s (fps=%s, frames=%s, size=%sx%s, duration=%ss).",
            path.name,
            properties["fps"],
            total_frames,
            width,
            height,
            duration,
        )
        return True, "", properties
    finally:
        capture.release()


def build_video_metadata(
    path: Path,
    file_hash: str,
    properties: dict[str, Any],
    status: str,
    error_message: str | None = None,
) -> dict[str, Any]:
    width = properties.get("width")
    height = properties.get("height")
    resolution = f"{width}x{height}" if width and height else None
    file_size_mb = round(path.stat().st_size / (1024 * 1024), 4)
    return {
        "video_id": make_video_id(file_hash),
        "file_hash": file_hash,
        "video_name": path.name,
        "video_path": str(path.resolve()),
        "file_size_mb": file_size_mb,
        "duration_seconds": properties.get("duration_seconds"),
        "fps": properties.get("fps"),
        "total_frames": properties.get("total_frames"),
        "width": width,
        "height": height,
        "resolution": resolution,
        "ingestion_timestamp": utc_now(),
        "processing_status": status,
        "error_message": error_message,
    }


def extract_frames(
    path: Path,
    video_id: str,
    frames_dir: Path,
    fps: float,
    interval_seconds: float,
) -> list[dict[str, Any]]:
    """
    Read the video sequentially and write JPG frames at the configured interval.

    Only one OpenCV frame buffer is kept in memory at a time.
    """
    output_dir = frames_dir / video_id
    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    interval_frames = max(1, int(round(fps * interval_seconds)))
    capture = _open_capture(path)
    if capture is None:
        raise RuntimeError(f"OpenCV could not reopen video for frame extraction: {path}")

    records: list[dict[str, Any]] = []
    frame_number = 0
    saved = 0
    failed_writes = 0

    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if frame_number % interval_frames == 0:
                timestamp_seconds = calculate_timestamp_seconds(frame_number, fps)
                filename = f"{video_id}_frame_{frame_number:08d}.jpg"
                frame_path = output_dir / filename
                write_ok = cv2.imwrite(str(frame_path), frame)
                if not write_ok:
                    failed_writes += 1
                    logger.error(
                        "Failed to write frame %s from %s to %s.",
                        frame_number,
                        path.name,
                        frame_path,
                    )
                else:
                    height, width = frame.shape[0], frame.shape[1]
                    records.append(
                        {
                            "frame_id": make_frame_id(video_id, frame_number),
                            "video_id": video_id,
                            "frame_number": frame_number,
                            "timestamp_seconds": timestamp_seconds,
                            "frame_path": str(frame_path.resolve()),
                            "width": int(width),
                            "height": int(height),
                            "extraction_timestamp": utc_now(),
                        }
                    )
                    saved += 1
                    if saved == 1 or saved % 25 == 0:
                        logger.info(
                            "Extracted %s frame(s) from %s (last frame_number=%s, t=%ss).",
                            saved,
                            path.name,
                            frame_number,
                            timestamp_seconds,
                        )
            del frame
            frame_number += 1
    finally:
        capture.release()

    if failed_writes:
        logger.warning("Encountered %s failed image writes for %s.", failed_writes, path.name)
    if not records:
        raise RuntimeError(f"No frames were extracted from {path.name}.")

    logger.info(
        "Finished frame extraction for %s: saved %s JPG file(s) under %s.",
        path.name,
        len(records),
        output_dir,
    )
    return records


def processed_marker_path(processed_dir: Path, file_hash: str) -> Path:
    return processed_dir / f"{file_hash}.json"


def write_processed_marker(processed_dir: Path, video_record: dict[str, Any]) -> None:
    processed_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "video_id": video_record["video_id"],
        "file_hash": video_record["file_hash"],
        "video_name": video_record["video_name"],
        "processing_status": video_record["processing_status"],
        "ingestion_timestamp": video_record["ingestion_timestamp"].isoformat(),
        "error_message": video_record.get("error_message"),
    }
    marker = processed_marker_path(processed_dir, video_record["file_hash"])
    marker.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def read_processed_marker(processed_dir: Path, file_hash: str) -> dict[str, Any] | None:
    marker = processed_marker_path(processed_dir, file_hash)
    if not marker.exists():
        return None
    try:
        return json.loads(marker.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        logger.warning("Ignoring unreadable processed marker: %s", marker)
        return None


def should_skip_video(
    file_hash: str,
    processed_dir: Path,
    engine: Engine | None,
    reprocess: bool,
) -> tuple[bool, str]:
    """Skip videos that already completed successfully unless reprocess is enabled."""
    if reprocess:
        return False, "reprocess enabled"

    if engine is not None:
        existing = get_video_by_hash(engine, file_hash)
        if existing and existing.get("processing_status") == "success":
            return True, "already present in PostgreSQL with status=success"

    marker = read_processed_marker(processed_dir, file_hash)
    if marker and marker.get("processing_status") == "success":
        return True, "local processed marker shows status=success"
    return False, ""


def process_video(
    path: Path,
    frames_dir: Path,
    processed_dir: Path,
    interval_seconds: float,
    engine: Engine | None,
    reprocess: bool,
) -> dict[str, Any]:
    """Run extract/transform/load for a single video. Never raises to the caller."""
    result: dict[str, Any] = {
        "video_name": path.name,
        "status": "failed",
        "frames": 0,
        "skipped": False,
        "error": None,
    }
    try:
        file_hash = get_file_hash(path)
        skip, reason = should_skip_video(file_hash, processed_dir, engine, reprocess)
        if skip:
            logger.info("Skipping duplicate video %s (%s).", path.name, reason)
            result["status"] = "skipped"
            result["skipped"] = True
            return result

        is_valid, error_message, properties = validate_video(path)
        if not is_valid:
            logger.error("Validation failed for %s: %s", path.name, error_message)
            video_record = build_video_metadata(
                path, file_hash, properties or {}, "failed", error_message
            )
            if engine is not None:
                record_failed_video(engine, video_record)
            write_processed_marker(processed_dir, video_record)
            result["error"] = error_message
            return result

        logger.info("Extracting metadata for %s.", path.name)
        video_record = build_video_metadata(path, file_hash, properties, "success")
        frame_records = extract_frames(
            path=path,
            video_id=video_record["video_id"],
            frames_dir=frames_dir,
            fps=float(properties["fps"]),
            interval_seconds=interval_seconds,
        )

        if engine is not None:
            logger.info("Inserting database records for %s.", path.name)
            upsert_video_and_frames(engine, video_record, frame_records)

        write_processed_marker(processed_dir, video_record)
        result["status"] = "success"
        result["frames"] = len(frame_records)
        result["video_id"] = video_record["video_id"]
        return result
    except SQLAlchemyError as exc:
        logger.exception("Database error while processing %s.", path.name)
        result["error"] = str(exc)
        return result
    except Exception as exc:  # noqa: BLE001 - isolate one bad video from the batch
        logger.exception("Unexpected error while processing %s.", path.name)
        result["error"] = str(exc)
        return result


def run_pipeline(
    project_root: Path | None = None,
    skip_database: bool = False,
    reprocess: bool | None = None,
    frame_interval_seconds: float | None = None,
    engine: Engine | None = None,
) -> dict[str, Any]:
    """Discover videos in data/raw and process each one independently."""
    root = project_root or PROJECT_ROOT
    raw_dir = root / "data" / "raw"
    frames_dir = root / "data" / "frames"
    processed_dir = root / "data" / "processed"
    log_dir = root / "logs"
    for folder in (raw_dir, frames_dir, processed_dir, log_dir):
        folder.mkdir(parents=True, exist_ok=True)

    config = load_pipeline_config(root / ".env")
    interval = (
        frame_interval_seconds
        if frame_interval_seconds is not None
        else config["frame_interval_seconds"]
    )
    do_reprocess = config["reprocess_videos"] if reprocess is None else reprocess

    summary = {
        "discovered": 0,
        "success": 0,
        "failed": 0,
        "skipped": 0,
        "frames": 0,
    }

    videos = discover_videos(raw_dir)
    summary["discovered"] = len(videos)
    if not videos:
        logger.info("Pipeline finished. No videos to process.")
        return summary

    db_engine = None
    if not skip_database:
        db_engine = engine or get_engine(root / ".env")
        if not test_connection(db_engine):
            raise RuntimeError(
                "Could not connect to PostgreSQL. Check .env credentials and "
                "confirm the database exists in pgAdmin. "
                "You can pass --skip-database to extract frames without loading."
            )
        verify_schema(db_engine)

    logger.info(
        "Starting ingestion. interval=%ss reprocess=%s skip_database=%s",
        interval,
        do_reprocess,
        skip_database,
    )

    for video_path in videos:
        outcome = process_video(
            path=video_path,
            frames_dir=frames_dir,
            processed_dir=processed_dir,
            interval_seconds=interval,
            engine=db_engine,
            reprocess=do_reprocess,
        )
        if outcome["skipped"]:
            summary["skipped"] += 1
        elif outcome["status"] == "success":
            summary["success"] += 1
            summary["frames"] += int(outcome["frames"])
        else:
            summary["failed"] += 1

    logger.info(
        "Pipeline completed. discovered=%s success=%s failed=%s skipped=%s frames=%s",
        summary["discovered"],
        summary["success"],
        summary["failed"],
        summary["skipped"],
        summary["frames"],
    )
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stage 1 Intelligent Video Analytics ingestion pipeline."
    )
    parser.add_argument(
        "--skip-database",
        action="store_true",
        help="Extract frames and local metadata only; do not write to PostgreSQL.",
    )
    parser.add_argument(
        "--reprocess",
        action="store_true",
        help="Reprocess videos even if they already completed successfully.",
    )
    parser.add_argument(
        "--frame-interval",
        type=float,
        default=None,
        help="Override FRAME_INTERVAL_SECONDS from .env.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = load_pipeline_config()
    log_path = setup_logging(PROJECT_ROOT / "logs", config["log_level"])
    logger.info("Pipeline start. Log file: %s", log_path)
    try:
        run_pipeline(
            skip_database=args.skip_database,
            reprocess=True if args.reprocess else None,
            frame_interval_seconds=args.frame_interval,
        )
        logger.info("Pipeline finished successfully.")
        return 0
    except Exception:
        logger.exception("Pipeline stopped because of an unrecoverable error.")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
