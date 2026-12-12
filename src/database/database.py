"""PostgreSQL connection and load helpers for Stage 1 ingestion."""

from __future__ import annotations

import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine
from sqlalchemy.exc import SQLAlchemyError

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_database_settings(env_file: Path | None = None) -> dict[str, str]:
    """Load database settings from .env without printing secrets."""
    dotenv_path = env_file or (PROJECT_ROOT / ".env")
    load_dotenv(dotenv_path)

    required = ["DB_HOST", "DB_PORT", "DB_NAME", "DB_USER", "DB_PASSWORD"]
    settings = {key: os.getenv(key, "").strip() for key in required}
    missing = [key for key, value in settings.items() if not value]
    if missing:
        raise ValueError(
            "Missing database settings in .env: "
            + ", ".join(missing)
            + ". Copy .env.example to .env and fill in your PostgreSQL credentials."
        )
    return settings


def get_engine(env_file: Path | None = None) -> Engine:
    """Create a reusable SQLAlchemy engine from environment variables."""
    settings = load_database_settings(env_file)
    url = (
        "postgresql+psycopg2://"
        f"{settings['DB_USER']}:{settings['DB_PASSWORD']}"
        f"@{settings['DB_HOST']}:{settings['DB_PORT']}/{settings['DB_NAME']}"
    )
    return create_engine(url, pool_pre_ping=True, future=True)


def test_connection(engine: Engine | None = None) -> bool:
    """Return True when a simple SELECT 1 succeeds against PostgreSQL."""
    own_engine = engine is None
    if engine is None:
        engine = get_engine()
    try:
        with engine.connect() as connection:
            connection.execute(text("SELECT 1"))
        logger.info("PostgreSQL connection test succeeded.")
        return True
    except SQLAlchemyError as exc:
        logger.error("PostgreSQL connection test failed: %s", exc)
        return False
    finally:
        if own_engine:
            engine.dispose()


def verify_schema(engine: Engine) -> None:
    """Fail fast if videos/frames are missing or video_id is not UUID."""
    column_sql = text(
        """
        SELECT table_name, column_name, data_type
        FROM information_schema.columns
        WHERE table_schema = 'public'
          AND table_name IN ('videos', 'frames')
          AND column_name IN ('video_id', 'frame_id')
        """
    )
    with engine.connect() as connection:
        rows = list(connection.execute(column_sql).mappings())

    by_table: dict[str, dict[str, str]] = {}
    for row in rows:
        by_table.setdefault(row["table_name"], {})[row["column_name"]] = row["data_type"]

    missing_tables = [name for name in ("videos", "frames") if name not in by_table]
    if missing_tables:
        raise RuntimeError(
            "PostgreSQL is missing required tables: "
            + ", ".join(missing_tables)
            + ". In pgAdmin, connect to database video_analytics and run "
            "sql/create_tables.sql (or sql/reset_tables.sql to replace old tables)."
        )

    video_id_type = by_table["videos"].get("video_id", "")
    frame_id_type = by_table["frames"].get("frame_id", "")
    frame_video_id_type = by_table["frames"].get("video_id", "")
    expected = "uuid"
    if video_id_type != expected or frame_id_type != expected or frame_video_id_type != expected:
        raise RuntimeError(
            "Table columns do not match Stage 1. "
            f"videos.video_id is {video_id_type!r}, frames.frame_id is {frame_id_type!r}, "
            f"frames.video_id is {frame_video_id_type!r}; all must be UUID. "
            "This usually means the tables were created with SERIAL/BIGINT instead of "
            "sql/create_tables.sql. In pgAdmin, run sql/reset_tables.sql against "
            "video_analytics, then run the pipeline again."
        )
    logger.info("PostgreSQL schema check succeeded (videos and frames use UUID keys).")


def get_video_by_hash(engine: Engine, file_hash: str) -> dict[str, Any] | None:
    """Return an existing videos row for a file hash, if present."""
    query = text(
        """
        SELECT video_id, processing_status, error_message
        FROM videos
        WHERE file_hash = :file_hash
        """
    )
    with engine.connect() as connection:
        row = connection.execute(query, {"file_hash": file_hash}).mappings().first()
        return dict(row) if row else None


def upsert_video_and_frames(
    engine: Engine,
    video_record: dict[str, Any],
    frame_records: list[dict[str, Any]],
) -> None:
    """Insert or update a video row and replace its frame rows in one transaction."""
    video_sql = text(
        """
        INSERT INTO videos (
            video_id, file_hash, video_name, video_path, file_size_mb,
            duration_seconds, fps, total_frames, width, height, resolution,
            ingestion_timestamp, processing_status, error_message
        )
        VALUES (
            :video_id, :file_hash, :video_name, :video_path, :file_size_mb,
            :duration_seconds, :fps, :total_frames, :width, :height, :resolution,
            :ingestion_timestamp, :processing_status, :error_message
        )
        ON CONFLICT (file_hash) DO UPDATE SET
            video_name = EXCLUDED.video_name,
            video_path = EXCLUDED.video_path,
            file_size_mb = EXCLUDED.file_size_mb,
            duration_seconds = EXCLUDED.duration_seconds,
            fps = EXCLUDED.fps,
            total_frames = EXCLUDED.total_frames,
            width = EXCLUDED.width,
            height = EXCLUDED.height,
            resolution = EXCLUDED.resolution,
            ingestion_timestamp = EXCLUDED.ingestion_timestamp,
            processing_status = EXCLUDED.processing_status,
            error_message = EXCLUDED.error_message
        """
    )
    delete_frames_sql = text("DELETE FROM frames WHERE video_id = :video_id")
    frame_sql = text(
        """
        INSERT INTO frames (
            frame_id, video_id, frame_number, timestamp_seconds,
            frame_path, width, height, extraction_timestamp
        )
        VALUES (
            :frame_id, :video_id, :frame_number, :timestamp_seconds,
            :frame_path, :width, :height, :extraction_timestamp
        )
        """
    )

    try:
        with engine.begin() as connection:
            connection.execute(video_sql, video_record)
            connection.execute(delete_frames_sql, {"video_id": video_record["video_id"]})
            if frame_records:
                connection.execute(frame_sql, frame_records)
        logger.info(
            "Loaded video %s with %s frame rows (status=%s).",
            video_record["video_name"],
            len(frame_records),
            video_record["processing_status"],
        )
    except SQLAlchemyError:
        logger.exception(
            "Database load failed for video %s.", video_record.get("video_name")
        )
        raise


def record_failed_video(engine: Engine, video_record: dict[str, Any]) -> None:
    """Persist a failed validation/processing attempt without frame rows."""
    upsert_video_and_frames(engine, video_record, [])


def verify_detection_schema(engine: Engine) -> None:
    """Fail fast if the Stage 2 detection tables are missing."""
    sql = text(
        """
        SELECT table_name
        FROM information_schema.tables
        WHERE table_schema = 'public'
          AND table_name IN ('detections', 'frame_detection_status')
        """
    )
    with engine.connect() as connection:
        tables = {row[0] for row in connection.execute(sql)}

    missing = {
        "detections",
        "frame_detection_status",
    } - tables
    if missing:
        raise RuntimeError(
            "PostgreSQL is missing Stage 2 tables: "
            + ", ".join(sorted(missing))
            + ". Run sql/create_detections_table.sql in pgAdmin "
            "against the same database."
        )
    logger.info("PostgreSQL Stage 2 schema check succeeded.")


def get_unprocessed_frame_rows(
    engine: Engine,
    reprocess: bool = False,
) -> list[dict[str, Any]]:
    """Fetch Stage 1 successful frames that need Stage 2 processing."""
    if reprocess:
        status_filter = ""
    else:
        status_filter = """
          AND (
              s.frame_id IS NULL
              OR s.processing_status = 'failed'
          )
        """

    sql = text(
        """
        SELECT
            f.frame_id,
            f.video_id,
            f.frame_number,
            f.frame_path,
            f.timestamp_seconds,
            v.video_name
        FROM frames f
        JOIN videos v ON v.video_id = f.video_id
        LEFT JOIN frame_detection_status s ON s.frame_id = f.frame_id
        WHERE v.processing_status = 'success'
        """
        + status_filter
        + """
        ORDER BY v.video_name, f.frame_number
        """
    )
    with engine.connect() as connection:
        rows = connection.execute(sql).mappings()
        return [dict(row) for row in rows]


def replace_frame_detections(
    engine: Engine,
    frame_row: dict[str, Any],
    detection_records: list[dict[str, Any]],
) -> None:
    """Replace one frame's detections and mark the frame successful."""
    delete_sql = text("DELETE FROM detections WHERE frame_id = :frame_id")
    insert_sql = text(
        """
        INSERT INTO detections (
            detection_id, video_id, frame_id, class_id, class_name,
            confidence, x1, y1, x2, y2, detection_timestamp
        )
        VALUES (
            :detection_id, :video_id, :frame_id, :class_id, :class_name,
            :confidence, :x1, :y1, :x2, :y2, :detection_timestamp
        )
        ON CONFLICT (detection_id) DO NOTHING
        """
    )
    status_sql = text(
        """
        INSERT INTO frame_detection_status (
            frame_id, video_id, processing_status, object_count,
            processing_timestamp, error_message
        )
        VALUES (
            :frame_id, :video_id, 'success', :object_count,
            :processing_timestamp, NULL
        )
        ON CONFLICT (frame_id) DO UPDATE SET
            video_id = EXCLUDED.video_id,
            processing_status = 'success',
            object_count = EXCLUDED.object_count,
            processing_timestamp = EXCLUDED.processing_timestamp,
            error_message = NULL
        """
    )
    with engine.begin() as connection:
        connection.execute(delete_sql, {"frame_id": frame_row["frame_id"]})
        if detection_records:
            connection.execute(insert_sql, detection_records)
        connection.execute(
            status_sql,
            {
                "frame_id": frame_row["frame_id"],
                "video_id": frame_row["video_id"],
                "object_count": len(detection_records),
                "processing_timestamp": datetime.now(timezone.utc),
            },
        )


def record_frame_detection_failure(
    engine: Engine,
    frame_row: dict[str, Any],
    error_message: str,
) -> None:
    """Record a failed frame and remove stale detections."""
    delete_sql = text("DELETE FROM detections WHERE frame_id = :frame_id")
    status_sql = text(
        """
        INSERT INTO frame_detection_status (
            frame_id, video_id, processing_status, object_count,
            processing_timestamp, error_message
        )
        VALUES (
            :frame_id, :video_id, 'failed', 0,
            :processing_timestamp, :error_message
        )
        ON CONFLICT (frame_id) DO UPDATE SET
            video_id = EXCLUDED.video_id,
            processing_status = 'failed',
            object_count = 0,
            processing_timestamp = EXCLUDED.processing_timestamp,
            error_message = EXCLUDED.error_message
        """
    )
    with engine.begin() as connection:
        connection.execute(delete_sql, {"frame_id": frame_row["frame_id"]})
        connection.execute(
            status_sql,
            {
                "frame_id": frame_row["frame_id"],
                "video_id": frame_row["video_id"],
                "processing_timestamp": datetime.now(timezone.utc),
                "error_message": error_message[:5000],
            },
        )


def verify_tracking_schema(engine: Engine) -> None:
    """Fail fast if required Stage 3 tables are missing."""
    sql = text(
        """
        SELECT table_name
        FROM information_schema.tables
        WHERE table_schema = 'public'
          AND table_name IN (
              'tracks',
              'tracked_detections',
              'frame_tracking_status',
              'video_tracking_status'
          )
        """
    )
    with engine.connect() as connection:
        tables = {row[0] for row in connection.execute(sql)}

    missing = {
        "tracks",
        "tracked_detections",
        "frame_tracking_status",
        "video_tracking_status",
    } - tables
    if missing:
        raise RuntimeError(
            "PostgreSQL is missing Stage 3 tables: "
            + ", ".join(sorted(missing))
            + ". Run sql/create_tracking_tables.sql in pgAdmin "
            "against the same database."
        )
    logger.info("PostgreSQL Stage 3 schema check succeeded.")


def get_tracking_video_rows(
    engine: Engine,
    reprocess: bool = False,
    video_id: str | None = None,
) -> list[dict[str, Any]]:
    """Fetch Stage 1 successful videos that need Stage 3 tracking."""
    status_filter = ""
    parameters: dict[str, Any] = {}
    if not reprocess:
        status_filter += """
          AND (
              s.video_id IS NULL
              OR s.processing_status = 'failed'
          )
        """
    if video_id:
        status_filter += " AND v.video_id = CAST(:video_id AS UUID)"
        parameters["video_id"] = video_id

    sql = text(
        """
        SELECT
            v.video_id,
            v.video_name,
            COUNT(f.frame_id) AS frame_count
        FROM videos v
        JOIN frames f ON f.video_id = v.video_id
        LEFT JOIN video_tracking_status s ON s.video_id = v.video_id
        WHERE v.processing_status = 'success'
        """
        + status_filter
        + """
        GROUP BY v.video_id, v.video_name
        ORDER BY v.video_name
        """
    )
    with engine.connect() as connection:
        rows = connection.execute(sql, parameters).mappings()
        return [dict(row) for row in rows]


def get_tracking_frame_rows(
    engine: Engine,
    video_id: str,
) -> list[dict[str, Any]]:
    sql = text(
        """
        SELECT
            f.frame_id,
            f.video_id,
            f.frame_number,
            f.timestamp_seconds,
            f.frame_path,
            f.width,
            f.height
        FROM frames f
        WHERE f.video_id = CAST(:video_id AS UUID)
        ORDER BY f.frame_number, f.extraction_timestamp
        """
    )
    with engine.connect() as connection:
        rows = connection.execute(sql, {"video_id": video_id}).mappings()
        return [dict(row) for row in rows]


def get_detections_for_frame(
    engine: Engine,
    frame_id: str,
) -> list[dict[str, Any]]:
    sql = text(
        """
        SELECT
            detection_id,
            video_id,
            frame_id,
            class_id,
            class_name,
            confidence,
            x1,
            y1,
            x2,
            y2,
            detection_timestamp
        FROM detections
        WHERE frame_id = CAST(:frame_id AS UUID)
        ORDER BY class_id, y1, x1, detection_id
        """
    )
    with engine.connect() as connection:
        rows = connection.execute(sql, {"frame_id": frame_id}).mappings()
        return [dict(row) for row in rows]


def replace_video_tracking(
    engine: Engine,
    video_id: str,
    track_records: list[dict[str, Any]],
    tracked_detection_records: list[dict[str, Any]],
    frame_status_records: list[dict[str, Any]],
) -> None:
    """Replace only Stage 3 records for one video in one transaction."""
    delete_tracked_sql = text(
        "DELETE FROM tracked_detections WHERE video_id = CAST(:video_id AS UUID)"
    )
    delete_tracks_sql = text(
        "DELETE FROM tracks WHERE video_id = CAST(:video_id AS UUID)"
    )
    delete_status_sql = text(
        "DELETE FROM frame_tracking_status WHERE video_id = CAST(:video_id AS UUID)"
    )
    track_sql = text(
        """
        INSERT INTO tracks (
            track_id, video_id, tracker_id, class_id, class_name,
            first_seen_timestamp, last_seen_timestamp,
            total_detections, created_at
        )
        VALUES (
            :track_id, :video_id, :tracker_id, :class_id, :class_name,
            :first_seen_timestamp, :last_seen_timestamp,
            :total_detections, :created_at
        )
        """
    )
    tracked_sql = text(
        """
        INSERT INTO tracked_detections (
            tracked_detection_id, track_id, video_id, frame_id,
            detection_id, tracker_id, frame_timestamp,
            x1, y1, x2, y2, confidence, created_at
        )
        VALUES (
            :tracked_detection_id, :track_id, :video_id, :frame_id,
            :detection_id, :tracker_id, :frame_timestamp,
            :x1, :y1, :x2, :y2, :confidence, :created_at
        )
        """
    )
    frame_status_sql = text(
        """
        INSERT INTO frame_tracking_status (
            frame_id, video_id, processing_status, tracked_object_count,
            processing_timestamp, error_message
        )
        VALUES (
            :frame_id, :video_id, :processing_status, :tracked_object_count,
            :processing_timestamp, :error_message
        )
        """
    )
    video_status_sql = text(
        """
        INSERT INTO video_tracking_status (
            video_id, processing_status, processed_frame_count,
            unique_track_count, processing_timestamp, error_message
        )
        VALUES (
            :video_id, 'success', :processed_frame_count,
            :unique_track_count, :processing_timestamp, NULL
        )
        ON CONFLICT (video_id) DO UPDATE SET
            processing_status = 'success',
            processed_frame_count = EXCLUDED.processed_frame_count,
            unique_track_count = EXCLUDED.unique_track_count,
            processing_timestamp = EXCLUDED.processing_timestamp,
            error_message = NULL
        """
    )

    processed_count = sum(
        1 for row in frame_status_records
        if row["processing_status"] == "success"
    )
    with engine.begin() as connection:
        connection.execute(delete_tracked_sql, {"video_id": video_id})
        connection.execute(delete_tracks_sql, {"video_id": video_id})
        connection.execute(delete_status_sql, {"video_id": video_id})
        if track_records:
            connection.execute(track_sql, track_records)
        if tracked_detection_records:
            connection.execute(tracked_sql, tracked_detection_records)
        if frame_status_records:
            connection.execute(frame_status_sql, frame_status_records)
        connection.execute(
            video_status_sql,
            {
                "video_id": video_id,
                "processed_frame_count": processed_count,
                "unique_track_count": len(track_records),
                "processing_timestamp": datetime.now(timezone.utc),
            },
        )


def record_video_tracking_failure(
    engine: Engine,
    video_id: str,
    error_message: str,
) -> None:
    sql = text(
        """
        INSERT INTO video_tracking_status (
            video_id, processing_status, processed_frame_count,
            unique_track_count, processing_timestamp, error_message
        )
        VALUES (
            CAST(:video_id AS UUID), 'failed', 0, 0,
            :processing_timestamp, :error_message
        )
        ON CONFLICT (video_id) DO UPDATE SET
            processing_status = 'failed',
            processed_frame_count = 0,
            unique_track_count = 0,
            processing_timestamp = EXCLUDED.processing_timestamp,
            error_message = EXCLUDED.error_message
        """
    )
    with engine.begin() as connection:
        connection.execute(
            sql,
            {
                "video_id": video_id,
                "processing_timestamp": datetime.now(timezone.utc),
                "error_message": error_message[:5000],
            },
        )


def verify_continuous_tracking_schema(engine: Engine) -> None:
    sql = text(
        """
        SELECT table_name
        FROM information_schema.tables
        WHERE table_schema = 'public'
          AND table_name IN (
              'continuous_tracks',
              'continuous_tracking_observations',
              'continuous_tracking_status'
          )
        """
    )
    with engine.connect() as connection:
        tables = {row[0] for row in connection.execute(sql)}
    missing = {
        "continuous_tracks",
        "continuous_tracking_observations",
        "continuous_tracking_status",
    } - tables
    if missing:
        raise RuntimeError(
            "PostgreSQL is missing continuous tracking tables: "
            + ", ".join(sorted(missing))
            + ". Run sql/create_tracking_tables.sql."
        )


def get_continuous_tracking_videos(
    engine: Engine,
    reprocess: bool = False,
    video_id: str | None = None,
) -> list[dict[str, Any]]:
    parameters: dict[str, Any] = {}
    status_filter = ""
    if not reprocess:
        status_filter = """
          AND (
              s.video_id IS NULL
              OR s.processing_status = 'failed'
          )
        """
    if video_id:
        status_filter += " AND v.video_id = CAST(:video_id AS UUID)"
        parameters["video_id"] = video_id

    sql = text(
        """
        SELECT
            v.video_id,
            v.video_name,
            v.video_path,
            v.fps,
            v.total_frames
        FROM videos v
        LEFT JOIN continuous_tracking_status s ON s.video_id = v.video_id
        WHERE v.processing_status = 'success'
        """
        + status_filter
        + """
        ORDER BY v.video_name
        """
    )
    with engine.connect() as connection:
        rows = connection.execute(sql, parameters).mappings()
        return [dict(row) for row in rows]


def replace_continuous_tracking(
    engine: Engine,
    video_id: str,
    track_records: list[dict[str, Any]],
    observation_records: list[dict[str, Any]],
    status_record: dict[str, Any],
) -> None:
    delete_observations = text(
        "DELETE FROM continuous_tracking_observations "
        "WHERE video_id = CAST(:video_id AS UUID)"
    )
    delete_tracks = text(
        "DELETE FROM continuous_tracks "
        "WHERE video_id = CAST(:video_id AS UUID)"
    )
    track_sql = text(
        """
        INSERT INTO continuous_tracks (
            continuous_track_id, video_id, tracker_id, class_id, class_name,
            first_frame_number, last_frame_number,
            first_seen_timestamp, last_seen_timestamp,
            total_observations, created_at, updated_at
        )
        VALUES (
            :continuous_track_id, :video_id, :tracker_id, :class_id, :class_name,
            :first_frame_number, :last_frame_number,
            :first_seen_timestamp, :last_seen_timestamp,
            :total_observations, :created_at, :updated_at
        )
        """
    )
    observation_sql = text(
        """
        INSERT INTO continuous_tracking_observations (
            observation_id, continuous_track_id, video_id,
            frame_number, timestamp_seconds, tracker_id,
            class_id, class_name, confidence,
            x1, y1, x2, y2, created_at
        )
        VALUES (
            :observation_id, :continuous_track_id, :video_id,
            :frame_number, :timestamp_seconds, :tracker_id,
            :class_id, :class_name, :confidence,
            :x1, :y1, :x2, :y2, :created_at
        )
        """
    )
    status_sql = text(
        """
        INSERT INTO continuous_tracking_status (
            video_id, processing_status, total_frames, frames_processed,
            frame_stride, fps, confidence, image_size,
            unique_track_count, observation_count, output_video_path,
            processing_timestamp, error_message
        )
        VALUES (
            :video_id, :processing_status, :total_frames, :frames_processed,
            :frame_stride, :fps, :confidence, :image_size,
            :unique_track_count, :observation_count, :output_video_path,
            :processing_timestamp, :error_message
        )
        ON CONFLICT (video_id) DO UPDATE SET
            processing_status = EXCLUDED.processing_status,
            total_frames = EXCLUDED.total_frames,
            frames_processed = EXCLUDED.frames_processed,
            frame_stride = EXCLUDED.frame_stride,
            fps = EXCLUDED.fps,
            confidence = EXCLUDED.confidence,
            image_size = EXCLUDED.image_size,
            unique_track_count = EXCLUDED.unique_track_count,
            observation_count = EXCLUDED.observation_count,
            output_video_path = EXCLUDED.output_video_path,
            processing_timestamp = EXCLUDED.processing_timestamp,
            error_message = EXCLUDED.error_message
        """
    )
    with engine.begin() as connection:
        connection.execute(delete_observations, {"video_id": video_id})
        connection.execute(delete_tracks, {"video_id": video_id})
        if track_records:
            connection.execute(track_sql, track_records)
        if observation_records:
            connection.execute(observation_sql, observation_records)
        connection.execute(status_sql, status_record)


def record_continuous_tracking_failure(
    engine: Engine,
    video_id: str,
    status_record: dict[str, Any],
) -> None:
    status_sql = text(
        """
        INSERT INTO continuous_tracking_status (
            video_id, processing_status, total_frames, frames_processed,
            frame_stride, fps, confidence, image_size,
            unique_track_count, observation_count, output_video_path,
            processing_timestamp, error_message
        )
        VALUES (
            :video_id, 'failed', :total_frames, :frames_processed,
            :frame_stride, :fps, :confidence, :image_size,
            0, 0, NULL,
            :processing_timestamp, :error_message
        )
        ON CONFLICT (video_id) DO UPDATE SET
            processing_status = 'failed',
            total_frames = EXCLUDED.total_frames,
            frames_processed = EXCLUDED.frames_processed,
            frame_stride = EXCLUDED.frame_stride,
            fps = EXCLUDED.fps,
            confidence = EXCLUDED.confidence,
            image_size = EXCLUDED.image_size,
            unique_track_count = 0,
            observation_count = 0,
            output_video_path = NULL,
            processing_timestamp = EXCLUDED.processing_timestamp,
            error_message = EXCLUDED.error_message
        """
    )
    with engine.begin() as connection:
        connection.execute(status_sql, status_record)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    ok = test_connection()
    raise SystemExit(0 if ok else 1)
