-- Recreate Stage 1 tables with UUID keys.
-- WARNING: This deletes all rows in videos and frames.
-- Run this in pgAdmin against the video_analytics database.

DROP TABLE IF EXISTS frames CASCADE;
DROP TABLE IF EXISTS videos CASCADE;

CREATE TABLE videos (
    video_id UUID PRIMARY KEY,
    file_hash VARCHAR(64) NOT NULL,
    video_name VARCHAR(512) NOT NULL,
    video_path TEXT NOT NULL,
    file_size_mb NUMERIC(12, 4) NOT NULL,
    duration_seconds NUMERIC(12, 4),
    fps NUMERIC(10, 4),
    total_frames INTEGER,
    width INTEGER,
    height INTEGER,
    resolution VARCHAR(32),
    ingestion_timestamp TIMESTAMPTZ NOT NULL,
    processing_status VARCHAR(32) NOT NULL,
    error_message TEXT,
    CONSTRAINT uq_videos_file_hash UNIQUE (file_hash),
    CONSTRAINT ck_videos_processing_status
        CHECK (processing_status IN ('success', 'failed', 'skipped'))
);

CREATE INDEX idx_videos_processing_status
    ON videos (processing_status);

CREATE INDEX idx_videos_video_name
    ON videos (video_name);

CREATE TABLE frames (
    frame_id UUID PRIMARY KEY,
    video_id UUID NOT NULL,
    frame_number INTEGER NOT NULL,
    timestamp_seconds NUMERIC(12, 4) NOT NULL,
    frame_path TEXT NOT NULL,
    width INTEGER NOT NULL,
    height INTEGER NOT NULL,
    extraction_timestamp TIMESTAMPTZ NOT NULL,
    CONSTRAINT fk_frames_video_id
        FOREIGN KEY (video_id)
        REFERENCES videos (video_id)
        ON DELETE CASCADE,
    CONSTRAINT uq_frames_video_frame
        UNIQUE (video_id, frame_number),
    CONSTRAINT ck_frames_frame_number
        CHECK (frame_number >= 0)
);

CREATE INDEX idx_frames_video_id
    ON frames (video_id);
