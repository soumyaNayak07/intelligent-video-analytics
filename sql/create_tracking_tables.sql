-- Stage 3 object tracking schema.
-- Run this after Stage 1 and Stage 2 tables exist.
-- This migration is additive and does not modify or delete existing records.

CREATE TABLE IF NOT EXISTS tracks (
    track_id UUID PRIMARY KEY,
    video_id UUID NOT NULL,
    tracker_id INTEGER NOT NULL,
    class_id INTEGER NOT NULL,
    class_name VARCHAR(128) NOT NULL,
    first_seen_timestamp NUMERIC(12, 4) NOT NULL,
    last_seen_timestamp NUMERIC(12, 4) NOT NULL,
    total_detections INTEGER NOT NULL DEFAULT 0,
    created_at TIMESTAMPTZ NOT NULL,
    CONSTRAINT fk_tracks_video_id
        FOREIGN KEY (video_id)
        REFERENCES videos (video_id)
        ON DELETE CASCADE,
    CONSTRAINT uq_tracks_video_tracker
        UNIQUE (video_id, tracker_id),
    CONSTRAINT ck_tracks_total_detections
        CHECK (total_detections >= 0),
    CONSTRAINT ck_tracks_seen_timestamps
        CHECK (last_seen_timestamp >= first_seen_timestamp)
);

CREATE INDEX IF NOT EXISTS idx_tracks_video_id
    ON tracks (video_id);

CREATE INDEX IF NOT EXISTS idx_tracks_tracker_id
    ON tracks (tracker_id);

CREATE INDEX IF NOT EXISTS idx_tracks_class_id
    ON tracks (class_id);

CREATE TABLE IF NOT EXISTS tracked_detections (
    tracked_detection_id UUID PRIMARY KEY,
    track_id UUID NOT NULL,
    video_id UUID NOT NULL,
    frame_id UUID NOT NULL,
    detection_id UUID NOT NULL,
    tracker_id INTEGER NOT NULL,
    frame_timestamp NUMERIC(12, 4) NOT NULL,
    x1 NUMERIC(12, 4) NOT NULL,
    y1 NUMERIC(12, 4) NOT NULL,
    x2 NUMERIC(12, 4) NOT NULL,
    y2 NUMERIC(12, 4) NOT NULL,
    confidence NUMERIC(6, 4) NOT NULL,
    created_at TIMESTAMPTZ NOT NULL,
    CONSTRAINT fk_tracked_detections_track_id
        FOREIGN KEY (track_id)
        REFERENCES tracks (track_id)
        ON DELETE CASCADE,
    CONSTRAINT fk_tracked_detections_video_id
        FOREIGN KEY (video_id)
        REFERENCES videos (video_id)
        ON DELETE CASCADE,
    CONSTRAINT fk_tracked_detections_frame_id
        FOREIGN KEY (frame_id)
        REFERENCES frames (frame_id)
        ON DELETE CASCADE,
    CONSTRAINT fk_tracked_detections_detection_id
        FOREIGN KEY (detection_id)
        REFERENCES detections (detection_id)
        ON DELETE CASCADE,
    CONSTRAINT uq_tracked_detections_frame_detection
        UNIQUE (frame_id, detection_id),
    CONSTRAINT ck_tracked_detections_confidence
        CHECK (confidence >= 0 AND confidence <= 1),
    CONSTRAINT ck_tracked_detections_boxes
        CHECK (x2 >= x1 AND y2 >= y1)
);

CREATE INDEX IF NOT EXISTS idx_tracked_detections_track_id
    ON tracked_detections (track_id);

CREATE INDEX IF NOT EXISTS idx_tracked_detections_video_id
    ON tracked_detections (video_id);

CREATE INDEX IF NOT EXISTS idx_tracked_detections_frame_id
    ON tracked_detections (frame_id);

CREATE TABLE IF NOT EXISTS frame_tracking_status (
    frame_id UUID PRIMARY KEY,
    video_id UUID NOT NULL,
    processing_status VARCHAR(32) NOT NULL,
    tracked_object_count INTEGER NOT NULL DEFAULT 0,
    processing_timestamp TIMESTAMPTZ NOT NULL,
    error_message TEXT,
    CONSTRAINT fk_frame_tracking_status_frame_id
        FOREIGN KEY (frame_id)
        REFERENCES frames (frame_id)
        ON DELETE CASCADE,
    CONSTRAINT fk_frame_tracking_status_video_id
        FOREIGN KEY (video_id)
        REFERENCES videos (video_id)
        ON DELETE CASCADE,
    CONSTRAINT ck_frame_tracking_status
        CHECK (processing_status IN ('success', 'failed'))
);

CREATE INDEX IF NOT EXISTS idx_frame_tracking_status_video_id
    ON frame_tracking_status (video_id);

CREATE TABLE IF NOT EXISTS video_tracking_status (
    video_id UUID PRIMARY KEY,
    processing_status VARCHAR(32) NOT NULL,
    processed_frame_count INTEGER NOT NULL DEFAULT 0,
    unique_track_count INTEGER NOT NULL DEFAULT 0,
    processing_timestamp TIMESTAMPTZ NOT NULL,
    error_message TEXT,
    CONSTRAINT fk_video_tracking_status_video_id
        FOREIGN KEY (video_id)
        REFERENCES videos (video_id)
        ON DELETE CASCADE,
    CONSTRAINT ck_video_tracking_status
        CHECK (processing_status IN ('success', 'failed'))
);

-- Continuous-frame tracking tables. These are independent of the six
-- sparse Stage 1/Stage 2 observations.

CREATE TABLE IF NOT EXISTS continuous_tracks (
    continuous_track_id UUID PRIMARY KEY,
    video_id UUID NOT NULL,
    tracker_id INTEGER NOT NULL,
    class_id INTEGER NOT NULL,
    class_name VARCHAR(128) NOT NULL,
    first_frame_number INTEGER NOT NULL,
    last_frame_number INTEGER NOT NULL,
    first_seen_timestamp NUMERIC(12, 4) NOT NULL,
    last_seen_timestamp NUMERIC(12, 4) NOT NULL,
    total_observations INTEGER NOT NULL DEFAULT 0,
    created_at TIMESTAMPTZ NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL,
    CONSTRAINT fk_continuous_tracks_video_id
        FOREIGN KEY (video_id)
        REFERENCES videos (video_id)
        ON DELETE CASCADE,
    CONSTRAINT uq_continuous_tracks_video_tracker
        UNIQUE (video_id, tracker_id),
    CONSTRAINT ck_continuous_tracks_frames
        CHECK (last_frame_number >= first_frame_number),
    CONSTRAINT ck_continuous_tracks_timestamps
        CHECK (last_seen_timestamp >= first_seen_timestamp),
    CONSTRAINT ck_continuous_tracks_observations
        CHECK (total_observations >= 0)
);

CREATE INDEX IF NOT EXISTS idx_continuous_tracks_video_id
    ON continuous_tracks (video_id);

CREATE INDEX IF NOT EXISTS idx_continuous_tracks_class_id
    ON continuous_tracks (class_id);

CREATE TABLE IF NOT EXISTS continuous_tracking_observations (
    observation_id UUID PRIMARY KEY,
    continuous_track_id UUID NOT NULL,
    video_id UUID NOT NULL,
    frame_number INTEGER NOT NULL,
    timestamp_seconds NUMERIC(12, 4) NOT NULL,
    tracker_id INTEGER NOT NULL,
    class_id INTEGER NOT NULL,
    class_name VARCHAR(128) NOT NULL,
    confidence NUMERIC(6, 4) NOT NULL,
    x1 NUMERIC(12, 4) NOT NULL,
    y1 NUMERIC(12, 4) NOT NULL,
    x2 NUMERIC(12, 4) NOT NULL,
    y2 NUMERIC(12, 4) NOT NULL,
    created_at TIMESTAMPTZ NOT NULL,
    CONSTRAINT fk_continuous_observations_track_id
        FOREIGN KEY (continuous_track_id)
        REFERENCES continuous_tracks (continuous_track_id)
        ON DELETE CASCADE,
    CONSTRAINT fk_continuous_observations_video_id
        FOREIGN KEY (video_id)
        REFERENCES videos (video_id)
        ON DELETE CASCADE,
    CONSTRAINT uq_continuous_observation_video_frame_tracker
        UNIQUE (video_id, frame_number, tracker_id),
    CONSTRAINT ck_continuous_observation_confidence
        CHECK (confidence >= 0 AND confidence <= 1),
    CONSTRAINT ck_continuous_observation_box
        CHECK (x2 >= x1 AND y2 >= y1),
    CONSTRAINT ck_continuous_observation_frame
        CHECK (frame_number >= 0)
);

CREATE INDEX IF NOT EXISTS idx_continuous_observations_track_id
    ON continuous_tracking_observations (continuous_track_id);

CREATE INDEX IF NOT EXISTS idx_continuous_observations_video_id
    ON continuous_tracking_observations (video_id);

CREATE INDEX IF NOT EXISTS idx_continuous_observations_frame
    ON continuous_tracking_observations (video_id, frame_number);

CREATE TABLE IF NOT EXISTS continuous_tracking_status (
    video_id UUID PRIMARY KEY,
    processing_status VARCHAR(32) NOT NULL,
    total_frames INTEGER NOT NULL DEFAULT 0,
    frames_processed INTEGER NOT NULL DEFAULT 0,
    frame_stride INTEGER NOT NULL DEFAULT 1,
    fps NUMERIC(10, 4) NOT NULL,
    confidence NUMERIC(6, 4) NOT NULL,
    image_size INTEGER NOT NULL,
    unique_track_count INTEGER NOT NULL DEFAULT 0,
    observation_count INTEGER NOT NULL DEFAULT 0,
    output_video_path TEXT,
    processing_timestamp TIMESTAMPTZ NOT NULL,
    error_message TEXT,
    CONSTRAINT fk_continuous_tracking_status_video_id
        FOREIGN KEY (video_id)
        REFERENCES videos (video_id)
        ON DELETE CASCADE,
    CONSTRAINT ck_continuous_tracking_status
        CHECK (processing_status IN ('success', 'failed')),
    CONSTRAINT ck_continuous_tracking_stride
        CHECK (frame_stride >= 1),
    CONSTRAINT ck_continuous_tracking_confidence
        CHECK (confidence >= 0 AND confidence <= 1),
    CONSTRAINT ck_continuous_tracking_frames
        CHECK (frames_processed >= 0 AND total_frames >= 0)
);
