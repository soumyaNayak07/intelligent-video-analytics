-- Stage 2 object detection schema.
-- Run this after Stage 1 tables exist. It does not modify or delete Stage 1 data.

CREATE TABLE IF NOT EXISTS detections (
    detection_id UUID PRIMARY KEY,
    video_id UUID NOT NULL,
    frame_id UUID NOT NULL,
    class_id INTEGER NOT NULL,
    class_name VARCHAR(128) NOT NULL,
    confidence NUMERIC(6, 4) NOT NULL,
    x1 NUMERIC(12, 4) NOT NULL,
    y1 NUMERIC(12, 4) NOT NULL,
    x2 NUMERIC(12, 4) NOT NULL,
    y2 NUMERIC(12, 4) NOT NULL,
    detection_timestamp TIMESTAMPTZ NOT NULL,
    CONSTRAINT fk_detections_video_id
        FOREIGN KEY (video_id)
        REFERENCES videos (video_id)
        ON DELETE CASCADE,
    CONSTRAINT fk_detections_frame_id
        FOREIGN KEY (frame_id)
        REFERENCES frames (frame_id)
        ON DELETE CASCADE,
    CONSTRAINT uq_detections_frame_object
        UNIQUE (frame_id, class_id, x1, y1, x2, y2),
    CONSTRAINT ck_detections_confidence
        CHECK (confidence >= 0 AND confidence <= 1),
    CONSTRAINT ck_detections_boxes
        CHECK (x2 >= x1 AND y2 >= y1)
);

CREATE INDEX IF NOT EXISTS idx_detections_video_id
    ON detections (video_id);

CREATE INDEX IF NOT EXISTS idx_detections_frame_id
    ON detections (frame_id);

CREATE TABLE IF NOT EXISTS frame_detection_status (
    frame_id UUID PRIMARY KEY,
    video_id UUID NOT NULL,
    processing_status VARCHAR(32) NOT NULL,
    object_count INTEGER NOT NULL DEFAULT 0,
    processing_timestamp TIMESTAMPTZ NOT NULL,
    error_message TEXT,
    CONSTRAINT fk_frame_detection_status_frame_id
        FOREIGN KEY (frame_id)
        REFERENCES frames (frame_id)
        ON DELETE CASCADE,
    CONSTRAINT fk_frame_detection_status_video_id
        FOREIGN KEY (video_id)
        REFERENCES videos (video_id)
        ON DELETE CASCADE,
    CONSTRAINT ck_frame_detection_status
        CHECK (processing_status IN ('success', 'failed'))
);

CREATE INDEX IF NOT EXISTS idx_frame_detection_status_video_id
    ON frame_detection_status (video_id);

CREATE INDEX IF NOT EXISTS idx_frame_detection_status_status
    ON frame_detection_status (processing_status);
