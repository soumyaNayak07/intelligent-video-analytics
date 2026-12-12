-- Stage 3 tracking verification queries.
-- Run against video_analytics in pgAdmin.

-- 1. Number of video tracking records.
SELECT COUNT(*) AS video_tracking_status_count
FROM video_tracking_status;

-- 2. Number of tracks.
SELECT COUNT(*) AS track_count
FROM tracks;

-- 3. Number of tracked detection records.
SELECT COUNT(*) AS tracked_detection_count
FROM tracked_detections;

-- 4. Tracking IDs and their object classes.
SELECT
    t.tracker_id,
    t.class_id,
    t.class_name,
    t.total_detections,
    t.first_seen_timestamp,
    t.last_seen_timestamp
FROM tracks t
ORDER BY t.video_id, t.tracker_id;

-- 5. Number of frames associated with each track.
SELECT
    t.track_id,
    t.tracker_id,
    t.class_name,
    COUNT(DISTINCT td.frame_id) AS frame_count
FROM tracks t
LEFT JOIN tracked_detections td ON td.track_id = t.track_id
GROUP BY t.track_id, t.tracker_id, t.class_name
ORDER BY t.tracker_id;

-- 6. First and last observed timestamps.
SELECT
    tracker_id,
    class_name,
    first_seen_timestamp,
    last_seen_timestamp
FROM tracks
ORDER BY tracker_id;

-- 7. Tracking results joined with original video and frame tables.
SELECT
    v.video_name,
    f.frame_number,
    f.timestamp_seconds,
    d.class_name,
    d.confidence AS original_confidence,
    td.tracker_id,
    td.confidence AS tracked_confidence,
    td.x1,
    td.y1,
    td.x2,
    td.y2
FROM tracked_detections td
JOIN tracks t ON t.track_id = td.track_id
JOIN videos v ON v.video_id = td.video_id
JOIN frames f ON f.frame_id = td.frame_id
JOIN detections d ON d.detection_id = td.detection_id
ORDER BY v.video_name, f.frame_number, td.tracker_id;

-- 8. Tracks with no associated detections.
SELECT t.track_id, t.tracker_id, t.class_name
FROM tracks t
LEFT JOIN tracked_detections td ON td.track_id = t.track_id
WHERE td.track_id IS NULL;

-- 9. Duplicate tracked detections.
SELECT frame_id, detection_id, COUNT(*) AS duplicate_count
FROM tracked_detections
GROUP BY frame_id, detection_id
HAVING COUNT(*) > 1;

-- 10. Tracking results per frame.
SELECT
    f.frame_id,
    f.frame_number,
    f.timestamp_seconds,
    COUNT(td.tracked_detection_id) AS tracked_object_count
FROM frames f
LEFT JOIN tracked_detections td ON td.frame_id = f.frame_id
GROUP BY f.frame_id, f.frame_number, f.timestamp_seconds
ORDER BY f.frame_number;

-- 11. Frame tracking statuses.
SELECT
    processing_status,
    COUNT(*) AS frame_count
FROM frame_tracking_status
GROUP BY processing_status;

-- 12. Continuous tracking status and output videos.
SELECT
    video_id,
    processing_status,
    total_frames,
    frames_processed,
    frame_stride,
    fps,
    confidence,
    image_size,
    unique_track_count,
    observation_count,
    output_video_path,
    processing_timestamp,
    error_message
FROM continuous_tracking_status
ORDER BY processing_timestamp DESC;

-- 13. Continuous track totals.
SELECT
    ct.track,
    ct.tracker_id,
    ct.class_name,
    ct.first_frame_number,
    ct.last_frame_number,
    ct.first_seen_timestamp,
    ct.last_seen_timestamp,
    ct.total_observations
FROM (
    SELECT
        continuous_track_id AS track,
        tracker_id,
        class_name,
        first_frame_number,
        last_frame_number,
        first_seen_timestamp,
        last_seen_timestamp,
        total_observations
    FROM continuous_tracks
) ct
ORDER BY ct.tracker_id;

-- 14. Continuous observations per frame.
SELECT
    frame_number,
    timestamp_seconds,
    COUNT(*) AS observation_count,
    COUNT(DISTINCT tracker_id) AS unique_track_count
FROM continuous_tracking_observations
GROUP BY frame_number, timestamp_seconds
ORDER BY frame_number;

-- 15. Continuous duplicate observations.
SELECT video_id, frame_number, tracker_id, COUNT(*) AS duplicate_count
FROM continuous_tracking_observations
GROUP BY video_id, frame_number, tracker_id
HAVING COUNT(*) > 1;

-- 16. Continuous tracks joined to the source video.
SELECT
    v.video_name,
    ct.tracker_id,
    ct.class_name,
    ct.first_frame_number,
    ct.last_frame_number,
    ct.first_seen_timestamp,
    ct.last_seen_timestamp,
    ct.total_observations
FROM continuous_tracks ct
JOIN videos v ON v.video_id = ct.video_id
ORDER BY v.video_name, ct.tracker_id;
