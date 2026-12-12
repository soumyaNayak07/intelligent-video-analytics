"""Unit tests for Stage 3 ByteTrack tracking. No real database or GPU required."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from src.tracking.object_tracking import (
    create_bytetrack_tracker,
    detect_and_track_frame,
    detections_to_ultralytics_boxes,
    draw_continuous_tracking,
    load_tracking_config,
    make_track_id,
    make_tracked_detection_id,
    update_tracker,
    validate_tracking_frame,
)


def tracking_config() -> dict[str, object]:
    return {
        "track_high_thresh": 0.25,
        "track_low_thresh": 0.10,
        "new_track_thresh": 0.25,
        "match_thresh": 0.8,
        "track_buffer": 30,
        "fuse_score": True,
        "reprocess": False,
        "log_level": "INFO",
        "stride": 1,
        "continuous_confidence": 0.25,
        "continuous_image_size": 640,
        "model_name": "yolo11n.pt",
        "device": "cpu",
    }


def detection(
    detection_id: str,
    *,
    class_id: int = 2,
    class_name: str = "car",
    x1: float = 10,
    y1: float = 10,
    x2: float = 50,
    y2: float = 50,
    confidence: float = 0.9,
) -> dict[str, object]:
    return {
        "detection_id": detection_id,
        "video_id": "22222222-2222-2222-2222-222222222222",
        "frame_id": "11111111-1111-1111-1111-111111111111",
        "class_id": class_id,
        "class_name": class_name,
        "confidence": confidence,
        "x1": x1,
        "y1": y1,
        "x2": x2,
        "y2": y2,
    }


def test_tracking_id_is_stable() -> None:
    first = make_track_id("video-1", 7)
    second = make_track_id("video-1", 7)
    assert first == second
    assert first != make_track_id("video-2", 7)


def test_tracked_detection_id_is_stable() -> None:
    first = make_tracked_detection_id("frame-1", "detection-1", 7)
    second = make_tracked_detection_id("frame-1", "detection-1", 7)
    assert first == second
    assert first != make_tracked_detection_id("frame-1", "detection-2", 7)


def test_postgres_detections_convert_to_ultralytics_boxes() -> None:
    boxes, detections = detections_to_ultralytics_boxes(
        [detection("detection-1")],
        (100, 100),
    )
    assert len(detections) == 1
    assert boxes.xyxy.shape == (1, 4)
    assert boxes.cls.shape == (1,)


def test_same_object_association_across_frames() -> None:
    tracker = create_bytetrack_tracker(tracking_config())
    first = update_tracker(
        tracker,
        [detection("detection-1")],
        np.zeros((100, 100, 3), dtype=np.uint8),
    )
    second = update_tracker(
        tracker,
        [detection("detection-2", x1=12, y1=12, x2=52, y2=52)],
        np.zeros((100, 100, 3), dtype=np.uint8),
    )
    assert first
    assert second
    assert first[0]["tracker_id"] == second[0]["tracker_id"]


def test_different_objects_receive_different_tracking_ids() -> None:
    tracker = create_bytetrack_tracker(tracking_config())
    observations = update_tracker(
        tracker,
        [
            detection("detection-1", x1=10, y1=10, x2=50, y2=50),
            detection(
                "detection-2",
                class_id=5,
                class_name="bus",
                x1=60,
                y1=60,
                x2=100,
                y2=100,
            ),
        ],
        np.zeros((120, 120, 3), dtype=np.uint8),
    )
    assert len(observations) == 2
    assert observations[0]["tracker_id"] != observations[1]["tracker_id"]
    assert observations[0]["class_name"] == "car"
    assert observations[1]["class_name"] == "bus"


def test_zero_detection_frame_returns_no_observations() -> None:
    tracker = create_bytetrack_tracker(tracking_config())
    observations = update_tracker(
        tracker,
        [],
        np.zeros((100, 100, 3), dtype=np.uint8),
    )
    assert observations == []


def test_missing_frame_is_reported(tmp_path: Path) -> None:
    image, error = validate_tracking_frame(
        {"frame_path": str(tmp_path / "missing.jpg")}
    )
    assert image is None
    assert error is not None
    assert "missing" in error.lower()


def test_invalid_frame_is_reported(tmp_path: Path) -> None:
    frame_path = tmp_path / "bad.jpg"
    frame_path.write_bytes(b"not an image")
    image, error = validate_tracking_frame({"frame_path": str(frame_path)})
    assert image is None
    assert error is not None
    assert "could not read" in error.lower()


def test_tracking_config_is_loaded(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("BYTETRACK_TRACK_BUFFER", "40")
    monkeypatch.setenv("BYTETRACK_HIGH_THRESH", "0.4")
    monkeypatch.setenv("REPROCESS_TRACKING", "true")
    monkeypatch.setenv("CONTINUOUS_TRACK_FRAME_STRIDE", "3")
    monkeypatch.setenv("CONTINUOUS_TRACK_CONFIDENCE", "0.35")
    monkeypatch.setenv("CONTINUOUS_TRACK_IMAGE_SIZE", "480")
    monkeypatch.setenv("YOLO_DEVICE", "cpu")
    config = load_tracking_config(tmp_path / "missing.env")
    assert config["track_buffer"] == 40
    assert config["track_high_thresh"] == 0.4
    assert config["reprocess"] is True
    assert config["stride"] == 3
    assert config["continuous_confidence"] == 0.35
    assert config["continuous_image_size"] == 480
    assert config["device"] == "cpu"


def test_continuous_empty_detections_use_empty_tracker_input() -> None:
    class EmptyModel:
        def predict(self, **_kwargs):
            return []

    tracker = create_bytetrack_tracker(tracking_config())
    observations = detect_and_track_frame(
        EmptyModel(),
        tracker,
        np.zeros((100, 100, 3), dtype=np.uint8),
        tracking_config(),
    )
    assert observations == []


def test_continuous_annotated_frame_is_drawn() -> None:
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    annotated = draw_continuous_tracking(
        frame,
        [{
            "tracker_id": 7,
            "class_name": "car",
            "confidence": 0.8,
            "x1": 10,
            "y1": 10,
            "x2": 50,
            "y2": 50,
        }],
    )
    assert annotated.shape == frame.shape
    assert not np.array_equal(annotated, frame)
