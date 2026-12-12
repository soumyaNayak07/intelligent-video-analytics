"""Unit tests for Stage 2. No GPU or real PostgreSQL is required."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from src.detection.object_detection import (
    convert_detection_result,
    draw_detections,
    load_frame_image,
    make_detection_id,
)


class ArrayValue:
    def __init__(self, value: list[float]) -> None:
        self.value = np.array(value)

    def detach(self) -> "ArrayValue":
        return self

    def cpu(self) -> "ArrayValue":
        return self

    def numpy(self) -> np.ndarray:
        return self.value


class FakeBox:
    def __init__(self) -> None:
        self.xyxy = [ArrayValue([10.0, 20.0, 100.0, 80.0])]
        self.conf = [ArrayValue([0.876])]
        self.cls = [ArrayValue([2.0])]


class FakeBoxes:
    def __iter__(self):
        yield FakeBox()


class FakeResult:
    boxes = FakeBoxes()
    names = {2: "car"}


def test_detection_module_imports() -> None:
    assert callable(convert_detection_result)
    assert callable(make_detection_id)


def test_load_frame_image_missing(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_frame_image(str(tmp_path / "missing.jpg"))


def test_load_frame_image_invalid(tmp_path: Path) -> None:
    path = tmp_path / "bad.jpg"
    path.write_bytes(b"not an image")
    with pytest.raises(ValueError):
        load_frame_image(str(path))


def test_load_frame_image_valid(tmp_path: Path) -> None:
    path = tmp_path / "frame.jpg"
    cv2.imwrite(str(path), np.zeros((48, 64, 3), dtype=np.uint8))
    image = load_frame_image(str(path))
    assert image.shape == (48, 64, 3)


def test_detection_result_conversion() -> None:
    frame = {
        "frame_id": "11111111-1111-1111-1111-111111111111",
        "video_id": "22222222-2222-2222-2222-222222222222",
    }
    records = convert_detection_result(
        frame,
        FakeResult(),
        detection_timestamp=__import__("datetime").datetime.now(
            __import__("datetime").timezone.utc
        ),
    )
    assert len(records) == 1
    record = records[0]
    assert record["video_id"] == frame["video_id"]
    assert record["frame_id"] == frame["frame_id"]
    assert record["class_id"] == 2
    assert record["class_name"] == "car"
    assert record["confidence"] == pytest.approx(0.876)
    assert record["x1"] == 10
    assert record["y1"] == 20
    assert record["x2"] == 100
    assert record["y2"] == 80


def test_bounding_boxes_are_rendered(tmp_path: Path) -> None:
    image = np.zeros((100, 120, 3), dtype=np.uint8)
    records = [
        {
            "class_name": "car",
            "confidence": 0.87,
            "x1": 10,
            "y1": 20,
            "x2": 100,
            "y2": 80,
        }
    ]
    annotated = draw_detections(image, records)
    assert annotated.shape == image.shape
    assert not np.array_equal(annotated, image)


def test_duplicate_detection_id_is_stable() -> None:
    first = make_detection_id("frame-1", 2, 10, 20, 100, 80)
    second = make_detection_id("frame-1", 2, 10, 20, 100, 80)
    assert first == second
    assert first != make_detection_id("frame-1", 2, 11, 20, 100, 80)


def test_reprocessing_strategy_is_configurable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("REPROCESS_DETECTION_FRAMES", "true")
    monkeypatch.setenv("YOLO_CONFIDENCE", "0.4")
    monkeypatch.setenv("YOLO_IMAGE_SIZE", "480")

    from src.detection.object_detection import load_detection_config

    config = load_detection_config(Path.cwd() / ".env")
    assert config["reprocess"] is True
    assert config["confidence"] == 0.4
    assert config["image_size"] == 480
