"""Unit tests for Stage 1 video ingestion. These tests do not require PostgreSQL."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from src.ingestion.video_ingestion import (
    calculate_duration_seconds,
    calculate_timestamp_seconds,
    discover_videos,
    extract_frames,
    get_file_hash,
    make_video_id,
    process_video,
    run_pipeline,
    validate_video,
)


def write_test_video(
    path: Path,
    *,
    fps: int = 10,
    width: int = 64,
    height: int = 48,
    frame_count: int = 30,
) -> Path:
    """Create a tiny synthetic video with OpenCV. Safe for 8 GB development machines."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (width, height))
    if not writer.isOpened():
        pytest.skip("OpenCV VideoWriter could not create an MP4 on this machine.")
    try:
        for index in range(frame_count):
            frame = np.zeros((height, width, 3), dtype=np.uint8)
            frame[:, :] = (index * 8 % 255, 40, 180)
            writer.write(frame)
    finally:
        writer.release()
    assert path.exists() and path.stat().st_size > 0
    return path


def test_empty_raw_directory(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    discovered = discover_videos(raw_dir)
    assert discovered == []


def test_discover_skips_unsupported_files(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    (raw_dir / "notes.txt").write_text("not a video", encoding="utf-8")
    video = write_test_video(raw_dir / "clip.mp4", frame_count=10)
    discovered = discover_videos(raw_dir)
    assert discovered == [video]


def test_valid_video_metadata_extraction(tmp_path: Path) -> None:
    video_path = write_test_video(
        tmp_path / "sample.mp4", fps=10, width=64, height=48, frame_count=25
    )
    is_valid, error, properties = validate_video(video_path)
    assert is_valid, error
    assert error == ""
    assert properties is not None
    assert properties["fps"] == pytest.approx(10, rel=0.05)
    assert properties["width"] == 64
    assert properties["height"] == 48
    assert properties["total_frames"] >= 20
    expected_duration = calculate_duration_seconds(properties["total_frames"], properties["fps"])
    assert properties["duration_seconds"] == expected_duration


def test_invalid_video_handling(tmp_path: Path) -> None:
    fake = tmp_path / "broken.mp4"
    fake.write_text("this is not a video file", encoding="utf-8")
    is_valid, error, properties = validate_video(fake)
    assert is_valid is False
    assert properties is None
    assert error

    missing = tmp_path / "missing.mp4"
    is_valid, error, properties = validate_video(missing)
    assert is_valid is False
    assert "does not exist" in error.lower()


def test_invalid_video_does_not_stop_pipeline(tmp_path: Path) -> None:
    raw = tmp_path / "data" / "raw"
    raw.mkdir(parents=True)
    (raw / "bad.mp4").write_text("corrupt", encoding="utf-8")
    write_test_video(raw / "good.mp4", fps=10, frame_count=20)
    (tmp_path / ".env").write_text("FRAME_INTERVAL_SECONDS=1\nREPROCESS_VIDEOS=false\n", encoding="utf-8")

    summary = run_pipeline(
        project_root=tmp_path,
        skip_database=True,
        reprocess=False,
        frame_interval_seconds=1,
    )
    assert summary["discovered"] == 2
    assert summary["success"] == 1
    assert summary["failed"] == 1


def test_frame_extraction(tmp_path: Path) -> None:
    video_path = write_test_video(tmp_path / "sample.mp4", fps=10, frame_count=30)
    is_valid, error, properties = validate_video(video_path)
    assert is_valid, error
    video_id = make_video_id(get_file_hash(video_path))
    records = extract_frames(
        path=video_path,
        video_id=video_id,
        frames_dir=tmp_path / "frames",
        fps=float(properties["fps"]),
        interval_seconds=1,
    )
    assert records
    for record in records:
        assert Path(record["frame_path"]).exists()
        assert record["video_id"] == video_id
        assert record["width"] == properties["width"]
        assert record["height"] == properties["height"]
    # 30 frames at 10 fps, one per second -> about 3 images (0s, 1s, 2s)
    assert 2 <= len(records) <= 5


def test_timestamp_calculation() -> None:
    assert calculate_timestamp_seconds(0, 10) == 0
    assert calculate_timestamp_seconds(20, 10) == 2.0
    assert calculate_timestamp_seconds(5, 25) == 0.2
    with pytest.raises(ValueError):
        calculate_timestamp_seconds(1, 0)


def test_duration_calculation() -> None:
    assert calculate_duration_seconds(300, 30) == 10
    assert calculate_duration_seconds(10, 0) is None


def test_duplicate_video_handling(tmp_path: Path) -> None:
    frames_dir = tmp_path / "frames"
    processed_dir = tmp_path / "processed"
    video_path = write_test_video(tmp_path / "sample.mp4", fps=10, frame_count=15)

    first = process_video(
        path=video_path,
        frames_dir=frames_dir,
        processed_dir=processed_dir,
        interval_seconds=1,
        engine=None,
        reprocess=False,
    )
    second = process_video(
        path=video_path,
        frames_dir=frames_dir,
        processed_dir=processed_dir,
        interval_seconds=1,
        engine=None,
        reprocess=False,
    )
    third = process_video(
        path=video_path,
        frames_dir=frames_dir,
        processed_dir=processed_dir,
        interval_seconds=1,
        engine=None,
        reprocess=True,
    )

    assert first["status"] == "success"
    assert first["frames"] > 0
    assert second["skipped"] is True
    assert second["status"] == "skipped"
    assert third["skipped"] is False
    assert third["status"] == "success"
    assert get_file_hash(video_path) == get_file_hash(video_path)
