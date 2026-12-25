"""Tests for safe webcam lifecycle management and frame annotation."""

from __future__ import annotations

import numpy as np
import pytest

from conftest import FakeVideoCapture
from facegate.camera import (
    CameraError,
    annotate_rgb_image,
    capture_single_frame_rgb,
    read_frame_rgb,
    webcam_session,
)
from facegate.features import MatchResult, MatchStatus


def test_webcam_session_always_releases_on_normal_exit() -> None:
    cap = FakeVideoCapture(opened=True)
    with webcam_session(0, video_capture_factory=lambda _i: cap) as active:
        assert active is cap
        assert not cap.released
    assert cap.released


def test_webcam_session_always_releases_on_exception() -> None:
    cap = FakeVideoCapture(opened=True)
    with pytest.raises(RuntimeError, match="boom"):
        with webcam_session(0, video_capture_factory=lambda _i: cap):
            raise RuntimeError("boom")
    assert cap.released


def test_webcam_session_releases_when_not_opened() -> None:
    cap = FakeVideoCapture(opened=False)
    with pytest.raises(CameraError):
        with webcam_session(0, video_capture_factory=lambda _i: cap):
            pass
    assert cap.released


def test_read_and_capture_single_frame_rgb(fake_cv2) -> None:
    bgr = np.zeros((10, 10, 3), dtype=np.uint8)
    bgr[..., 0] = 255  # Blue channel in BGR
    cap = FakeVideoCapture(frames=[(True, bgr)], opened=True)

    frame = capture_single_frame_rgb(0, video_capture_factory=lambda _i: cap, cv2_module=fake_cv2)
    assert frame.shape == (10, 10, 3)
    assert frame[0, 0, 2] == 255  # Converted to RGB blue channel
    assert cap.released

    empty_cap = FakeVideoCapture(frames=[(False, None)], opened=True)
    assert read_frame_rgb(empty_cap, cv2_module=fake_cv2) is None

    fail_cap = FakeVideoCapture(frames=[(False, None)], opened=True)
    with pytest.raises(CameraError):
        capture_single_frame_rgb(0, video_capture_factory=lambda _i: fail_cap, cv2_module=fake_cv2)
    assert fail_cap.released


def test_annotate_rgb_image_uses_raw_cosine_not_percentage(synthetic_rgb: np.ndarray, fake_cv2) -> None:
    original_copy = synthetic_rgb.copy()
    detections = [
        (
            (20, 20, 80, 80),
            MatchResult(status=MatchStatus.AUTHORIZED_SIMULATED, label="User_A", score=0.73),
        ),
        (
            (120, 20, 80, 80),
            MatchResult(status=MatchStatus.DENIED_AMBIGUOUS, label="Ambigu", score=0.61),
        ),
    ]
    out = annotate_rgb_image(synthetic_rgb, detections, cv2_module=fake_cv2)
    assert np.array_equal(synthetic_rgb, original_copy)
    assert out.shape == synthetic_rgb.shape
    assert any("cos=0.73" in text for text in fake_cv2.texts)
    assert any("SIMULATION" in text for text in fake_cv2.texts)
    assert all("%" not in text for text in fake_cv2.texts)
