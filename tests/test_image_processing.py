"""Tests for Haar Cascade detection wrappers and VGG19 preprocessing."""

from __future__ import annotations

import numpy as np
import pytest

from conftest import FakeHaarDetector
from facegate.image_processing import (
    crop_face,
    detect_faces,
    load_haar_detector,
    prepare_vgg19_input,
    validate_rgb_image,
)


def test_validate_rgb_image_checks_shape_and_dtype(synthetic_rgb: np.ndarray) -> None:
    assert validate_rgb_image(synthetic_rgb).dtype == np.uint8

    float_img = synthetic_rgb.astype(np.float32)
    converted = validate_rgb_image(float_img)
    assert converted.dtype == np.uint8

    with pytest.raises(ValueError):
        validate_rgb_image(np.array([], dtype=np.uint8))
    with pytest.raises(ValueError):
        validate_rgb_image(np.zeros((100, 100), dtype=np.uint8))
    with pytest.raises(ValueError):
        validate_rgb_image(np.zeros((100, 100, 4), dtype=np.uint8))


def test_load_haar_detector_raises_when_empty(fake_cv2) -> None:
    fake_cv2.data = type("Data", (), {"haarcascades": "/fake/"})()
    fake_cv2.CascadeClassifier = lambda path: FakeHaarDetector(is_empty=True)
    with pytest.raises(RuntimeError):
        load_haar_detector(cv2_module=fake_cv2)


def test_detect_faces_clamps_and_handles_empty(synthetic_rgb: np.ndarray, fake_cv2) -> None:
    empty_detector = FakeHaarDetector(boxes=[])
    assert detect_faces(synthetic_rgb, empty_detector, cv2_module=fake_cv2) == []

    detector = FakeHaarDetector(boxes=[(-10, -5, 100, 100), (200, 200, 80, 80), (0, 0, 0, 50)])
    boxes = detect_faces(synthetic_rgb, detector, cv2_module=fake_cv2)
    assert boxes == [(0, 0, 90, 95), (200, 200, 40, 40)]

    with pytest.raises(RuntimeError):
        detect_faces(synthetic_rgb, FakeHaarDetector(is_empty=True), cv2_module=fake_cv2)


def test_crop_face_applies_clamped_margin(synthetic_rgb: np.ndarray) -> None:
    cropped = crop_face(synthetic_rgb, (50, 50, 100, 100), margin_ratio=0.15)
    assert cropped.shape == (130, 130, 3)

    edge_crop = crop_face(synthetic_rgb, (0, 0, 100, 100), margin_ratio=0.2)
    assert edge_crop.shape == (120, 120, 3)

    with pytest.raises(ValueError):
        crop_face(synthetic_rgb, (10, 10, 0, 50))
    with pytest.raises(ValueError):
        crop_face(synthetic_rgb, (10, 10, 50, 50), margin_ratio=-0.1)


def test_prepare_vgg19_input_shape_and_preprocess(synthetic_rgb: np.ndarray, fake_cv2) -> None:
    seen: dict[str, tuple[int, ...]] = {}

    def fake_preprocess(batch: np.ndarray) -> np.ndarray:
        seen["shape"] = batch.shape
        return batch - 127.5

    tensor = prepare_vgg19_input(
        synthetic_rgb,
        target_size=(224, 224),
        preprocess_fn=fake_preprocess,
        cv2_module=fake_cv2,
    )
    assert seen["shape"] == (1, 224, 224, 3)
    assert tensor.shape == (1, 224, 224, 3)
    assert tensor.dtype == np.float32
