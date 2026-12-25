"""Shared synthetic fixtures and fakes for FaceGate AI tests.

No real biometric photos, webcam devices, or downloaded VGG19 weights are used.
"""

from __future__ import annotations

from io import BytesIO
from typing import Any

import numpy as np
from PIL import Image
import pytest


def make_image_bytes(
    *,
    size: tuple[int, int] = (200, 200),
    mode: str = "RGB",
    fmt: str = "PNG",
    color: tuple[int, ...] | int = (120, 140, 160),
) -> bytes:
    """Generate synthetic in-memory image bytes."""
    img = Image.new(mode, size, color=color)
    buf = BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


class FakeCV2:
    """Minimal fake subset of OpenCV used in unit tests."""

    COLOR_RGB2GRAY = 7
    COLOR_BGR2RGB = 4
    FONT_HERSHEY_SIMPLEX = 0

    def __init__(self) -> None:
        self.rectangles: list[tuple[Any, ...]] = []
        self.texts: list[str] = []

    def cvtColor(self, img: np.ndarray, code: int) -> np.ndarray:
        if code == self.COLOR_RGB2GRAY:
            return img.mean(axis=2).astype(np.uint8)
        if code == self.COLOR_BGR2RGB:
            return img[..., ::-1].copy()
        raise ValueError(f"Unsupported color conversion code: {code}")

    def resize(self, img: np.ndarray, size: tuple[int, int]) -> np.ndarray:
        w, h = size
        return np.asarray(Image.fromarray(img).resize((w, h)), dtype=np.uint8)

    def rectangle(self, img: np.ndarray, pt1, pt2, color, thickness: int = 1) -> np.ndarray:
        self.rectangles.append((pt1, pt2, color, thickness))
        return img

    def getTextSize(self, text: str, font, scale: float, thickness: int):
        return (len(text) * 8, 14), 4

    def putText(self, img: np.ndarray, text: str, org, font, scale: float, color, thickness: int):
        self.texts.append(text)
        return img


class FakeHaarDetector:
    """Deterministic fake Haar Cascade classifier."""

    def __init__(self, boxes: list[tuple[int, int, int, int]] | None = None, *, is_empty: bool = False):
        self._boxes = boxes if boxes is not None else []
        self._is_empty = is_empty

    def empty(self) -> bool:
        return self._is_empty

    def detectMultiScale(self, gray, scaleFactor=1.3, minNeighbors=5, minSize=(60, 60)):
        return np.array(self._boxes, dtype=np.int32) if self._boxes else ()


class FakeVGGModel:
    """Deterministic fake VGG19 feature extractor returning 512-D or custom vectors."""

    def __init__(self, output_vector: np.ndarray | None = None, dim: int = 8):
        if output_vector is None:
            vec = np.zeros(dim, dtype=np.float32)
            vec[0] = 1.0
            output_vector = vec
        self._output = np.asarray(output_vector, dtype=np.float32)
        self.calls = 0

    def predict(self, batch: np.ndarray, verbose: int = 0) -> np.ndarray:
        self.calls += 1
        assert batch.ndim == 4 and batch.shape[0] == 1
        return self._output.reshape(1, -1)


class FakeVideoCapture:
    """Deterministic fake OpenCV VideoCapture tracking release state."""

    def __init__(self, frames: list[tuple[bool, np.ndarray | None]] | None = None, *, opened: bool = True):
        self._frames = list(frames) if frames is not None else []
        self._opened = opened
        self.released = False

    def isOpened(self) -> bool:
        return self._opened

    def read(self):
        if not self._frames:
            return False, None
        return self._frames.pop(0)

    def release(self) -> None:
        self.released = True


@pytest.fixture
def synthetic_rgb() -> np.ndarray:
    """A 240x240 synthetic RGB frame."""
    rng = np.random.default_rng(42)
    return rng.integers(0, 255, size=(240, 240, 3), dtype=np.uint8)


@pytest.fixture
def fake_cv2() -> FakeCV2:
    return FakeCV2()
