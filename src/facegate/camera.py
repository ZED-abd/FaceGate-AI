"""Safe webcam session lifecycle management and frame annotation."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from typing import Any

import numpy as np

from facegate.features import MatchResult, MatchStatus
from facegate.image_processing import BoundingBox


def _import_cv2() -> Any:
    try:
        import cv2
    except ImportError as exc:
        raise ImportError(
            "OpenCV (cv2) n'est pas installé. Exécutez `pip install -r requirements.txt`."
        ) from exc
    return cv2


class CameraError(RuntimeError):
    """Raised when a webcam cannot be opened or accessed."""


@contextmanager
def webcam_session(
    camera_index: int = 0,
    *,
    video_capture_factory: Callable[[int], Any] | None = None,
) -> Iterator[Any]:
    """Open a webcam and guarantee `cap.release()` on exit or exception."""
    factory = video_capture_factory
    if factory is None:
        cv2 = _import_cv2()
        factory = cv2.VideoCapture

    cap = factory(camera_index)
    try:
        if cap is None or not cap.isOpened():
            raise CameraError(
                f"Impossible d'ouvrir la webcam (index {camera_index}). "
                "Vérifiez qu'elle est branchée et disponible."
            )
        yield cap
    finally:
        if cap is not None:
            cap.release()


def read_frame_rgb(cap: Any, *, cv2_module: Any = None) -> np.ndarray | None:
    """Read a single frame from an opened capture object and convert BGR -> RGB."""
    ret, frame_bgr = cap.read()
    if not ret or frame_bgr is None or getattr(frame_bgr, "size", 0) == 0:
        return None
    cv2 = cv2_module if cv2_module is not None else _import_cv2()
    return np.asarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB), dtype=np.uint8)


def capture_single_frame_rgb(
    camera_index: int = 0,
    *,
    video_capture_factory: Callable[[int], Any] | None = None,
    cv2_module: Any = None,
) -> np.ndarray:
    """Capture one RGB frame and immediately release the webcam."""
    with webcam_session(camera_index, video_capture_factory=video_capture_factory) as cap:
        frame = read_frame_rgb(cap, cv2_module=cv2_module)
        if frame is None:
            raise CameraError("Aucune image n'a pu être lue depuis la webcam.")
        return frame


def annotate_rgb_image(
    image_rgb: np.ndarray,
    detections: Sequence[tuple[BoundingBox, MatchResult]],
    *,
    cv2_module: Any = None,
) -> np.ndarray:
    """Draw bounding boxes and raw cosine similarity labels onto a copy of an RGB image.

    Colors (RGB):
      - Green (46, 204, 113): AUTHORIZED_SIMULATED
      - Orange (243, 156, 18): DENIED_AMBIGUOUS
      - Red (231, 76, 60): DENIED_UNKNOWN / DENIED_INVALID
    """
    cv2 = cv2_module if cv2_module is not None else _import_cv2()
    canvas = image_rgb.copy()

    for (x, y, w, h), result in detections:
        if result.status == MatchStatus.AUTHORIZED_SIMULATED:
            color = (46, 204, 113)
        elif result.status == MatchStatus.DENIED_AMBIGUOUS:
            color = (243, 156, 18)
        else:
            color = (231, 76, 60)

        cv2.rectangle(canvas, (x, y), (x + w, y + h), color, 3)
        label = f"{result.label} | cos={result.score:.2f}"
        label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
        top_y = max(0, y - label_size[1] - 12)
        cv2.rectangle(canvas, (x, top_y), (x + label_size[0] + 10, y), color, -1)
        cv2.putText(canvas, label, (x + 5, max(12, y - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        sub_label = "SIMULATION: AUTORISE" if result.is_authorized else "SIMULATION: REFUSE"
        cv2.putText(canvas, sub_label, (x, y + h + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

    return canvas
