"""OpenCV Haar Cascade face detection and VGG19 image preprocessing."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
from PIL import Image

from facegate.config import AppConfig

DEFAULT_CONFIG = AppConfig()
BoundingBox = tuple[int, int, int, int]


def _import_cv2() -> Any:
    try:
        import cv2
    except ImportError as exc:
        raise ImportError(
            "OpenCV (cv2) n'est pas installé. Exécutez `pip install -r requirements.txt`."
        ) from exc
    return cv2


def _default_vgg19_preprocess(batch: np.ndarray) -> np.ndarray:
    try:
        from tensorflow.keras.applications.vgg19 import preprocess_input
    except ImportError as exc:
        raise ImportError(
            "TensorFlow/Keras n'est pas installé. Exécutez `pip install -r requirements.txt`."
        ) from exc
    return np.asarray(preprocess_input(batch), dtype=np.float32)


def load_haar_detector(
    cascade_path: str | None = None,
    *,
    cv2_module: Any = None,
) -> Any:
    """Load and validate OpenCV's frontal-face Haar Cascade classifier."""
    cv2 = cv2_module if cv2_module is not None else _import_cv2()
    path = cascade_path or (cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    detector = cv2.CascadeClassifier(path)
    if detector is None or detector.empty():
        raise RuntimeError(f"Impossible de charger le classifieur Haar Cascade depuis : {path}")
    return detector


def validate_rgb_image(image: np.ndarray) -> np.ndarray:
    """Ensure an image is a non-empty 3-channel uint8 RGB array."""
    if not isinstance(image, np.ndarray):
        raise ValueError("L'image doit être un tableau NumPy.")
    if image.size == 0:
        raise ValueError("L'image est vide.")
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(
            f"Format d'image invalide : attendu (H, W, 3) RGB, reçu {image.shape}."
        )
    if image.shape[0] < 2 or image.shape[1] < 2:
        raise ValueError(f"Dimensions d'image insuffisantes : {image.shape[:2]}.")
    if image.dtype != np.uint8:
        return np.clip(image, 0, 255).astype(np.uint8)
    return image


def detect_faces(
    image_rgb: np.ndarray,
    face_detector: Any,
    *,
    scale_factor: float = DEFAULT_CONFIG.haar_scale_factor,
    min_neighbors: int = DEFAULT_CONFIG.haar_min_neighbors,
    min_size: tuple[int, int] = DEFAULT_CONFIG.haar_min_size,
    cv2_module: Any = None,
) -> list[BoundingBox]:
    """Detect frontal faces in an RGB image and return clamped bounding boxes."""
    valid_image = validate_rgb_image(image_rgb)
    if face_detector is None:
        raise ValueError("Le détecteur de visages n'est pas initialisé.")
    if hasattr(face_detector, "empty") and face_detector.empty():
        raise RuntimeError("Le détecteur de visages Haar Cascade est vide ou invalide.")

    cv2 = cv2_module if cv2_module is not None else _import_cv2()
    gray = cv2.cvtColor(valid_image, cv2.COLOR_RGB2GRAY)
    raw_faces = face_detector.detectMultiScale(
        gray,
        scaleFactor=scale_factor,
        minNeighbors=min_neighbors,
        minSize=min_size,
    )

    if raw_faces is None or len(raw_faces) == 0:
        return []

    img_h, img_w = valid_image.shape[:2]
    boxes: list[BoundingBox] = []
    for box in raw_faces:
        x, y, w, h = (int(v) for v in box)
        if w <= 0 or h <= 0:
            continue
        x1 = max(0, x)
        y1 = max(0, y)
        x2 = min(img_w, x + w)
        y2 = min(img_h, y + h)
        if x2 > x1 and y2 > y1:
            boxes.append((x1, y1, x2 - x1, y2 - y1))
    return boxes


def crop_face(
    image_rgb: np.ndarray,
    bbox: BoundingBox,
    *,
    margin_ratio: float = DEFAULT_CONFIG.face_margin_ratio,
) -> np.ndarray:
    """Crop a face region with a clamped relative margin."""
    valid_image = validate_rgb_image(image_rgb)
    x, y, w, h = bbox
    if w <= 0 or h <= 0:
        raise ValueError(f"Bounding box invalide : {bbox}.")
    if margin_ratio < 0:
        raise ValueError("margin_ratio doit être positif ou nul.")

    img_h, img_w = valid_image.shape[:2]
    margin = int(margin_ratio * max(w, h))
    y1 = max(0, y - margin)
    y2 = min(img_h, y + h + margin)
    x1 = max(0, x - margin)
    x2 = min(img_w, x + w + margin)

    crop = valid_image[y1:y2, x1:x2]
    if crop.size == 0:
        raise ValueError(f"Le découpage du visage est vide pour bbox={bbox}.")
    return crop


def resize_rgb_image(
    image_rgb: np.ndarray,
    target_size: tuple[int, int] = DEFAULT_CONFIG.img_size,
    *,
    cv2_module: Any = None,
) -> np.ndarray:
    """Resize an RGB image using OpenCV if provided/installed, else Pillow."""
    valid_image = validate_rgb_image(image_rgb)
    if cv2_module is not None:
        return np.asarray(cv2_module.resize(valid_image, target_size), dtype=np.uint8)
    try:
        cv2 = _import_cv2()
        return np.asarray(cv2.resize(valid_image, target_size), dtype=np.uint8)
    except ImportError:
        resized = Image.fromarray(valid_image).resize(target_size)
        return np.asarray(resized, dtype=np.uint8)


def prepare_vgg19_input(
    face_crop_rgb: np.ndarray,
    *,
    target_size: tuple[int, int] = DEFAULT_CONFIG.img_size,
    preprocess_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    cv2_module: Any = None,
) -> np.ndarray:
    """Resize and preprocess a cropped RGB face for VGG19 inference."""
    resized = resize_rgb_image(face_crop_rgb, target_size=target_size, cv2_module=cv2_module)
    batch = np.expand_dims(resized.astype(np.float32), axis=0)
    fn = preprocess_fn if preprocess_fn is not None else _default_vgg19_preprocess
    return np.asarray(fn(batch), dtype=np.float32)
