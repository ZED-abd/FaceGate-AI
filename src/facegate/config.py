"""Configuration defaults for the FaceGate AI simulation prototype."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class AppConfig:
    """Immutable configuration values for local execution."""

    known_faces_dir: Path = Path("Known_faces")
    log_file: Path = Path("simulation_log.csv")
    img_size: tuple[int, int] = (224, 224)
    default_similarity_threshold: float = 0.55
    min_similarity_threshold: float = 0.30
    max_similarity_threshold: float = 0.95
    threshold_step: float = 0.05
    ambiguity_margin: float = 0.05
    face_margin_ratio: float = 0.15
    haar_scale_factor: float = 1.3
    haar_min_neighbors: int = 5
    haar_min_size: tuple[int, int] = (60, 60)
    log_cooldown_seconds: float = 5.0
    max_upload_bytes: int = 5 * 1024 * 1024  # 5 MiB per image
    max_image_pixels: int = 25_000_000  # Guard against decompression bombs
    allowed_extensions: tuple[str, ...] = (".jpg", ".jpeg", ".png")
    default_webcam_max_frames: int = 100
    max_webcam_frames_limit: int = 300
    max_webcam_duration_seconds: float = 30.0
    max_name_length: int = 50
    max_log_rows_display: int = 20
