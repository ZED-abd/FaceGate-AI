"""Local storage for reference images and simulation CSV logs."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np
import pandas as pd

from facegate.config import AppConfig
from facegate.features import extract_face_features
from facegate.validation import (
    ValidationError,
    load_and_validate_image,
    sanitize_csv_cell,
    sanitize_person_name,
)

DEFAULT_CONFIG = AppConfig()
LOG_COLUMNS = ["timestamp", "label", "status", "cosine_score", "note"]


@dataclass
class EnrollmentReport:
    """Summary returned when scanning reference images in `Known_faces/`."""

    encodings: list[np.ndarray] = field(default_factory=list)
    names: list[str] = field(default_factory=list)
    skipped_invalid: int = 0
    skipped_no_face: int = 0
    skipped_multiple_faces: int = 0
    warnings: list[str] = field(default_factory=list)

    @property
    def profile_count(self) -> int:
        return len(set(self.names))

    @property
    def image_count(self) -> int:
        return len(self.encodings)


@dataclass
class SaveProfileResult:
    """Outcome of saving uploaded reference images for a profile label."""

    sanitized_name: str
    saved_paths: list[Path] = field(default_factory=list)
    rejected: list[str] = field(default_factory=list)


def save_uploaded_face_images(
    raw_name: str,
    uploaded_items: Sequence[tuple[str, bytes]],
    *,
    known_faces_dir: Path = DEFAULT_CONFIG.known_faces_dir,
    config: AppConfig = DEFAULT_CONFIG,
    face_validator: Callable[[np.ndarray], int] | None = None,
) -> SaveProfileResult:
    """Validate and save uploaded face images into a safe subdirectory.

    Args:
        raw_name: User-supplied profile label (sanitized before creating folders).
        uploaded_items: Sequence of `(filename, raw_bytes)` tuples.
        known_faces_dir: Base directory for reference profiles.
        config: App configuration with size/extension limits.
        face_validator: Optional callable returning number of detected faces in an RGB array.
            When supplied, images with 0 faces or >1 faces are rejected.
    """
    safe_name = sanitize_person_name(raw_name, max_length=config.max_name_length)
    if not uploaded_items:
        raise ValidationError("Aucune image fournie.")

    base_dir = Path(known_faces_dir).resolve()
    person_dir = (base_dir / safe_name).resolve()
    if person_dir.parent != base_dir:
        raise ValidationError("Chemin cible non autorisé.")

    valid_images: list[tuple[str, Any]] = []
    rejected: list[str] = []

    for filename, data in uploaded_items:
        try:
            pil_image = load_and_validate_image(
                data,
                filename=filename,
                max_bytes=config.max_upload_bytes,
                max_pixels=config.max_image_pixels,
                allowed_extensions=config.allowed_extensions,
            )
            if face_validator is not None:
                face_count = face_validator(np.asarray(pil_image, dtype=np.uint8))
                if face_count == 0:
                    rejected.append(f"{filename} : aucun visage détecté")
                    continue
                if face_count > 1:
                    rejected.append(f"{filename} : plusieurs visages détectés ({face_count})")
                    continue
            valid_images.append((filename, pil_image))
        except ValidationError as exc:
            rejected.append(f"{filename} : {exc}")

    saved_paths: list[Path] = []
    if valid_images:
        person_dir.mkdir(parents=True, exist_ok=True)
        for _filename, pil_image in valid_images:
            # Use a short random suffix to avoid overwriting existing photos.
            target = person_dir / f"{safe_name}_{uuid4().hex[:8]}.jpg"
            pil_image.save(target, format="JPEG", quality=92)
            saved_paths.append(target)

    return SaveProfileResult(
        sanitized_name=safe_name,
        saved_paths=saved_paths,
        rejected=rejected,
    )


def encode_known_faces(
    face_detector: Any,
    vgg_model: Any,
    *,
    known_faces_dir: Path = DEFAULT_CONFIG.known_faces_dir,
    config: AppConfig = DEFAULT_CONFIG,
    preprocess_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    cv2_module: Any = None,
    allow_multiple_faces: bool = False,
) -> EnrollmentReport:
    """Scan `known_faces_dir` and extract one embedding per valid single-face photo."""
    report = EnrollmentReport()
    base_dir = Path(known_faces_dir)
    if not base_dir.is_dir():
        return report

    for person_dir in sorted(p for p in base_dir.iterdir() if p.is_dir()):
        try:
            label = sanitize_person_name(person_dir.name, max_length=config.max_name_length)
        except ValidationError:
            report.warnings.append(f"Dossier ignoré (nom invalide) : {person_dir.name}")
            continue

        for img_path in sorted(p for p in person_dir.iterdir() if p.is_file()):
            if img_path.suffix.lower() not in config.allowed_extensions:
                continue
            try:
                pil_image = load_and_validate_image(
                    img_path,
                    max_bytes=config.max_upload_bytes,
                    max_pixels=config.max_image_pixels,
                    allowed_extensions=config.allowed_extensions,
                )
            except ValidationError:
                report.skipped_invalid += 1
                report.warnings.append(f"Image invalide ignorée : {label}/{img_path.name}")
                continue

            rgb = np.asarray(pil_image, dtype=np.uint8)
            faces = extract_face_features(
                rgb,
                face_detector,
                vgg_model,
                config=config,
                preprocess_fn=preprocess_fn,
                cv2_module=cv2_module,
            )
            if not faces:
                report.skipped_no_face += 1
                report.warnings.append(f"Aucun visage détecté : {label}/{img_path.name}")
                continue
            if len(faces) > 1 and not allow_multiple_faces:
                report.skipped_multiple_faces += 1
                report.warnings.append(
                    f"Photo ambiguë ignorée ({len(faces)} visages) : {label}/{img_path.name}"
                )
                continue

            report.encodings.append(faces[0].features)
            report.names.append(label)

    return report


def log_simulation_event(
    label: str,
    status: str,
    cosine_score: float,
    *,
    note: str = "",
    log_file: Path = DEFAULT_CONFIG.log_file,
    timestamp: datetime | None = None,
) -> Path:
    """Append a sanitized simulation event row to a local CSV file."""
    path = Path(log_file)
    path.parent.mkdir(parents=True, exist_ok=True)
    ts = (timestamp or datetime.now()).strftime("%Y-%m-%d %H:%M:%S")
    row = pd.DataFrame(
        [
            [
                ts,
                sanitize_csv_cell(label),
                sanitize_csv_cell(status),
                f"{float(cosine_score):.4f}",
                sanitize_csv_cell(note),
            ]
        ],
        columns=LOG_COLUMNS,
    )
    write_header = not path.exists() or path.stat().st_size == 0
    if not write_header:
        try:
            first_line = path.read_text(encoding="utf-8").splitlines()[0].strip()
            expected_header = ",".join(LOG_COLUMNS)
            if first_line != expected_header:
                raise ValueError(
                    f"Schéma CSV incompatible dans {path.name} "
                    f"(attendu : {expected_header})."
                )
        except OSError as exc:
            raise OSError(f"Impossible de lire le journal local : {exc}") from exc
    row.to_csv(path, mode="a", header=write_header, index=False, encoding="utf-8")
    return path


def read_simulation_log(
    log_file: Path = DEFAULT_CONFIG.log_file,
    *,
    max_rows: int = DEFAULT_CONFIG.max_log_rows_display,
) -> pd.DataFrame:
    """Read the latest rows from a local CSV log, returning an empty DataFrame if unavailable."""
    path = Path(log_file)
    if not path.is_file() or path.stat().st_size == 0:
        return pd.DataFrame(columns=LOG_COLUMNS)
    try:
        df = pd.read_csv(path, encoding="utf-8")
    except (OSError, pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError):
        return pd.DataFrame(columns=LOG_COLUMNS)
    if max_rows > 0:
        return df.tail(max_rows).iloc[::-1].reset_index(drop=True)
    return df.iloc[::-1].reset_index(drop=True)
