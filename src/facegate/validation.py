"""Input validation and sanitization helpers for names, uploads, and CSV logs."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
import re
from typing import BinaryIO

from PIL import Image, UnidentifiedImageError

from facegate.config import AppConfig

DEFAULT_CONFIG = AppConfig()

# Allow ASCII/Unicode letters, digits, spaces, hyphens, and underscores only.
_ALLOWED_NAME_RE = re.compile(r"^[\w\- ]+$", re.UNICODE)
_WINDOWS_RESERVED_NAMES = frozenset(
    {
        "CON",
        "PRN",
        "AUX",
        "NUL",
        *(f"COM{i}" for i in range(1, 10)),
        *(f"LPT{i}" for i in range(1, 10)),
    }
)
_CSV_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")


class ValidationError(ValueError):
    """Raised when user-supplied text or image data fails validation."""


def sanitize_person_name(
    raw_name: str,
    *,
    max_length: int = DEFAULT_CONFIG.max_name_length,
) -> str:
    """Validate and normalize a profile label used as a directory name.

    Prevents path traversal, control characters, empty strings, and reserved
    Windows filenames while remaining readable.
    """
    if not isinstance(raw_name, str):
        raise ValidationError("Le nom doit être une chaîne de caractères.")

    # Collapse repeated whitespace and trim edges.
    cleaned = " ".join(raw_name.strip().split())
    if not cleaned:
        raise ValidationError("Le nom ne peut pas être vide.")
    if len(cleaned) > max_length:
        raise ValidationError(f"Le nom ne doit pas dépasser {max_length} caractères.")
    if ".." in cleaned or "/" in cleaned or "\\" in cleaned:
        raise ValidationError("Caractères de chemin interdits dans le nom.")
    if not _ALLOWED_NAME_RE.match(cleaned):
        raise ValidationError(
            "Le nom ne doit contenir que des lettres, chiffres, espaces, tirets ou underscores."
        )

    slug = cleaned.replace(" ", "_")
    if slug.upper() in _WINDOWS_RESERVED_NAMES:
        raise ValidationError("Ce nom est réservé par le système d'exploitation.")
    return slug


def validate_filename_extension(
    filename: str,
    *,
    allowed_extensions: tuple[str, ...] = DEFAULT_CONFIG.allowed_extensions,
) -> str:
    """Validate a filename extension and return it in lowercase."""
    if not filename or not isinstance(filename, str):
        raise ValidationError("Nom de fichier invalide.")
    ext = Path(filename).suffix.lower()
    if ext not in allowed_extensions:
        allowed = ", ".join(allowed_extensions)
        raise ValidationError(f"Format de fichier non autorisé ({ext or 'aucun'}). Autorisés : {allowed}.")
    return ext


def load_and_validate_image(
    source: bytes | BytesIO | BinaryIO | str | Path,
    *,
    filename: str | None = None,
    max_bytes: int = DEFAULT_CONFIG.max_upload_bytes,
    max_pixels: int = DEFAULT_CONFIG.max_image_pixels,
    allowed_extensions: tuple[str, ...] = DEFAULT_CONFIG.allowed_extensions,
) -> Image.Image:
    """Safely read, verify, and convert an uploaded or local image to RGB.

    Raises:
        ValidationError: If extension, size, pixel count, or image content is invalid.
    """
    if filename is not None:
        validate_filename_extension(filename, allowed_extensions=allowed_extensions)
    elif isinstance(source, (str, Path)):
        validate_filename_extension(str(source), allowed_extensions=allowed_extensions)

    raw_bytes: bytes
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.is_file():
            raise ValidationError("Fichier image introuvable.")
        file_size = path.stat().st_size
        if file_size == 0 or file_size > max_bytes:
            raise ValidationError(
                f"Taille de fichier invalide ({file_size} octets ; max {max_bytes})."
            )
        raw_bytes = path.read_bytes()
    elif isinstance(source, bytes):
        raw_bytes = source
    else:
        pos = None
        if hasattr(source, "tell") and hasattr(source, "seek"):
            try:
                pos = source.tell()
                source.seek(0)
            except OSError:
                pos = None
        raw_bytes = source.read(max_bytes + 1)
        if pos is not None and hasattr(source, "seek"):
            try:
                source.seek(pos)
            except OSError:
                pass

    if not raw_bytes:
        raise ValidationError("Fichier image vide.")
    if len(raw_bytes) > max_bytes:
        raise ValidationError(f"Fichier trop volumineux (max {max_bytes // (1024 * 1024)} Mo).")

    try:
        with Image.open(BytesIO(raw_bytes)) as img:
            width, height = img.size
            if width <= 0 or height <= 0:
                raise ValidationError("Dimensions d'image invalides.")
            if width * height > max_pixels:
                raise ValidationError("Résolution d'image trop élevée.")
            # Verify structure before decoding.
            img.verify()

        with Image.open(BytesIO(raw_bytes)) as img:
            img.load()
            if img.mode != "RGB":
                return img.convert("RGB")
            return img.copy()
    except ValidationError:
        raise
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as exc:
        raise ValidationError("Fichier image corrompu ou illisible.") from exc


def sanitize_csv_cell(value: object) -> str:
    """Neutralize potential CSV formula injection for spreadsheet applications."""
    text = str(value)
    if text and text[0] in _CSV_FORMULA_PREFIXES:
        return "'" + text
    return text
