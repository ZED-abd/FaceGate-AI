"""Tests for name validation, image upload checks, and CSV sanitization."""

from __future__ import annotations

import pytest

from conftest import make_image_bytes
from facegate.validation import (
    ValidationError,
    load_and_validate_image,
    sanitize_csv_cell,
    sanitize_person_name,
    validate_filename_extension,
)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("User_A", "User_A"),
        ("  Alice   Test  ", "Alice_Test"),
        ("demo-user-01", "demo-user-01"),
        ("Élodie", "Élodie"),
    ],
)
def test_sanitize_person_name_valid(raw: str, expected: str) -> None:
    assert sanitize_person_name(raw) == expected


@pytest.mark.parametrize(
    "bad_name",
    [
        "",
        "   ",
        "../admin",
        "..\\secret",
        "user/sub",
        "user\\sub",
        "CON",
        "nul",
        "COM1",
        "alice$1",
        "a" * 51,
        "name;rm",
    ],
)
def test_sanitize_person_name_rejects_unsafe_values(bad_name: str) -> None:
    with pytest.raises(ValidationError):
        sanitize_person_name(bad_name)


def test_validate_filename_extension() -> None:
    assert validate_filename_extension("sample.JPG") == ".jpg"
    assert validate_filename_extension("sample.png") == ".png"
    with pytest.raises(ValidationError):
        validate_filename_extension("script.exe")
    with pytest.raises(ValidationError):
        validate_filename_extension("noext")


@pytest.mark.parametrize("mode", ["RGB", "RGBA", "L", "P"])
def test_load_and_validate_image_converts_to_rgb(mode: str) -> None:
    color = 128 if mode in ("L", "P") else (10, 20, 30, 255)[: len(mode)]
    raw = make_image_bytes(size=(64, 64), mode=mode, fmt="PNG", color=color)
    img = load_and_validate_image(raw, filename="test.png")
    assert img.mode == "RGB"
    assert img.size == (64, 64)


def test_load_and_validate_image_rejects_corrupt_empty_and_oversized() -> None:
    with pytest.raises(ValidationError):
        load_and_validate_image(b"", filename="empty.jpg")

    with pytest.raises(ValidationError):
        load_and_validate_image(b"not-a-real-image", filename="fake.png")

    raw = make_image_bytes(size=(64, 64), fmt="PNG")
    with pytest.raises(ValidationError):
        load_and_validate_image(raw, filename="big.png", max_bytes=10)

    with pytest.raises(ValidationError):
        load_and_validate_image(raw, filename="dense.png", max_pixels=100)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("=SUM(A1:A2)", "'=SUM(A1:A2)"),
        ("+cmd", "'+cmd"),
        ("-10", "'-10"),
        ("@evil", "'@evil"),
        ("User_A", "User_A"),
    ],
)
def test_sanitize_csv_cell(raw: str, expected: str) -> None:
    assert sanitize_csv_cell(raw) == expected
