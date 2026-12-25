"""Tests for local enrollment storage and simulation CSV logging."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

from conftest import FakeHaarDetector, FakeVGGModel, make_image_bytes
from facegate.storage import (
    LOG_COLUMNS,
    encode_known_faces,
    log_simulation_event,
    read_simulation_log,
    save_uploaded_face_images,
)
from facegate.validation import ValidationError


def test_save_uploaded_face_images_valid_and_rejections(tmp_path: Path) -> None:
    good_png = make_image_bytes(size=(120, 120), fmt="PNG")
    result = save_uploaded_face_images(
        "  User A  ",
        [
            ("good1.png", good_png),
            ("good2.png", good_png),
            ("bad.exe", b"nope"),
            ("corrupt.jpg", b"not-an-image"),
        ],
        known_faces_dir=tmp_path,
    )
    assert result.sanitized_name == "User_A"
    assert len(result.saved_paths) == 2
    assert result.saved_paths[0] != result.saved_paths[1]
    assert len(result.rejected) == 2
    assert all(p.is_file() for p in result.saved_paths)

    with pytest.raises(ValidationError):
        save_uploaded_face_images("../escape", [("a.png", good_png)], known_faces_dir=tmp_path)


def test_save_uploaded_face_images_enforces_single_face_validator(tmp_path: Path) -> None:
    img = make_image_bytes(size=(120, 120), fmt="PNG")
    counts = iter([0, 2, 1])

    result = save_uploaded_face_images(
        "User_B",
        [("none.png", img), ("two.png", img), ("one.png", img)],
        known_faces_dir=tmp_path,
        face_validator=lambda _rgb: next(counts),
    )
    assert len(result.saved_paths) == 1
    assert len(result.rejected) == 2
    assert "aucun visage" in result.rejected[0]
    assert "plusieurs visages" in result.rejected[1]


def test_encode_known_faces_reports_skipped_and_ambiguous(tmp_path: Path, fake_cv2) -> None:
    # Missing directory returns empty report cleanly.
    empty_report = encode_known_faces(
        FakeHaarDetector([]),
        FakeVGGModel(),
        known_faces_dir=tmp_path / "missing",
        preprocess_fn=lambda x: x,
        cv2_module=fake_cv2,
    )
    assert empty_report.profile_count == 0
    assert empty_report.image_count == 0

    user_dir = tmp_path / "User_A"
    user_dir.mkdir()
    (user_dir / "valid.png").write_bytes(make_image_bytes(size=(120, 120), fmt="PNG"))
    (user_dir / "corrupt.jpg").write_bytes(b"broken")

    report = encode_known_faces(
        FakeHaarDetector([(10, 10, 80, 80)]),
        FakeVGGModel(output_vector=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)),
        known_faces_dir=tmp_path,
        preprocess_fn=lambda x: x,
        cv2_module=fake_cv2,
    )
    assert report.profile_count == 1
    assert report.image_count == 1
    assert report.skipped_invalid == 1

    # Multiple faces are rejected by default as ambiguous.
    multi_report = encode_known_faces(
        FakeHaarDetector([(0, 0, 50, 50), (60, 60, 50, 50)]),
        FakeVGGModel(),
        known_faces_dir=tmp_path,
        preprocess_fn=lambda x: x,
        cv2_module=fake_cv2,
    )
    assert multi_report.image_count == 0
    assert multi_report.skipped_multiple_faces == 1


def test_log_and_read_simulation_events(tmp_path: Path) -> None:
    log_path = tmp_path / "simulation_log.csv"
    assert read_simulation_log(log_path).empty

    log_simulation_event(
        "=MALICIOUS",
        "REFUSÉ — INCONNU (SIMULATION)",
        0.1234,
        note="unit_test",
        log_file=log_path,
        timestamp=datetime(2026, 1, 1, 10, 0, 0),
    )
    log_simulation_event(
        "User_A",
        "AUTORISÉ (SIMULATION)",
        0.8456,
        note="unit_test",
        log_file=log_path,
        timestamp=datetime(2026, 1, 1, 10, 0, 5),
    )

    df = read_simulation_log(log_path, max_rows=10)
    assert list(df.columns) == LOG_COLUMNS
    assert len(df) == 2
    # Most recent first.
    assert df.iloc[0]["label"] == "User_A"
    assert df.iloc[1]["label"] == "'=MALICIOUS"

    # Rejects incompatible existing CSV header instead of corrupting the file.
    legacy_path = tmp_path / "legacy.csv"
    legacy_path.write_text("Date/Heure,Personne,Statut\n2026-01-01,X,OK\n", encoding="utf-8")
    with pytest.raises(ValueError):
        log_simulation_event("User_A", "AUTORISÉ", 0.9, log_file=legacy_path)
