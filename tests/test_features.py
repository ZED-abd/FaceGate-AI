"""Tests for feature extraction and cosine-similarity simulation matching."""

from __future__ import annotations

import numpy as np
import pytest

from conftest import FakeHaarDetector, FakeVGGModel
from facegate.features import (
    MatchStatus,
    cosine_similarity_score,
    extract_face_features,
    is_valid_embedding,
    match_embedding,
)


def test_is_valid_embedding() -> None:
    assert is_valid_embedding(np.array([1.0, 2.0, 3.0]))
    assert not is_valid_embedding(None)
    assert not is_valid_embedding(np.array([]))
    assert not is_valid_embedding(np.zeros(4))
    assert not is_valid_embedding(np.array([1.0, np.nan]))
    assert not is_valid_embedding(np.array([1.0, np.inf]))


def test_cosine_similarity_score_properties() -> None:
    assert cosine_similarity_score([1, 0, 0], [1, 0, 0]) == pytest.approx(1.0)
    assert cosine_similarity_score([1, 0, 0], [0, 1, 0]) == pytest.approx(0.0)
    assert cosine_similarity_score([1, 0, 0], [-1, 0, 0]) == pytest.approx(-1.0)

    with pytest.raises(ValueError):
        cosine_similarity_score([1, 0], [1, 0, 0])
    with pytest.raises(ValueError):
        cosine_similarity_score([0, 0], [1, 0])
    with pytest.raises(ValueError):
        cosine_similarity_score([np.nan, 1], [1, 0])


def test_extract_face_features_with_mock_models(synthetic_rgb: np.ndarray, fake_cv2) -> None:
    no_face = extract_face_features(
        synthetic_rgb,
        FakeHaarDetector([]),
        FakeVGGModel(),
        preprocess_fn=lambda x: x,
        cv2_module=fake_cv2,
    )
    assert no_face == []

    vgg = FakeVGGModel(output_vector=np.array([1.0, 0.5, 0.0, 0.2], dtype=np.float32))
    faces = extract_face_features(
        synthetic_rgb,
        FakeHaarDetector([(20, 20, 100, 100)]),
        vgg,
        preprocess_fn=lambda x: x,
        cv2_module=fake_cv2,
    )
    assert len(faces) == 1
    assert faces[0].bbox == (20, 20, 100, 100)
    assert faces[0].features.shape == (4,)
    assert vgg.calls == 1

    # Invalid zero-norm output is safely discarded.
    zero_vgg = FakeVGGModel(output_vector=np.zeros(4, dtype=np.float32))
    assert (
        extract_face_features(
            synthetic_rgb,
            FakeHaarDetector([(20, 20, 100, 100)]),
            zero_vgg,
            preprocess_fn=lambda x: x,
            cv2_module=fake_cv2,
        )
        == []
    )


def test_match_embedding_authorized_unknown_ambiguous_and_invalid() -> None:
    user_a = np.array([1.0, 0.0, 0.0])
    user_b = np.array([0.0, 1.0, 0.0])

    # Clear match above threshold and margin.
    ok = match_embedding(
        np.array([0.98, 0.1, 0.0]),
        [user_a, user_b],
        ["User_A", "User_B"],
        threshold=0.55,
        ambiguity_margin=0.05,
    )
    assert ok.status == MatchStatus.AUTHORIZED_SIMULATED
    assert ok.is_authorized is True
    assert ok.label == "User_A"

    # Two photos of the SAME person must NOT trigger ambiguity.
    same_person_ok = match_embedding(
        np.array([0.95, 0.1, 0.0]),
        [user_a, np.array([0.94, 0.12, 0.0]), user_b],
        ["User_A", "User_A", "User_B"],
        threshold=0.55,
        ambiguity_margin=0.05,
    )
    assert same_person_ok.status == MatchStatus.AUTHORIZED_SIMULATED

    # Below threshold -> UNKNOWN.
    unknown = match_embedding(
        np.array([0.1, 0.1, 1.0]),
        [user_a, user_b],
        ["User_A", "User_B"],
        threshold=0.55,
    )
    assert unknown.status == MatchStatus.DENIED_UNKNOWN
    assert unknown.label == "Inconnu"

    # Two distinct identities with near-identical scores above threshold -> AMBIGUOUS.
    ambiguous = match_embedding(
        np.array([0.71, 0.70, 0.0]),
        [user_a, user_b],
        ["User_A", "User_B"],
        threshold=0.55,
        ambiguity_margin=0.05,
    )
    assert ambiguous.status == MatchStatus.DENIED_AMBIGUOUS
    assert ambiguous.is_authorized is False
    assert ambiguous.label == "Ambigu"

    # Empty reference base -> UNKNOWN.
    empty = match_embedding(user_a, [], [])
    assert empty.status == MatchStatus.DENIED_UNKNOWN

    # Invalid query -> INVALID.
    invalid = match_embedding(np.zeros(3), [user_a], ["User_A"])
    assert invalid.status == MatchStatus.DENIED_INVALID

    # Dimension mismatch -> INVALID.
    mismatch = match_embedding(np.array([1.0, 0.0]), [user_a], ["User_A"])
    assert mismatch.status == MatchStatus.DENIED_INVALID
