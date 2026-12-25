"""VGG19 feature extraction and cosine-similarity matching logic."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Any

import numpy as np

from facegate.config import AppConfig
from facegate.image_processing import (
    BoundingBox,
    crop_face,
    detect_faces,
    prepare_vgg19_input,
)

DEFAULT_CONFIG = AppConfig()


class MatchStatus(str, Enum):
    """Simulation decision states for a detected face."""

    AUTHORIZED_SIMULATED = "AUTORISÉ (SIMULATION)"
    DENIED_UNKNOWN = "REFUSÉ — INCONNU (SIMULATION)"
    DENIED_AMBIGUOUS = "REFUSÉ — AMBIGU (SIMULATION)"
    DENIED_INVALID = "REFUSÉ — DONNÉE INVALIDE"


@dataclass(frozen=True)
class FaceEmbedding:
    """Feature vector extracted from a detected face region."""

    bbox: BoundingBox
    features: np.ndarray


@dataclass(frozen=True)
class MatchResult:
    """Outcome of comparing a face embedding against known reference embeddings.

    Note: `score` is a raw cosine similarity in [-1.0, 1.0]. It is NOT a
    probability, confidence percentage, or accuracy metric.
    """

    status: MatchStatus
    label: str
    score: float
    second_best_label: str | None = None
    second_best_score: float | None = None
    reason: str = ""

    @property
    def is_authorized(self) -> bool:
        return self.status == MatchStatus.AUTHORIZED_SIMULATED


def load_vgg19_feature_extractor() -> Any:
    """Load pre-trained ImageNet VGG19 convolutional base + GlobalAveragePooling2D.

    Produces a 512-dimensional feature vector per 224x224 RGB image without
    retraining. Imports TensorFlow lazily so non-ML tests and tooling stay fast.
    """
    import os

    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    try:
        import tensorflow as tf
        from tensorflow.keras.applications import VGG19
        from tensorflow.keras.models import Model
    except ImportError as exc:
        raise ImportError(
            "TensorFlow/Keras n'est pas installé. Exécutez `pip install -r requirements.txt`."
        ) from exc

    base_model = VGG19(weights="imagenet", include_top=False, input_shape=(224, 224, 3))
    pooled = tf.keras.layers.GlobalAveragePooling2D()(base_model.output)
    return Model(inputs=base_model.input, outputs=pooled)


def is_valid_embedding(vector: np.ndarray | None) -> bool:
    """Return True if a feature vector is 1D/flattenable, finite, non-empty, and non-zero."""
    if vector is None:
        return False
    arr = np.asarray(vector, dtype=np.float64).ravel()
    if arr.size == 0:
        return False
    if not np.all(np.isfinite(arr)):
        return False
    return float(np.linalg.norm(arr)) > 0.0


def cosine_similarity_score(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """Compute raw cosine similarity in [-1.0, 1.0] between two vectors."""
    a = np.asarray(vec_a, dtype=np.float64).ravel()
    b = np.asarray(vec_b, dtype=np.float64).ravel()
    if a.size == 0 or b.size == 0 or a.shape != b.shape:
        raise ValueError(f"Vecteurs incompatibles pour la similarité cosinus : {a.shape} vs {b.shape}.")
    if not np.all(np.isfinite(a)) or not np.all(np.isfinite(b)):
        raise ValueError("Les vecteurs contiennent des valeurs non finies (NaN/inf).")
    norm_a = float(np.linalg.norm(a))
    norm_b = float(np.linalg.norm(b))
    if norm_a == 0.0 or norm_b == 0.0:
        raise ValueError("Impossible de calculer la similarité cosinus d'un vecteur nul.")
    score = float(np.dot(a, b) / (norm_a * norm_b))
    return float(np.clip(score, -1.0, 1.0))


def extract_face_features(
    image_rgb: np.ndarray,
    face_detector: Any,
    vgg_model: Any,
    *,
    config: AppConfig = DEFAULT_CONFIG,
    preprocess_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    cv2_module: Any = None,
) -> list[FaceEmbedding]:
    """Detect faces, crop with margin, preprocess for VGG19, and extract embeddings."""
    if vgg_model is None:
        raise ValueError("Le modèle d'extraction VGG19 n'est pas initialisé.")

    bboxes = detect_faces(
        image_rgb,
        face_detector,
        scale_factor=config.haar_scale_factor,
        min_neighbors=config.haar_min_neighbors,
        min_size=config.haar_min_size,
        cv2_module=cv2_module,
    )

    embeddings: list[FaceEmbedding] = []
    for bbox in bboxes:
        face_crop = crop_face(image_rgb, bbox, margin_ratio=config.face_margin_ratio)
        model_input = prepare_vgg19_input(
            face_crop,
            target_size=config.img_size,
            preprocess_fn=preprocess_fn,
            cv2_module=cv2_module,
        )
        raw_features = vgg_model.predict(model_input, verbose=0)
        flat = np.asarray(raw_features, dtype=np.float32).flatten()
        if not is_valid_embedding(flat):
            continue
        embeddings.append(FaceEmbedding(bbox=bbox, features=flat))
    return embeddings


def match_embedding(
    query_features: np.ndarray,
    known_encodings: Sequence[np.ndarray],
    known_names: Sequence[str],
    *,
    threshold: float = DEFAULT_CONFIG.default_similarity_threshold,
    ambiguity_margin: float = DEFAULT_CONFIG.ambiguity_margin,
) -> MatchResult:
    """Compare a query embedding against reference embeddings with ambiguity guard.

    Groups scores by person label (taking the maximum score per identity) so that
    multiple photos of the same person do not trigger false ambiguity warnings.
    """
    if not is_valid_embedding(query_features):
        return MatchResult(
            status=MatchStatus.DENIED_INVALID,
            label="Invalide",
            score=0.0,
            reason="Vecteur de caractéristiques vide, nul ou non fini.",
        )

    if len(known_encodings) != len(known_names):
        raise ValueError("known_encodings et known_names doivent avoir la même longueur.")

    if len(known_encodings) == 0:
        return MatchResult(
            status=MatchStatus.DENIED_UNKNOWN,
            label="Inconnu",
            score=0.0,
            reason="Aucun profil de référence enregistré.",
        )

    query_vec = np.asarray(query_features, dtype=np.float64).ravel()
    best_per_person: dict[str, float] = {}

    for encoding, name in zip(known_encodings, known_names):
        if not is_valid_embedding(encoding):
            continue
        enc_vec = np.asarray(encoding, dtype=np.float64).ravel()
        if enc_vec.shape != query_vec.shape:
            return MatchResult(
                status=MatchStatus.DENIED_INVALID,
                label="Invalide",
                score=0.0,
                reason=f"Dimension d'embedding incompatible ({query_vec.shape} vs {enc_vec.shape}).",
            )
        score = cosine_similarity_score(query_vec, enc_vec)
        if name not in best_per_person or score > best_per_person[name]:
            best_per_person[name] = score

    if not best_per_person:
        return MatchResult(
            status=MatchStatus.DENIED_INVALID,
            label="Invalide",
            score=0.0,
            reason="Aucun embedding de référence valide.",
        )

    ranked = sorted(best_per_person.items(), key=lambda item: item[1], reverse=True)
    best_name, best_score = ranked[0]
    second_name, second_score = ranked[1] if len(ranked) > 1 else (None, None)

    if best_score < threshold:
        return MatchResult(
            status=MatchStatus.DENIED_UNKNOWN,
            label="Inconnu",
            score=best_score,
            second_best_label=second_name,
            second_best_score=second_score,
            reason=f"Meilleur score cosinus ({best_score:.3f}) inférieur au seuil ({threshold:.2f}).",
        )

    if (
        second_score is not None
        and ambiguity_margin > 0.0
        and (best_score - second_score) < ambiguity_margin
    ):
        return MatchResult(
            status=MatchStatus.DENIED_AMBIGUOUS,
            label="Ambigu",
            score=best_score,
            second_best_label=second_name,
            second_best_score=second_score,
            reason=(
                f"Écart insuffisant entre {best_name} ({best_score:.3f}) "
                f"et {second_name} ({second_score:.3f}) < marge ({ambiguity_margin:.2f})."
            ),
        )

    return MatchResult(
        status=MatchStatus.AUTHORIZED_SIMULATED,
        label=best_name,
        score=best_score,
        second_best_label=second_name,
        second_best_score=second_score,
        reason=f"Score cosinus ({best_score:.3f}) >= seuil ({threshold:.2f}).",
    )
