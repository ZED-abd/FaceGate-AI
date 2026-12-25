"""FaceGate AI — Educational local face-recognition simulation package.

Separates image processing, VGG19 feature extraction, cosine-similarity matching,
local storage/logging, input validation, and safe webcam lifecycle management.
"""

from facegate.config import AppConfig
from facegate.features import (
    FaceEmbedding,
    MatchResult,
    MatchStatus,
    cosine_similarity_score,
    extract_face_features,
    load_vgg19_feature_extractor,
    match_embedding,
)
from facegate.image_processing import (
    crop_face,
    detect_faces,
    load_haar_detector,
    prepare_vgg19_input,
    validate_rgb_image,
)
from facegate.validation import (
    ValidationError,
    load_and_validate_image,
    sanitize_csv_cell,
    sanitize_person_name,
)

__all__ = [
    "AppConfig",
    "FaceEmbedding",
    "MatchResult",
    "MatchStatus",
    "ValidationError",
    "cosine_similarity_score",
    "crop_face",
    "detect_faces",
    "extract_face_features",
    "load_and_validate_image",
    "load_haar_detector",
    "load_vgg19_feature_extractor",
    "match_embedding",
    "prepare_vgg19_input",
    "sanitize_csv_cell",
    "sanitize_person_name",
    "validate_rgb_image",
]
