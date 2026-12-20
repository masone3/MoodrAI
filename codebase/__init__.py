"""codebase package - MoodrAI core functionality."""

from .moods import band, classify_mood, mood_margin, GRID, MOODS, CUTS, BORDERLINE_MARGIN
from .features import extract_features, extract_mel_spectrogram
from .predict import predict_track, ALL_TYPES, SKLEARN_MODELS, REG, ENSEMBLE
from .load_deam_annotations import (
    DEAM_ANNOTATIONS,
    DEAM_FEATURES,
    DEAM_N_SAMPLES,
    DEAM_N_ARTISTS,
    N_MFCC_FEATURES,
    HAS_DEAM,
)

# User correction module added in T6
try:
    from .train_correction import train_correction_main as train_correction
except ImportError:
    pass

try:
    from .diagnose_valence_arousal import diagnose_valence_arousal_main as diagnose_valence_arousal
except ImportError:
    pass

USER_CORRECTION = "user_correction"

__all__ = [
    "band",
    "classify_mood",
    "mood_margin",
    "GRID",
    "MOODS",
    "CUTS",
    "BORDERLINE_MARGIN",
    "extract_features",
    "extract_mel_spectrogram",
    "predict_track",
    "ALL_TYPES",
    "SKLEARN_MODELS",
    "REG",
    "ENSEMBLE",
    "USER_CORRECTION",
    "train_correction",
    "diagnose_valence_arousal",
]
