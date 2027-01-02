"""
codebase package - MoodrAI core functionality.
"""

from .moods import (
    band,
    classify_mood,
    mood_margin,
    GRID,
    MOODS,
    CUTS,
    BORDERLINE_MARGIN,
)

from .features import (
    extract_features,
    extract_mel_spectrogram,
    extract_audio_stats,
)

from .predict import (
    predict_track,
    ALL_TYPES,
    SKLEARN_MODELS,
    REG,
    ENSEMBLE,
    REG_WITH_USER,
    USER_CORRECTION,
)

from . import catalogue_page
from .catalogue_page import render_page
from .gui import MusicMoodGUI
from .songkey import title_key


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
    "extract_audio_stats",
    "predict_track",
    "ALL_TYPES",
    "SKLEARN_MODELS",
    "REG",
    "ENSEMBLE",
    "REG_WITH_USER",
    "USER_CORRECTION",
    "catalogue_page",
    "MusicMoodGUI",
    "title_key",
]