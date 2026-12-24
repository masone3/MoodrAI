"""Additional audio feature functions - harmony, chord detection, and extended stats."""
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


# DEAM model correlation profiles for key detection
_MAJOR_PROFILE = [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88]
_MINOR_PROFILE = [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17]


def _correlation(a, b):
    """Compute Pearson correlation coefficient between two arrays."""
    import numpy as np

    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)

    if np.std(a) == 0 or np.std(b) == 0:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def extract_harmony_features(audio_or_path, sr=None):
    """Extract the six harmony features used by the DEAM model.

    Args:
        audio_or_path: Audio array or file path
        sr: Sample rate (default 22050)

    Returns:
        Dictionary with harmony-related features
    """
    import librosa
    import numpy as np

    if isinstance(audio_or_path, (str, bytes)):
        y, sr = librosa.load(audio_or_path, sr=sr, duration=30)
    else:
        y = np.asarray(audio_or_path, dtype=float)
        sr = sr or 22050

    chroma = librosa.feature.chroma_stft(y=y, sr=sr, n_chroma=12)
    chroma_mean = np.mean(chroma, axis=1)
    major_scores = [_correlation(chroma_mean, np.roll(_MAJOR_PROFILE, i)) for i in range(12)]
    minor_scores = [_correlation(chroma_mean, np.roll(_MINOR_PROFILE, i)) for i in range(12)]
    major = max(major_scores)
    minor = max(minor_scores)
    rms = librosa.feature.rms(y=y)[0]
    onset = librosa.onset.onset_strength(y=y, sr=sr)
    return {
        "key_major_corr": float(major),
        "key_minor_corr": float(minor),
        "mode_diff": float(major - minor),
        "rms_mean": float(np.mean(rms)),
        "rms_std": float(np.std(rms)),
        "onset_mean": float(np.mean(onset)),
    }
