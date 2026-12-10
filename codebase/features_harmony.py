import librosa
import numpy as np


_MAJOR_PROFILE = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09,
                           2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
_MINOR_PROFILE = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53,
                           2.54, 4.75, 3.98, 2.69, 3.34, 3.17])


def _correlation(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if np.std(a) == 0 or np.std(b) == 0:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def extract_harmony_features(audio_or_path, sr=None):
    """Extract the six harmony features used by the DEAM model."""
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
