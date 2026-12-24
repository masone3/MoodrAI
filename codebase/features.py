"""Audio feature extraction for MoodrAI - central location for all audio feature functions.

This module consolidates feature extraction from:
- features.py (core: MFCC, chroma, spectral features)
- features_extra.py (harmony, correlation profiles)
- features_harmony.py (redundant code - merged)
"""
import os
import json
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


# ============ HARmony FEATURE CORRELATION PROFILES ============

# DEAM model correlation profiles for key detection
_MAJOR_PROFILE = [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88]
_MINOR_PROFILE = [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17]


def _correlation(a, b):
    """Compute Pearson correlation coefficient between two arrays.
    
    This helper function is used by harmony feature extraction for key detection.
    
    Args:
        a: First array of feature values
        b: Second array (correlation profile)
        
    Returns:
        Correlation coefficient as float
    """
    import numpy as np

    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)

    if np.std(a) == 0 or np.std(b) == 0:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


# ================== CORE FEATURE EXTRACTION ==================


def extract_features(audio_path, n_mfcc=20) -> dict:
    """Extract MFCC and chroma features from audio file.

    Args:
        audio_path: Path to audio file
        n_mfcc: Number of MFCCs to extract (default 20)

    Returns:
        Dictionary with feature values keyed by name
    """
    if not os.path.isfile(audio_path):
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    import librosa
    import numpy as np

    y, sr = librosa.load(audio_path, duration=30)

    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
    mfcc_mean = np.mean(mfcc, axis=1)

    chroma = librosa.feature.chroma_stft(y=y, sr=sr, n_chroma=12)
    chroma_mean = np.mean(chroma, axis=1)

    centroid = librosa.feature.spectral_centroid(y=y, sr=sr, n_fft=2048)
    centroid_mean = np.mean(centroid)

    bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr, n_fft=2048)
    bandwidth_mean = np.mean(bandwidth)

    contrast = librosa.feature.spectral_contrast(y=y, sr=sr, n_fft=2048)
    contrast_mean = np.mean(contrast, axis=1)

    rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr, n_fft=2048)
    rolloff_mean = np.mean(rolloff)

    zcr = librosa.feature.zero_crossing_rate(y=y, frame_length=2048, hop_length=512)
    zcr_mean = np.mean(zcr)

    tempo, _ = librosa.beat.beat_track(y=y, sr=sr)

    features = {}
    for i, val in enumerate(mfcc_mean):
        features[f"mfcc_{i}"] = float(val)
    for i, val in enumerate(chroma_mean):
        features[f"chroma_{i}"] = float(val)
    for i, val in enumerate(contrast_mean):
        features[f"contrast_{i}"] = float(val)
    features["centroid"] = float(centroid_mean)
    features["bandwidth"] = float(bandwidth_mean)
    features["rolloff"] = float(rolloff_mean)
    features["zcr"] = float(zcr_mean)
    features["tempo"] = float(np.squeeze(tempo))

    return features


def extract_mel_spectrogram(path, sr=22050, n_mels=128, duration: float = 30.0):
    """Extract mel-spectrogram from audio file.

    Args:
        path: Path to audio file
        sr: Sample rate (default 22050)
        n_mels: Number of mel-bands (default 128)
        duration: Duration of audio in seconds (default 30)

    Returns:
        Mel-spectrogram array in dB scale
    """
    import librosa

    y, sr = librosa.load(path, sr=sr, duration=duration)
    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=n_mels)
    mel_db = librosa.power_to_db(mel, ref=np.max)
    return mel_db


def save_spectrogram_image(S_dB, output_path):
    """Save spectrogram as image file.

    Args:
        S_dB: Spectrogram array in dB
        output_path: Output path for saved image
    """
    import matplotlib.pyplot as plt

    plt.figure(figsize=(3, 3))
    librosa.display.specshow(S_dB, sr=22050, x_axis=None, y_axis=None)
    plt.axis('off')
    plt.tight_layout()
    plt.savefig(output_path, bbox_inches='tight', pad_inches=0)
    plt.close()


def load_features(features_file):
    """Load pre-computed features from JSON file.

    Args:
        features_file: Path to features.json file

    Returns:
        Dictionary of feature values
    """
    import json

    if not os.path.exists(features_file):
        return {}

    with open(features_file, 'r', encoding='utf-8') as f:
        return json.load(f)


# ================== HARMONY FEATURE EXTRACTION ==================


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


# ================== AUDIO STATS EXTRACTION ==================


def extract_audio_stats(y_or_path, sr=22050):
    """Extract audio dynamic stats from waveform data.

    Args:
        y_or_path: Audio array or file path
        sr: Sample rate (default 22050)

    Returns:
        numpy array of [rms, tempo, flux, dyn_range] as float32
    """
    try:
        import librosa
        import numpy as np

        if isinstance(y_or_path, str):
            y, sr = librosa.load(y_or_path, sr=sr)
        else:
            y = y_or_path

        if y.size == 0:
            raise ValueError("Empty audio input")

        rms_vals = librosa.feature.rms(y=y)
        rms = float(np.mean(rms_vals))
        dyn_range = float(np.std(rms_vals))

        tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
        onset_env = librosa.onset.onset_strength(y=y, sr=sr)
        flux = float(np.mean(np.diff(onset_env))) if onset_env.size > 1 else 0.0

        arr = np.array([rms, float(np.squeeze(tempo)), flux, dyn_range], dtype=np.float32)
        return np.nan_to_num(arr)
    except Exception as e:
        logger.warning(f"Error extracting audio stats: {e}")
        return np.zeros(4, dtype=np.float32)


# ================== EXPORTS ==================

__all__ = [
    "extract_features",
    "extract_mel_spectrogram", 
    "save_spectrogram_image",
    "load_features",
    "extract_harmony_features",
    "extract_audio_stats",
]
