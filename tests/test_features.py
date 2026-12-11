import sys
import os
import tempfile
import numpy as np
import pytest
from pathlib import Path

# Add project root to sys.path
current = os.path.dirname(os.path.realpath(__file__))
parent = os.path.dirname(current)
sys.path.append(parent)

from codebase.features import extract_features
from codebase.features_extra import extract_audio_stats


def test_extract_features_valid_file(sample_audio):
    """Test that features extraction works for valid audio files."""
    feats = extract_features(sample_audio)
    assert isinstance(feats, dict)
    assert "centroid" in feats


def test_list_formats_accepts_flac_soundfile():
    """Test that list_audio accepts .flac format using soundfile's native support."""
    from codebase.ingest import list_audio

    # Verify the file extension check works correctly (list_audio uses AUDIO_DEFAULT = {".flac", ".mp3", ".wav"})
    with tempfile.TemporaryDirectory() as tmp_dir:
        f = Path(tmp_dir) / "song.flac"
        f.write_bytes(b"fake flac data")

        files = list_audio(tmp_dir)

        # Check using path name, not suffix of string
        assert any(f.name.endswith(".flac") for f in files)


def test_list_formats_requires_ffmpeg_for_m4a():
    """Test that .m4a is only accepted when ffmpeg is available."""
    import shutil

    has_ffmpeg = shutil.which("ffmpeg") is not None

    with tempfile.TemporaryDirectory() as tmp_dir:
        f = Path(tmp_dir) / "song.m4a"
        f.write_bytes(b"fake m4a data")

        from codebase.ingest import list_audio

        files = list_audio(tmp_dir)

        # M4A should only be included if ffmpeg is available
        assert any(f.name.endswith(".m4a") for f in files) == has_ffmpeg


def test_extract_audio_stats_returns_array(sample_audio):
    arr = extract_audio_stats(sample_audio)
    assert isinstance(arr, np.ndarray)
    assert arr.shape == (4,)  # expected 4 stats


def test_extract_features_handles_missing_file():
    with pytest.raises(FileNotFoundError):
        extract_features("fake/path.mp3")


def test_extract_features_short_clip(short_sine_wave_file):
    feats = extract_features(short_sine_wave_file)
    assert isinstance(feats, dict)
    assert len(feats) > 0


def test_extract_audio_stats_empty_audio(empty_audio_file):
    arr = extract_audio_stats(empty_audio_file)
    assert isinstance(arr, np.ndarray)
    assert np.isfinite(arr).all()

def test_extract_audio_stats_not_all_zeros():
    sr = 22050
    t = np.linspace(0, 3, 3 * sr, endpoint=False)
    y = 0.5 * np.sin(2 * np.pi * 440 * t).astype(np.float32)  # 3 s of a 440 Hz tone
    stats = extract_audio_stats(y, sr=sr)
    assert stats.shape == (4,)
    assert np.any(stats != 0)