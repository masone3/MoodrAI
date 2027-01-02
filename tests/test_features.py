import shutil

import numpy as np
import pytest

from codebase.features import extract_features, extract_audio_stats


def test_extract_features_valid_file(sample_audio):
    """Feature extraction returns named features for valid audio."""
    features = extract_features(sample_audio)

    assert isinstance(features, dict)
    assert "centroid" in features
    assert "bandwidth" in features
    assert any(key.startswith("mfcc_") for key in features)

    assert all(np.isfinite(value) for value in features.values())


def test_extract_audio_stats_returns_four_values(sample_audio):
    """Global audio statistics return four finite values."""
    stats = extract_audio_stats(sample_audio)

    assert isinstance(stats, np.ndarray)
    assert stats.shape == (4,)
    assert np.isfinite(stats).all()


def test_extract_features_handles_missing_file():
    with pytest.raises(FileNotFoundError):
        extract_features("fake/path.mp3")


def test_extract_features_short_clip(short_sine_wave_file):
    features = extract_features(short_sine_wave_file)

    assert isinstance(features, dict)
    assert len(features) > 0
    assert all(np.isfinite(value) for value in features.values())


def test_extract_features_empty_audio(empty_audio_file):
    """Silent audio should produce finite feature values."""
    features = extract_features(empty_audio_file)

    assert isinstance(features, dict)
    assert features
    assert all(np.isfinite(value) for value in features.values())


def test_extract_features_non_silent_audio(tmp_path):
    """A sine wave should produce valid, non-empty features."""
    import soundfile as sf

    sr = 22050
    t = np.linspace(0, 3, 3 * sr, endpoint=False)
    audio = 0.5 * np.sin(2 * np.pi * 440 * t).astype(np.float32)

    path = tmp_path / "sine.wav"
    sf.write(path, audio, sr)

    features = extract_features(str(path))

    assert isinstance(features, dict)
    assert any(abs(value) > 0 for value in features.values())


def test_list_formats_accepts_flac_soundfile(tmp_path):
    """The ingest scanner should recognize FLAC files."""
    from codebase.ingest import list_audio

    path = tmp_path / "song.flac"
    path.write_bytes(b"placeholder")

    files = list_audio(str(tmp_path))

    assert any(str(file).endswith(".flac") for file in files)


def test_list_formats_requires_ffmpeg_for_m4a(tmp_path):
    """M4A support should follow the project's ffmpeg policy."""
    from codebase.ingest import list_audio

    has_ffmpeg = shutil.which("ffmpeg") is not None

    path = tmp_path / "song.m4a"
    path.write_bytes(b"placeholder")

    files = list_audio(str(tmp_path))

    assert any(str(file).endswith(".m4a") for file in files) == has_ffmpeg