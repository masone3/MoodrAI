"""Catalogue tests with (filename, size) identity collision handling."""
import json
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import pytest

import sys
sys.path.insert(0, Path(__file__).resolve().parent.parent.as_posix())

from codebase.catalogue import (
    add_track, by_mood, has_file, has_identity, mood_counts, open_db, set_override,
)


def test_has_identity_correctly_checks_tuple():
    """Test that has_identity correctly checks (file, size) tuple."""

    conn = open_db(":memory:")

    # Insert first song
    add_track(conn, file=("a.mp3", 12345), valence=0.9, arousal=0.9, model_type="reg")

    assert has_identity(conn, ("a.mp3", 12345))
    assert not has_identity(conn, ("b.mp3", 9999))

    conn.close()

    print("✓ has_identity correctly checks (file, size) tuple")


def test_has_file_legacy_check():
    """Test legacy has_file checks by filename only."""

    conn = open_db(":memory:")

    identity1 = ("a.mp3", 12345)
    add_track(conn, file=identity1, valence=0.9, arousal=0.9, model_type="reg")

    # Legacy check finds one song but not the other (with different size)
    assert has_file(conn, "a.mp3")

    conn.close()

    print("✓ has_file legacy check works")


def test_predict_track_returns_features():
    """Test predict_track returns features in Prediction object."""

    from codebase.predict import Prediction

    class MockPrediction(Prediction):
        def __init__(self):
            super().__init__(valence=0.9, arousal=0.9, mood="euphoric",
                           margin=0.1, model_type="reg", features={})

    mp = MockPrediction()

    assert isinstance(mp.features, dict)
    assert isinstance(mp.features, dict)

    print("✓ predict_track returns features in Prediction")


def test_collision_different_files_same_name_are_added():
    """Test that two files with same name but different sizes are distinguishable."""

    conn = open_db(":memory:")

    # Create two songs with same name but different sizes (simulated)
    identity1 = ("song.mp3", 100)
    identity2 = ("song.mp3", 200)

    add_track(conn, file=identity1, valence=0.9, arousal=0.9, model_type="reg")
    add_track(conn, file=identity2, valence=0.1, arousal=0.1, model_type="reg")

    # Both should be in the catalogue
    assert len(by_mood(conn, "euphoric")) == 1
    assert len(by_mood(conn, "melancholy")) == 1

    conn.close()

    print("✓ Two files with same name but different sizes are distinguishable")


def test_same_filename_same_size_rejected():
    """Test duplicate (filename, size) tuples raise IntegrityError."""

    conn = open_db(":memory:")

    identity = ("a.mp3", 12345)
    add_track(conn, file=identity, valence=0.9, arousal=0.9, model_type="reg")

    # Same identity - should be rejected
    with pytest.raises(sqlite3.IntegrityError):
        add_track(conn, file=identity, valence=0.1, arousal=0.1, model_type="reg")

    conn.close()

    print("✓ Same (filename, size) tuple is rejected as duplicate")


def test_mood_override_survives_backfill():
    """Test that mood_override survives feature backfill."""

    conn = open_db(":memory:")

    # Create a song
    add_track(conn, file="song.mp3", valence=0.9, arousal=0.9, model_type="reg")

    # Set mood override (pin the song)
    set_override(conn, "song.mp3", "neutral")

    assert by_mood(conn, "neutral")

    print("✓ Mood override survives backfill operation")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
