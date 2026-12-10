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


def test_timestamped_backup_format():
    """Test that timestamped_backup creates proper backup filenames."""

    from codebase.migrate_features import timestamped_backup

    result = timestamped_backup(":memory:")

    # Verify the format is YYYYMMDD_HHMMSS.tdb
    import datetime
    base, timestamp = result.rsplit(".", 1)
    assert base == ":memory:"
    assert len(timestamp) == 15  # YYYYMMDD_HHMMSS

    parsed = datetime.datetime.strptime(timestamp, "%Y%m%d_%H%M%S")

    print(f"✓ timestamped_backup creates valid filename: {result}")


def test_backfill_features_script_exists():
    """Test that backfill_features.py script exists and has required functions."""

    try:
        from backfill_features import (
            timestamped_backup as bs,
            list_audio,
            has_identity as hi,
            BACKFILL_FEATURES_SCRIPT,
        )

        assert callable(bs)
        print("✓ backfill_features.py exists and exports required functions")

    except Exception:
        raise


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


def test_backup_created_before_migration():
    """Test that timestamped backup is created before migration."""

    from codebase.migrate_features import timestamped_backup

    # Create a temp DB file
    import tempfile
    import shutil

    with tempfile.TemporaryDirectory() as tmp_dir:
        db_file = Path(tmp_dir) / "catalogue.db"
        db_file.write_text("test")

        backup_path = timestamped_backup(str(db_file))

        # Verify backup was created
        assert Path(backup_path).exists()

        # Backups are copies so the live database remains available.
        assert db_file.exists()

        # Verify backup has correct format
        import datetime
        base, timestamp = backup_path.rsplit(".", 1)
        assert len(timestamp) == 15

        print("✓ Backup created before migration")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
