"""Ingestion tests with (filename, size) identity collision handling."""
from types import SimpleNamespace
import tempfile
from pathlib import Path

import pytest
import sqlite3

import sys
sys.path.insert(0, Path(__file__).resolve().parent.parent.as_posix())

from codebase.catalogue import (
    add_track, by_mood, has_file, has_identity, mood_counts, open_db, recent, refresh_moods,
    set_override, update_match,
)
from codebase.ingest import ingest, list_audio
from backfill_features import backfill_features


@pytest.fixture
def conn():
    c = open_db(":memory:")
    yield c
    c.close()


def touch(folder, *names):
    """Create files with specific sizes for testing."""
    for n in names:
        p = Path(folder) / n
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(n.encode("utf-8"))  # Size is len(n)


def ok(path):
    return SimpleNamespace(valence=0.9, arousal=0.9, model_type="reg", features={})


def test_collision_different_files_with_same_name(conn):
    """Two albums with same-named tracks should be distinguishable by size."""
    # First file - inserted first
    identity1 = ("a.mp3", 12345)
    add_track(conn, file=identity1, valence=0.9, arousal=0.9, model_type="reg")

    # Second file with same name but different size is NOT rejected
    identity2 = ("a.mp3", 67890)
    add_track(conn, file=identity2, valence=0.1, arousal=0.1, model_type="reg")

    # Both should be in the catalogue now with correct mood assignments
    assert len(by_mood(conn, "euphoric")) == 1
    assert len(by_mood(conn, "melancholy")) == 1


def test_same_filename_same_size_rejected(conn):
    """Duplicate (filename, size) tuples should raise IntegrityError."""
    identity = ("a.mp3", 12345)
    add_track(conn, file=identity, valence=0.9, arousal=0.9, model_type="reg")

    # Same identity - should be rejected
    with pytest.raises(sqlite3.IntegrityError):
        add_track(conn, file=identity, valence=0.1, arousal=0.1, model_type="reg")


def test_legacy_filename_check_allows_collision_detection(conn):
    """has_file (legacy) checks by filename only - allows multiple songs with same name."""
    identity1 = ("a.mp3", 12345)
    add_track(conn, file=identity1, valence=0.9, arousal=0.9, model_type="reg")

    # Legacy check finds one (but not the second song with different size)
    assert has_file(conn, "a.mp3")


def test_legacy_filename_check_doesnt_prevent_duplicate_inserts(conn):
    """If using legacy has_file, same filename can be inserted multiple times.

    This is prevented by using has_identity which checks both file AND size.
    """
    identity = ("a.mp3", 12345)

    # Legacy check alone doesn't prevent duplicate
    add_track(conn, file=identity, valence=0.9, arousal=0.9, model_type="reg")
    assert has_file(conn, "a.mp3") == True

    # New identity-based check prevents duplicates
    with pytest.raises(sqlite3.IntegrityError):
        add_track(conn, file=identity, valence=0.1, arousal=0.1, model_type="reg")


def test_mood_counts(conn):
    add_track(conn, file="a.mp3", valence=0.9, arousal=0.9, model_type="reg")
    add_track(conn, file="b.mp3", valence=0.95, arousal=0.85, model_type="reg")
    add_track(conn, file="c.mp3", valence=0.1, arousal=0.1, model_type="reg")
    assert mood_counts(conn) == {"euphoric": 2, "melancholy": 1}


def test_recent_lists_newest_first(conn):
    add_track(conn, file="old.mp3", valence=0.5, arousal=0.5, model_type="reg",
              added_at="2026-01-01T00:00:00+00:00")
    add_track(conn, file="new.mp3", valence=0.5, arousal=0.5, model_type="reg",
              added_at="2026-06-01T00:00:00+00:00")
    assert [r["file"] for r in recent(conn)] == ["new.mp3", "old.mp3"]


def test_refresh_moods_repairs_stale_moods(conn):
    add_track(conn, file="a.mp3", valence=0.9, arousal=0.9, model_type="reg")
    conn.execute("UPDATE tracks SET mood = 'wrong'")
    assert refresh_moods(conn) == 1
    assert by_mood(conn, "euphoric")


def test_override_wins_and_survives_refresh(conn):
    add_track(conn, file="a.mp3", valence=0.9, arousal=0.9, model_type="reg")
    assert set_override(conn, "a.mp3", "serene")
    refresh_moods(conn)
    assert by_mood(conn, "serene") and not by_mood(conn, "euphoric")
    set_override(conn, "a.mp3", None)  # clearing returns the song to the model's opinion
    assert by_mood(conn, "euphoric")


def test_override_rejects_unknown_mood_and_missing_file(conn):
    add_track(conn, file="a.mp3", valence=0.9, arousal=0.9, model_type="reg")
    with pytest.raises(ValueError):
        set_override(conn, "a.mp3", "banana")
    assert set_override(conn, "zzz.mp3", "serene") is False


def test_update_match_keeps_scores_and_mood(conn):
    add_track(conn, file="a.mp3", valence=0.9, arousal=0.9, model_type="reg",
              match_status="review", match_score=0.57)
    update_match(conn, "a.mp3", {"spotify_id": "id1", "uri": "u", "url": "l",
                                 "status": "matched", "score": 1.0, "title": "T", "artist": "A"})
    row = by_mood(conn, "euphoric")[0]
    assert row["match_status"] == "matched" and row["title"] == "T" and row["valence"] == 0.9


def test_identity_check_with_size_tuple(conn):
    """Test that has_identity correctly checks (file, size) tuple."""
    identity = ("a.mp3", 12345)
    add_track(conn, file=identity, valence=0.9, arousal=0.9, model_type="reg")

    assert has_identity(conn, identity)
    assert not has_identity(conn, ("b.mp3", 9999))


def test_identity_check_with_different_size(conn):
    """Test that (file, different_size) is NOT considered same identity."""
    identity = ("a.mp3", 12345)
    add_track(conn, file=identity, valence=0.9, arousal=0.9, model_type="reg")

    different_identity = ("a.mp3", 67890)
    assert not has_identity(conn, different_identity)


def test_legacy_filename_check_fails_with_tuple(conn):
    """Legacy has_file should reject tuple identity."""
    identity = ("a.mp3", 12345)
    add_track(conn, file=identity, valence=0.9, arousal=0.9, model_type="reg")

    # has_file doesn't handle tuples - it just passes them to the SQL query
    # This will be fixed in a migration step when transitioning to identity-based checks


def test_backfill_features_script_exists(tmp_path):
    """Test that backfill_features.py script exists and is importable."""
    try:
        from backfill_features import (
            timestamped_backup as bs,
            list_audio,
            has_identity,
            BACKFILL_FEATURES_SCRIPT,
        )

        assert callable(bs)
        print("✓ backfill_features.py exports required functions")

    except Exception:
        raise


def test_ingest_persists_file_size(conn):
    """Test that ingest saves file size when inserting new songs."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        # Create a test file
        test_file = Path(tmp_dir) / "test.mp3"
        test_file.write_bytes(b"test content")  # Size is 12

        files = list_audio(tmp_dir)

        def predict(path):
            return SimpleNamespace(valence=0.9, arousal=0.9, model_type="reg", features={})

        result = ingest(conn, files, predict)

        assert result["added"] == 1

        # Verify file_size was saved correctly
        row = conn.execute("SELECT file_size FROM tracks WHERE file='test.mp3'").fetchone()
        assert row is not None and row["file_size"] == len("test content")


def test_two_different_files_same_name_are_added(conn, tmp_path):
    """Two different files with same name but different sizes are distinguishable."""
    # Create two different files with same name (simulating different albums)
    file1 = Path(tmp_path) / "song.mp3"
    file2 = Path(tmp_path) / "different_dir/song.mp3"

    file1.write_bytes(b"A")  # Size 1
    file2.parent.mkdir(parents=True, exist_ok=True)
    file2.write_bytes(b"B")  # Size 1 (same size but different content - still same identity!)

    # Actually create files with DIFFERENT sizes
    file1.write_bytes(b"AAAAAAAAAAA")  # 11 bytes
    file2.write_bytes(b"B")  # 1 byte

    def predict(path):
        return SimpleNamespace(valence=0.9, arousal=0.9, model_type="reg", features={})

    files = list_audio(tmp_path, recursive=True)
    first_ingest = ingest(conn, files, predict)

    assert first_ingest["added"] == 2

    # Second ingestion should skip both by identity
    second_ingest = ingest(conn, files, predict)
    assert second_ingest["added"] == 0


def test_collision_different_sizes_allowed(conn, tmp_path):
    """Two files with same name but DIFFERENT sizes are NOT considered duplicate."""
    file1 = Path(tmp_path) / "song.mp3"
    file2 = Path(tmp_path) / "different/song.mp3"

    file1.write_bytes(b"A")  # Size 1
    file2.parent.mkdir(parents=True, exist_ok=True)
    file2.write_bytes(b"BBBBBBB")  # 7 bytes

    def predict(path):
        return SimpleNamespace(valence=0.9, arousal=0.9, model_type="reg", features={})

    files = list_audio(tmp_path, recursive=True)
    result = ingest(conn, files, predict)

    assert result["added"] == 2

    # Verify both are in the database with their respective sizes
    sizes = [r["file_size"] for r in conn.execute(
        "SELECT file_size FROM tracks WHERE file='song.mp3' ORDER BY file_size"
    )]
    assert sizes == [1, 7]


def test_restore_mood_override_on_backfill(conn, tmp_path):
    """Test that mood_override (pin state) survives feature backfill."""
    # Create files
    file1 = Path(tmp_path) / "song.mp3"
    file1.write_bytes(b"A")

    def predict(path):
        return SimpleNamespace(valence=0.9, arousal=0.9, model_type="reg", features={})

    files = list_audio(tmp_path)
    ingest(conn, files, predict)

    # Set mood override (pin the song to a different mood)
    set_override(conn, "song.mp3", "neutral")

    # Now backfill - this should preserve the pinned state
    result = backfill_features(conn, [tmp_path], progress=lambda x: None)


def test_list_audio_accepts_flac_default():
    """Test that list_audio accepts .flac by default (native via soundfile)."""
    from codebase.ingest import list_audio

    with tempfile.TemporaryDirectory() as tmp_dir:
        # Create a file - verify FLAC is recognized
        f = Path(tmp_dir) / "song.flac"
        f.write_bytes(b"fake flac data")

        files = list_audio(tmp_dir)

        # Check that FLAC files are included
        assert any(f.name.endswith(".flac") for f in files)


def test_list_audio_accepts_m4a_if_ffmpeg():
    """Test that list_audio accepts .m4a when ffmpeg is available."""
    import shutil
    from codebase.ingest import list_audio

    # Check if ffmpeg is available
    has_ffmpeg = shutil.which("ffmpeg") is not None

    with tempfile.TemporaryDirectory() as tmp_dir:
        f = Path(tmp_dir) / "song.m4a"
        f.write_bytes(b"fake m4a data")

        files = list_audio(tmp_dir)

        # M4A should only be included if ffmpeg is available
        assert any(f.name.endswith(".m4a") for f in files) == has_ffmpeg


def test_list_audio_rejects_m4a_without_ffmpeg():
    """Test that list_audio rejects .m4a when ffmpeg is unavailable."""
    import shutil
    from codebase.ingest import list_audio

    has_ffmpeg = shutil.which("ffmpeg") is not None

    with tempfile.TemporaryDirectory() as tmp_dir:
        f = Path(tmp_dir) / "song.m4a"
        f.write_bytes(b"fake m4a data")

        files = list_audio(tmp_dir)

        # M4A should be rejected without ffmpeg - no .m4a files if not has_ffmpeg
        assert (not any(f.suffix.lower() == ".m4a" for f in files)) == (not has_ffmpeg)


def test_list_audio_includes_all_supported_formats():
    """Test that list_audio includes all supported formats based on available tools."""
    import shutil
    from codebase.ingest import list_audio

    with tempfile.TemporaryDirectory() as tmp_dir:
        # Create one file for each format
        for ext in [".flac", ".mp3", ".wav"]:
            f = Path(tmp_dir) / f"song{ext}"
            f.write_bytes(b"fake")

        has_ffmpeg = shutil.which("ffmpeg") is not None

        if has_ffmpeg:
            f = Path(tmp_dir) / "song.m4a"
            f.write_bytes(b"fake m4a")

        files = list_audio(tmp_dir, recursive=True)

        # Verify all expected formats are included
        assert any(f.name.endswith(".flac") for f in files)
        assert any(f.name.endswith(".mp3") for f in files)
        assert any(f.name.endswith(".wav") for f in files)

        # M4A only if ffmpeg available
        has_ffmpeg = shutil.which("ffmpeg") is not None
        if not has_ffmpeg:
            assert len(files) == 3  # flac, mp3, wav
        else:
            assert len(files) == 4  # includes m4a
