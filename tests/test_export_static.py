"""Tests for export_static.py"""

import subprocess
import sys
from pathlib import Path

from codebase.catalogue import open_db

REPO_ROOT = Path(__file__).resolve().parent.parent


def make_db(path, tracks):
    """Build a catalogue with the real schema and insert the given tracks."""
    conn = open_db(path)
    for t in tracks:
        row = {
            "title": None, "artist": None, "spotify_url": None,
            "match_status": None, "mood_override": None,
            "valence": 0.5, "arousal": 0.5, "mood": "mellow",
            "margin": 0.5, "model_type": "reg",
            "added_at": "2026-01-01T00:00:00", "file_size": 1000,
        }
        row.update(t)
        cols = ", ".join(row)
        marks = ", ".join("?" * len(row))
        conn.execute(f"INSERT INTO tracks ({cols}) VALUES ({marks})",
                     list(row.values()))
    conn.commit()
    conn.close()


def run_export(*args):
    result = subprocess.run(
        [sys.executable, str(REPO_ROOT / "export_static.py"), *args],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, (
        f"export_static.py failed (exit {result.returncode})\n"
        f"--- stdout ---\n{result.stdout}\n"
        f"--- stderr ---\n{result.stderr}"
    )
    return result


def read_html(output_dir):
    return (Path(output_dir) / "index.html").read_text(encoding="utf-8")


def test_export_static(tmp_path):
    """Basic export works and does not leak local file paths."""
    out, db = tmp_path / "docs", tmp_path / "test.db"
    make_db(db, [
        {"file": "/path/to/file1.mp3", "title": "Test Song 1", "artist": "A"},
        {"file": "/path/to/file2.mp3", "title": "Test Song 2", "artist": "B"},
        {"file": "/private/path.mp3", "title": "Private Song", "artist": "C"},
    ])

    run_export("--out", str(out), "--db", str(db))

    html = read_html(out)
    assert "Test Song 1" in html
    assert "Test Song 2" in html
    assert "/path/to/" not in html
    assert "/private/path.mp3" not in html


def test_allowlist_behavior(tmp_path):
    """Only allowlisted ids appear in the export."""
    out, db = tmp_path / "docs", tmp_path / "test.db"
    make_db(db, [
        {"file": "/path/to/file1.mp3", "title": "Allowlisted Song"},
        {"file": "/path/to/file2.mp3", "title": "Blocked Song"},
    ])

    run_export("--out", str(out), "--db", str(db), "--allowlist", "1")

    html = read_html(out)
    assert "Allowlisted Song" in html
    assert "Blocked Song" not in html


def test_export_handles_missing_optional_fields(tmp_path):
    """Songs with no title, artist, or Spotify data must not crash."""
    out, db = tmp_path / "docs", tmp_path / "test.db"
    make_db(db, [{"file": "/path/to/untitled.mp3"}])

    run_export("--out", str(out), "--db", str(db))

    assert "untitled" in read_html(out)   # falls back to the file stem


def test_pinned_mood_is_exported(tmp_path):
    """A pinned mood overrides the model's and is flagged as corrected."""
    out, db = tmp_path / "docs", tmp_path / "test.db"
    make_db(db, [{
        "file": "/path/to/pinned.mp3", "title": "Pinned Song",
        "mood": "mellow", "mood_override": "euphoric",
    }])

    run_export("--out", str(out), "--db", str(db))

    html = read_html(out)
    assert '"mood": "euphoric"' in html
    assert '"pinned": true' in html
