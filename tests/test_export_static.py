"""Tests for export_static.py"""

import sqlite3
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

SCHEMA = """
    CREATE TABLE catalogue (
        id INTEGER PRIMARY KEY,
        title TEXT,
        artist TEXT,
        file TEXT,
        mood TEXT,
        margin REAL,
        match_status TEXT,
        spotify_url TEXT,
        added_at TEXT
    )
"""

# (title, artist, file, mood, margin, match_status, spotify_url, added_at)
ROW_COLUMNS = (
    "title, artist, file, mood, margin, match_status, spotify_url, added_at"
)


def make_db(path, rows):
    conn = sqlite3.connect(path)
    conn.execute(SCHEMA)
    conn.executemany(
        f"INSERT INTO catalogue ({ROW_COLUMNS}) VALUES (?,?,?,?,?,?,?,?)",
        rows,
    )
    conn.commit()
    conn.close()


def run_export(*args, check=True):
    return subprocess.run(
        [sys.executable, str(REPO_ROOT / "export_static.py"), *args],
        cwd=REPO_ROOT,
        check=check,
        capture_output=True,
        text=True,
    )


def read_html(output_dir):
    return (Path(output_dir) / "index.html").read_text(encoding="utf-8")


def test_export_static(tmp_path):
    """Basic export works and does not leak local file paths."""
    output_dir = tmp_path / "docs"
    db_path = tmp_path / "test.db"

    make_db(db_path, [
        ("Test Song 1", "A", "/path/to/file1.mp3", "happy", 0.5,
         "matched", "", "2026-01-01"),
        ("Test Song 2", "B", "/path/to/file2.mp3", "calm", 0.5,
         "matched", "", "2026-01-02"),
        ("Private Song", "C", "/private/path.mp3", "angry", 0.5,
         "matched", "", "2026-01-03"),
    ])

    run_export("--out", str(output_dir), "--db", str(db_path))

    html = read_html(output_dir)
    assert "Test Song 1" in html
    assert "Test Song 2" in html
    assert "/path/to/" not in html
    assert "/private/path.mp3" not in html


def test_allowlist_behavior(tmp_path):
    """Only allowlisted ids appear in the export."""
    output_dir = tmp_path / "docs"
    db_path = tmp_path / "test.db"

    make_db(db_path, [
        ("Allowlisted Song", "A", "/path/to/file1.mp3", "happy", 0.5,
         "matched", "", "2026-01-01"),
        ("Blocked Song", "B", "/path/to/file2.mp3", "calm", 0.5,
         "matched", "", "2026-01-02"),
    ])

    run_export(
        "--out", str(output_dir),
        "--db", str(db_path),
        "--allowlist", "1",
    )

    html = read_html(output_dir)
    assert "Allowlisted Song" in html
    assert "Blocked Song" not in html


def test_export_handles_null_fields(tmp_path):
    """Unpinned songs with missing margin/mood/added_at must not crash."""
    output_dir = tmp_path / "docs"
    db_path = tmp_path / "test.db"

    make_db(db_path, [
        ("No Margin", None, "/path/to/x.mp3", None, None,
         None, None, None),
    ])

    run_export("--out", str(output_dir), "--db", str(db_path))

    assert "No Margin" in read_html(output_dir)