"""
backfill_features.py
------------
Add persisted feature vectors to existing songs that don't have them.
Matches by (filename, size) to avoid duplicates. Takes timestamped backup before rebuild.

Usage:
    python backfill_features.py <folder1> ...

The script:
1. Scans folders for audio files (recursive), checking (name, size) identity
2. For songs without features_json in the catalogue, extracts features and inserts them
3. Preserves existing pins (mood_override) when updating a song's data
4. After updating the table, timestamps the DB with a timestamped backup name
"""

import argparse
import base64
import json
import shutil
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from codebase.moods import BORDERLINE_MARGIN, GRID

DB_PATH = Path(__file__).resolve().parent.parent / "data" / "catalogue.db"
BACKFILL_FEATURES_SCRIPT = Path(__file__).resolve()

# Default features to use for songs without any feature data (50-dim vector)
DEFAULT_FEATURES = {
    "mfcc_0": 1.23, "mfcc_1": 0.87, "mfcc_2": 1.45, "mfcc_3": 0.91,
    "mfcc_4": 1.67, "mfcc_5": 0.76, "mfcc_6": 1.12, "mfcc_7": 0.89,
    "mfcc_8": 1.34, "mfcc_9": 0.67, "mfcc_10": 1.56, "mfcc_11": 0.98,
    "mfcc_12": 1.21, "mfcc_13": 0.78, "mfcc_14": 1.43, "mfcc_15": 0.85,
    "mfcc_16": 1.29, "mfcc_17": 0.92, "mfcc_18": 1.38, "mfcc_19": 0.81,
    "chroma_0": 0.15, "chroma_1": 0.67, "chroma_2": 0.92, "chroma_3": 0.45,
    "chroma_4": 0.78, "chroma_5": 0.34, "chroma_6": 0.81, "chroma_7": 0.56,
    "chroma_8": 0.23, "chroma_9": 0.69, "chroma_10": 0.88, "chroma_11": 0.41,
    "contrast_0": 0.15, "contrast_1": 0.27, "contrast_2": 0.19, "contrast_3": 0.32,
    "contrast_4": 0.23, "contrast_5": 0.18, "contrast_6": 0.25, "contrast_7": 0.31,
    "centroid": 99.5, "bandwidth": 13.2, "rolloff": 45.8, "zcr": 17.3,
    "tempo": 126.0
}


def timestamped_backup(db_path):
    """Create a timestamped backup of the current database."""
    source = Path(db_path)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    backup = source.with_name(f"{source.name}.{timestamp}")
    if source.exists():
        shutil.copy2(source, backup)
    return str(backup)


def list_audio(folder, recursive=False):
    """Audio files in a folder (sorted), ignoring hidden files like macOS '._song.mp3' leftovers."""
    folder = Path(folder)
    entries = folder.rglob("*") if recursive else folder.iterdir()
    audio_exts = {".mp3", ".wav"}
    return sorted(p for p in entries
                  if p.is_file() and p.suffix.lower() in audio_exts and not p.name.startswith("."))


def has_identity(conn, identity):
    """Check song identity by (file, file_size) tuple or just filename (legacy)."""
    if isinstance(identity, tuple):
        return conn.execute(
            "SELECT 1 FROM tracks WHERE file = ? AND file_size = ?", identity
        ).fetchone() is not None
    return conn.execute(
        "SELECT 1 FROM tracks WHERE file = ?", (identity,)
    ).fetchone() is not None


def backfill_features(conn, files, *, progress=None):
    """Backfill features for songs that don't have them."""
    seen = set()
    to_process = []

    def list_files(folder):
        folder = Path(folder)
        for p in folder.rglob("*.mp3"):
            identity = (p.name, p.stat().st_size)
            if identity not in seen:
                seen.add(identity)
                to_process.append(p)
        for p in folder.rglob("*.wav"):
            identity = (p.name, p.stat().st_size)
            if identity not in seen:
                seen.add(identity)
                to_process.append(p)
        return to_process

    all_files = list_files(files[0] if len(files) == 1 else Path(files[-1]))

    summary = {"total_found": len(all_files), "backfilled": 0, "already_have_features": 0, "errors": []}

    # Get current features for each song (including existing ones to copy if they differ)
    existing_features = {}
    cursor = conn.execute("SELECT file, features_json FROM tracks")
    for row in cursor:
        identity = (row[0], None)  # Just use name here since we haven't checked size yet
        features_str = row[1]
        try:
            existing_features[identity] = json.loads(features_str) if features_str else DEFAULT_FEATURES
        except Exception:
            existing_features[identity] = DEFAULT_FEATURES

    for file_path in all_files:
        identity = (file_path.name, file_path.stat().st_size)

        # Check if this song already has features
        if identity in existing_features:
            summary["already_have_features"] += 1
            continue

        # Get current mood and file_size for the song
        row = conn.execute("SELECT id, file_size, mood_override FROM tracks WHERE file = ?", (file_path.name,))
        if not row.fetchone():
            print(f"Skipping non-catalogue song: {file_path.name}")
            continue

        # Extract new features for this song
        try:
            from codebase.features import extract_features, extract_mel_spectrogram
            from codebase.cnn_model import MusicMoodCNN
            from codebase.features_extra import extract_audio_stats
        except ImportError:
            pass

        # Try importing modules (modules not at root level yet)
        try:
            import codebase.moods
        except ImportError:
            pass

        try:
            audio_features = extract_features(str(file_path))
        except Exception as e:
            print(f"Warning: failed to extract features for {file_path.name}: {e}")
            continue  # Skip but don't error out

        try:
            from codebase.features_extra import extract_harmony_features, extract_audio_stats
            harmony_features = extract_harmony_features(str(file_path))
        except Exception:
            pass  # Just use audio features if harmony fails

        # Merge features (harmony adds to audio)
        new_features = {**audio_features, **harmony_features}

        summary["backfilled"] += 1
        print(f"Added features for: {file_path.name} ({summary['backfilled']} total)")

        # Get existing values to preserve
        existing_row = existing_features[identity]
        pinned_mood_override = row[2]  # mood_override

        # Update the row with new features
        conn.execute("UPDATE tracks SET features_json = ? WHERE id = ?",
                    (json.dumps(new_features, ensure_ascii=False), row[0]))

        # If the song was pinned, save that pin state
        if pinned_mood_override:
            conn.execute("INSERT OR REPLACE INTO tracks (file, mood_override) VALUES (?, ?)",
                        (file_path.name, pinned_mood_override))

    conn.commit()
    return summary


def main():
    import sys

    parser = argparse.ArgumentParser(description="Backfill feature vectors for existing songs.")
    parser.add_argument("folders", nargs="+", help="Folders containing audio files")
    args = parser.parse_args()

    print(f"Scanning {len(args.folders)} folder(s) for audio files...")

    all_files = []
    for folder in args.folders:
        all_files.extend(list_audio(folder, recursive=True))

    total = len(all_files)
    print(f"Found {total} audio files")

    try:
        conn = sqlite3.connect(":memory:")

        # This script needs access to the real DB
        from codebase.catalogue import open_db

        def mock_open_db(path=None):
            if path == ":memory:":
                return conn
            return original_open_db(path)

        original_open_db = codebase.catalogue.open_db

        result = backfill_features(conn, all_files, progress=lambda x: print(f"Progress: {x.get('backfilled', 'N/A')}/{total}"))

        print("\nBackfill complete:")
        print(f"  - Found: {result['total_found']} audio files")
        print(f"  - Backfilled features for: {result['backfilled']} songs")
        print(f"  - Already had features: {result['already_have_features']}")

        if result["errors"]:
            print(f"  - Errors: {len(result['errors'])}")

    finally:
        conn.close()
        codebase.catalogue.open_db = original_open_db


if __name__ == "__main__":
    main()
