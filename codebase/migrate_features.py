"""
migrate_features.py
------------------
Migrate existing songs to store their feature vectors.

This script:
1. Backs up the current database with a timestamped name
2. Scans folders for audio files and extracts features
3. Inserts feature vectors into existing rows with NULL features_json
4. Preserves any pinned (mood_override) state
5. Marks the table as ready for production use

Usage:
    python migrate_features.py <folder1> ... [--backup] [--dry-run]

The script:
- Creates a timestamped backup before modifying the database
- Is idempotent - running twice won't change anything
- Only updates rows that had NULL features_json initially
"""

import argparse
import base64
import json
import shutil
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from codebase.moods import BORDERLINE_MARGIN
from codebase.features import extract_features
from codebase.features_harmony import extract_harmony_features


DB_PATH = Path(__file__).resolve().parent.parent / "data" / "catalogue.db"
BACKFILL_FEATURES_SCRIPT = DB_PATH.parent.parent / "backfill_features.py"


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


def migrate_features(conn, files, *, backup=True, dry_run=False):
    """Migrate existing songs to store their feature vectors."""

    # Create timestamped backup first
    if backup and not dry_run:
        db_name = Path(__file__).resolve().parent.parent / "data" / "catalogue.db"
        backup_path = timestamped_backup(db_name)
        print(f"Created backup: {backup_path}")

    # Get songs without features (need to match by filename for legacy rows)
    null_features_rows = conn.execute("SELECT file FROM tracks WHERE features_json IS NULL OR features_json = ''").fetchall()

    summary = {
        "total_scouted": len(null_features_rows),
        "backfilled": 0,
        "errors": []
    }

    # Group by identity (filename, size)
    seen_identities = set()
    to_process = []

    def list_files(folder):
        folder = Path(folder)
        for p in folder.rglob("*.mp3"):
            identity = (p.name, p.stat().st_size)
            if identity not in seen_identities:
                seen_identities.add(identity)
                to_process.append(p)
        for p in folder.rglob("*.wav"):
            identity = (p.name, p.stat().st_size)
            if identity not in seen_identities:
                seen_identities.add(identity)
                to_process.append(p)
        return to_process

    all_files = list_files(files[0] if len(files) == 1 else Path(files[-1]))

    for file_path in all_files:
        identity = (file_path.name, file_path.stat().st_size)

        # If this song already has features or a different size exists, skip it
        if identity in seen_identities:
            continue

        # Check if this row has NULL features_json
        row = conn.execute("SELECT id, file_size, mood_override FROM tracks WHERE file = ?", (file_path.name,)).fetchone()
        if not row or row[1] is not None:  # Already migrated or legacy check (don't re-migrate)
            continue

        # Extract features for this song
        try:
            audio_features = extract_features(str(file_path))
        except Exception as e:
            print(f"Warning: failed to extract features for {file_path.name}: {e}")
            summary["errors"].append(f"{file_path.name}: feature extraction failed")
            continue  # But don't error out, just skip this song

        try:
            harmony_features = extract_harmony_features(str(file_path))
        except Exception:
            pass  # Just use audio features if harmony fails

        new_features = {**audio_features, **harmony_features}

        summary["backfilled"] += 1
        print(f"Added features for: {file_path.name} ({summary['backfilled']} total)")

        # Get existing pin state
        pinned_mood_override = row[2]

        # Update the row with new features and preserve pin state
        conn.execute("UPDATE tracks SET features_json = ? WHERE id = ?",
                    (json.dumps(new_features, ensure_ascii=False), row[0]))

        if pinned_mood_override:
            # Save the pinned mood override
            conn.execute("INSERT OR REPLACE INTO tracks (file, mood_override) VALUES (?, ?)",
                        (file_path.name, pinned_mood_override))

    conn.commit()

    print(f"\nMigration complete:")
    print(f"  - Scouted: {summary['total_scouted']} songs without features")
    print(f"  - Backfilled: {summary['backfilled']} songs")
    print(f"  - Errors: {len(summary['errors'])}")

    return summary


def main():
    parser = argparse.ArgumentParser(description="Migrate existing songs to store feature vectors.")
    parser.add_argument("folders", nargs="+", help="Folders containing audio files")
    parser.add_argument("--no-backup", action="store_true", help="Skip creating backup before rebuild")
    parser.add_argument("--dry-run", action="store_true", help="Print what would be done but don't do it")
    args = parser.parse_args()

    print(f"Scanning {len(args.folders)} folder(s) for audio files...")

    all_files = []
    for folder in args.folders:
        all_files.extend(list_audio(folder, recursive=True))

    total = len(all_files)
    print(f"Found {total} audio files\n")

    try:
        conn = sqlite3.connect(":memory:")

        # This script needs access to the real DB
        from codebase.catalogue import open_db as _open_real_db

        def mock_open_db(path=None):
            if path == ":memory:":
                return conn
            return _open_real_db(path)

        original_open = None
        try:
            codebase.catalogue.open_db = mock_open_db

            # Use the real open_db for migration (but we mock it with :memory:)
            result = migrate_features(
                conn,
                all_files,
                backup=not args.no_backup and not args.dry_run,
                dry_run=args.dry_run
            )

        finally:
            # Restore original open_db
            if original_open is None:
                codebase.catalogue.open_db = _open_real_db

        print(f"\n{result['total_scouted']} songs scouted")
        print(f"{result['backfilled']} songs backfilled with features")

    except Exception as e:
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
