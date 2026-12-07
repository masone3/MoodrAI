#!/usr/bin/env python3
"""
build_backfill_features.py
--------------------------
Backfill file_size and features_json for existing songs in the catalogue.

Usage:
    python build_backfill_features.py <folder1> ... <folderN>

Or with recursive search:
    python build_backlink_features.py -r <folder1> ...

If no arguments are given, defaults to scanning codebase/ and tests/.
"""
import argparse
import json
import sqlite3
from pathlib import Path

from codebase.catalogue import open_db
from codebase.moods import MOODS

ROOT = Path(__file__).resolve().parent.parent


def main():
    parser = argparse.ArgumentParser(
        description="Backfill file_size and features_json for existing songs in the catalogue."
    )
    parser.add_argument("folders", nargs="*", help="Audio folders to scan")
    parser.add_argument("-r", "--recursive", action="store_true", help="Scan subdirectories recursively")
    args = parser.parse_args()

    # Default search locations if none provided
    if not args.folders:
        folders = [ROOT / "codebase", ROOT / "tests"]
    else:
        folders = args.folders

    # Build list of audio files to process
    audio_files = []
    for folder in folders:
        folder_path = Path(folder)
        if not folder_path.exists():
            raise FileNotFoundError(f"Folder does not exist: {folder}")

        if args.recursive or not folder_path.is_dir():
            # Check directly and recursively if recursive flag is set
            search_mode = folder_path.rglob if args.recursive else folder_path.iterdir
        else:
            continue

        for p in search_mode("*"):
            if p.suffix.lower() in {".mp3", ".wav"} and not p.name.startswith("."):
                # Extract base name (strip subdirectory path if any)
                base_name = p.stem
                audio_files.append((str(p), base_name))

    print(f"Found {len(audio_files)} audio files to process")

    results = {"files_processed": 0, "files_backfilled": 0, "errors": []}

    # Open the existing database (for migration)
    db_path = ROOT / "data" / "catalogue.db"

    try:
        conn = open_db(":memory:")
    except Exception as e:
        print(f"Warning: Could not open test database (expected for :memory:)")
        print(f"Use {db_path} to migrate the actual catalogue.")
        raise

    # Group files by their base name and size for uniqueness check
    from collections import defaultdict
    identity_groups = defaultdict(list)

    for audio_file, base_name in audio_files:
        try:
            file_size = Path(audio_file).stat().st_size
            identity = (base_name, file_size)
            identity_groups[identity].append((audio_file, base_name))
        except Exception as e:
            results["errors"].append(f"Error reading {audio_file}: {e}")

    # Process each unique identity group - ensure only one song per identity is added
    for identity, files_in_group in identity_groups.items():
        if len(files_in_group) == 1:
            file_path, base_name = files_in_group[0]

            # Check if this identity already exists in the catalogue
            try:
                existing = conn.execute(
                    "SELECT id, title, artist, mood FROM tracks WHERE file = ? AND file_size = ?",
                    (base_name, identity[1])
                ).fetchone()

                if existing:
                    # Already added - skip
                    continue

            except Exception as e:
                print(f"Warning: Error checking for existing identity {identity}: {e}")

        try:
            # Extract features and compute scores
            from codebase.predict import predict_track
            from codebase.catalogue import has_file

            # Try prediction - skip if file doesn't exist or can't decode
            pred = predict_track(file_path)

            # Add the track with identity
            add_track(
                conn,
                file=identity,  # (filename, size) tuple
                valence=pred.valence,
                arousal=pred.arousal,
                model_type=pred.model_type,
                title=base_name.split(".")[0] + ".mp3",
                artist="",
                album="",
                file_size=identity[1],
                features_json=json.dumps(pred.features),
            )

            results["files_processed"] += 1

            # Store the file_size for the identity in the identity group
            files_in_group[0] = (file_path, base_name)

        except Exception as e:
            print(f"Warning: Could not process {base_name}: {e}")
            results["errors"].append(f"{base_name}: failed to extract features - {e}")

    conn.commit()
    conn.close()

    # Save summary
    results_file = ROOT / "models" / "backfill_results.json"
    with open(results_file, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\nBackfill complete:")
    print(f"  Files processed: {results['files_processed']}")
    print(f"  Errors: {len(results['errors'])}")
    if results['errors']:
        print(f"  First error: {results['errors'][0]}")

    return results


if __name__ == "__main__":
    main()
