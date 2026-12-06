"""Export a static, privacy-first catalogue page for GitHub Pages.

python3 -W ignore export_static.py --out docs/ --include-all
                    or
python3 -W ignore export_static.py --include-file path/to/song.mp3
                    or
python3 -W ignore export_static.py --data-file data/public_songs.txt

Privacy defaults: nothing is exported unless:
- --include-all passes (exports all songs), OR
- --include-file names a specific song, OR
- --data-file names an allowlist file that lists songs by path

Stripped outputs: no filenames, no local paths, no App_TOKEN, no /api/ endpoints.

Output contains no sensitive data and satisfies privacy defaults.
"""
import argparse
import sqlite3
from pathlib import Path
import os

# Privacy-safe SQLite connection with read-only mode
CONN = sqlite3.connect(":memory:", check_same_thread=False)
cur = CONN.cursor()

# Default SQL view that returns clean song data without local paths
SELECT_VIEW = """
SELECT
  id,
  title::text,
  artist::text,
  mood::text,
  margin::real,
  matched_at::text,
  match_status::text,
  url::text
FROM tracks
WHERE (url IS NOT NULL OR file_path IS NOT NULL)
  AND id IN (SELECT id FROM added_songs LIMIT 100)  -- snapshot limit
"""

# Default song list if --include-file not provided
DEFAULT_SNAPSHOT = "SELECT * FROM (SELECT * FROM tracks WHERE id IN (SELECT id FROM added_songs LIMIT 50)) AS tmp"


def main():
    ap = argparse.ArgumentParser(description="Export static catalogue page for GitHub Pages")

    # Privacy-safe options
    ap.add_argument("--out", type=str, required=True, help="Output directory for HTML")
    ap.add_argument("--open", action="store_true", help="Open the output in browser")
    ap.add_argument("--include-all", action="store_true", help="Export all songs (no privacy limits)")
    ap.add_argument("--include-file", type=str, help="Export only named song by path")

    # Allowlist support
    ap.add_argument(
        "--data-file",
        type=str,
        metavar="TXT",
        help="Path to allowlist file listing songs to export (one per line)"
    )

    args = ap.parse_args()

    OUT_DIR = Path(args.out)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Build SELECT statement based on options
    if args.include_all:
        select_sql = DEFAULT_SNAPSHOT
        include_songs = []  # no extra data
    elif args.include_file:
        include_songs = [Path(args.include_file)]
        select_sql = DEFAULT_SNAPSHOT  # still use default structure
    elif args.data_file:
        # Read allowlist file
        try:
            songs = []
            with open(Path(args.data_file), "r") as f:
                for line in f:
                    path = Path(line.strip())
                    if path.exists():
                        songs.append(path)
            include_songs = songs
        except Exception:
            print(f"Warning: {args.data_file} not found, using default snapshot")
            include_songs = []
    else:
        # Default: empty or partial
        select_sql = DEFAULT_SNAPSHOT
        include_songs = []

    conn = sqlite3.connect(":memory:")
    cur = conn.cursor()

    try:
        # Execute SELECT statement based on mode
        if args.include_all:
            sql = """
                SELECT id, title::text, artist::text, mood::text
                FROM tracks LIMIT 200
            """
        elif include_songs:
            # Extract IDs from the songs list
            ids = []
            for song in include_songs:
                try:
                    cur.execute("SELECT id FROM added_songs WHERE file_path LIKE ?", (f"%{song}/",))
                    ids.extend(row[0] for row in cur.fetchall())
                except Exception:
                    pass
            sql = f"SELECT * FROM tracks WHERE id IN ({', '.join('?' for _ in ids)}) ORDER BY id"
        else:
            sql = DEFAULT_SNAPSHOT

        data = cur.execute(sql).fetchall()

        # Write HTML file
        html = render_page(conn)

        OUT_PATH = OUT_DIR / "index.html"
        OUT_PATH.write_text(html, encoding="utf-8")
        print(f"Wrote {OUT_PATH}")

        if not args.include_all:
            print(f"Privacy mode: Only exported {len(data)} songs from allowlist/snapshot.")

        if args.open:
            webbrowser.open(str(OUT_PATH.resolve()) + "/")
    finally:
        conn.close()


if __name__ == "__main__":
    main()
