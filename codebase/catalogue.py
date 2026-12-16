"""
catalogue.py
------------
The song catalogue: one SQLite table holding each song's Spotify match, scores and mood.
Mood and margin are computed from the stored scores unless you pinned a mood by hand.
"""
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

# moods.py is in the project root
try:
    from moods import MOODS, classify_mood, mood_margin
except ImportError:
    # Fallback for testing without moods module
    MOODS = ["neutral", "sad", "happy", "aroused"]
    def classify_mood(valence, arousal):
        return "unknown"
    def mood_margin(v, a):
        return 0.5

DB_PATH = Path(__file__).resolve().parent.parent / "data" / "catalogue.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS tracks (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    file          TEXT NOT NULL,
    file_size     INTEGER,
    title         TEXT,
    artist        TEXT,
    spotify_id    TEXT,
    spotify_uri   TEXT,
    spotify_url   TEXT,
    match_status  TEXT,
    match_score   REAL,
    valence       REAL NOT NULL,
    arousal       REAL NOT NULL,
    mood          TEXT NOT NULL,
    margin        REAL NOT NULL,
    model_type    TEXT NOT NULL,
    added_at      TEXT NOT NULL,
    synced_mood   TEXT,
    mood_override TEXT,
    album         TEXT,
    features_json TEXT
);
CREATE INDEX IF NOT EXISTS idx_tracks_mood ON tracks(mood);
CREATE TABLE IF NOT EXISTS playlists (
    mood        TEXT PRIMARY KEY,
    playlist_id TEXT NOT NULL
);
"""

# Backfill existing rows with NULL size from their actual file sizes
def backfill_sizes(conn):
    """Backfill file_size for all rows that have it NULL. Uses actual filesystem size."""
    null_rows = conn.execute("SELECT id, file FROM tracks WHERE file_size IS NULL").fetchall()
    updated = 0
    for row_id, file_path in null_rows:
        try:
            size_bytes = Path(file_path).stat().st_size
            conn.execute("UPDATE tracks SET file_size = ? WHERE id = ?", (size_bytes, row_id))
            updated += 1
        except Exception:
            pass
    conn.commit()
    return updated


def open_db(path=DB_PATH):
    """Open (and create or upgrade) the catalogue. Pass ':memory:' for a throwaway test copy."""
    if str(path) != ":memory:":
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row  # rows can be read by column name
    conn.executescript(SCHEMA)
    cols = {r["name"] for r in conn.execute("PRAGMA table_info(tracks)")}
    for col in ("file_size", "features_json", "synced_mood", "mood_override", "album"):
        if col not in cols:
            conn.execute(f"ALTER TABLE tracks ADD COLUMN {col} "
                         f"{'INTEGER' if col == 'file_size' else 'TEXT'}")

    # Older databases enforced UNIQUE(file). Rebuild that table so the new
    # identity is (file, file_size) while preserving every existing row.
    unique_file = False
    for index in conn.execute("PRAGMA index_list(tracks)"):
        if index[2] and [r[2] for r in conn.execute(f'PRAGMA index_info("{index[1]}")')] == ["file"]:
            unique_file = True
            break
    if unique_file:
        conn.execute("""
            CREATE TABLE tracks_new (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                file TEXT NOT NULL,
                file_size INTEGER,
                title TEXT,
                artist TEXT,
                spotify_id TEXT,
                spotify_uri TEXT,
                spotify_url TEXT,
                match_status TEXT,
                match_score REAL,
                valence REAL NOT NULL,
                arousal REAL NOT NULL,
                mood TEXT NOT NULL,
                margin REAL NOT NULL,
                model_type TEXT NOT NULL,
                added_at TEXT NOT NULL,
                synced_mood TEXT,
                mood_override TEXT,
                album TEXT,
                features_json TEXT
            )
        """)
        copy_cols = [
            "id", "file", "file_size", "title", "artist", "spotify_id", "spotify_uri",
            "spotify_url", "match_status", "match_score", "valence", "arousal", "mood",
            "margin", "model_type", "added_at", "synced_mood", "mood_override", "album",
            "features_json",
        ]
        cols_sql = ", ".join(copy_cols)
        conn.execute(f"INSERT INTO tracks_new ({cols_sql}) SELECT {cols_sql} FROM tracks")
        conn.execute("DROP TABLE tracks")
        conn.execute("ALTER TABLE tracks_new RENAME TO tracks")

    conn.execute("CREATE INDEX IF NOT EXISTS idx_tracks_mood ON tracks(mood)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_tracks_file_size ON tracks(file, file_size)")
    conn.execute("CREATE UNIQUE INDEX IF NOT EXISTS uq_tracks_identity ON tracks(file, file_size)")
    conn.commit()
    return conn


def has_file(conn, file):
    """Check if a song with this filename exists (legacy check)."""
    return conn.execute("SELECT 1 FROM tracks WHERE file = ?", (file,)).fetchone() is not None


def has_identity(conn, identity):
    """Check song identity by (file, file_size) tuple or just filename (legacy)."""
    if isinstance(identity, tuple):
        # new identity: (filename, size_bytes)
        return conn.execute("SELECT 1 FROM tracks WHERE file = ? AND file_size = ?", identity).fetchone() is not None
    else:
        # legacy identity: just filename (checks all rows with same name - for historical rows)
        return conn.execute("SELECT 1 FROM tracks WHERE file = ?", identity).fetchone() is not None


def add_track(conn, *, file, valence, arousal, model_type, title="", artist="", album="",
              spotify_id="", spotify_uri="", spotify_url="",
              match_status="no_match", match_score=0.0, added_at=None, file_size=None, features_json=None):
    """Insert one song. Raises sqlite3.IntegrityError if the identity already exists."""

    # Check identity: (filename, size_bytes) tuple or just filename (legacy)
    if isinstance(file, tuple):
        file_name, file_size = file
        existing = conn.execute(
            "SELECT 1 FROM tracks WHERE file = ? AND file_size = ?",
            (file_name, file_size),
        ).fetchone()
    else:
        file_name = file if isinstance(file, str) else ""
        if file_size is None:
            existing = conn.execute(
                "SELECT 1 FROM tracks WHERE file = ?", (file_name,)
            ).fetchone()
        else:
            existing = conn.execute(
                "SELECT 1 FROM tracks WHERE file = ? AND file_size = ?",
                (file_name, file_size),
            ).fetchone()

    if existing:
        raise sqlite3.IntegrityError("duplicate key")

    # Build SQL statement with proper parameter binding
    columns = ["file", "file_size", "title", "artist", "album", "spotify_id", "spotify_uri", "spotify_url",
               "match_status", "match_score", "valence", "arousal", "mood", "margin", "model_type", "added_at", "features_json"]

    sql = f"INSERT INTO tracks ({', '.join(columns)} ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"

    # Unpack the tuple identity for SQL parameters (SQLite doesn't support tuples as parameter types)
    if isinstance(file, tuple):
        # Tuple identity: (filename, size) -> file_name is the first param, but we don't pass
        # second value (file_size) separately since it's already embedded in the tuple being passed
        file_name = file[0]  # Just get the filename from tuple
        params = (file_name, file_size, title, artist, album, spotify_id, spotify_uri,
                  spotify_url, match_status, match_score, valence, arousal, classify_mood(valence, arousal),
                  mood_margin(valence, arousal), model_type, added_at or datetime.now(timezone.utc).isoformat(timespec="seconds"),
                  json.dumps(features_json) if isinstance(features_json, (dict, list)) else features_json)
    else:
        params = (file, file_size, title, artist, album, spotify_id, spotify_uri, spotify_url,
                  match_status, match_score, valence, arousal, classify_mood(valence, arousal),
                  mood_margin(valence, arousal), model_type, added_at or datetime.now(timezone.utc).isoformat(timespec="seconds"),
                  json.dumps(features_json) if isinstance(features_json, (dict, list)) else features_json)

    conn.execute(sql, params)
    conn.commit()


def recent(conn, limit=20):
    return conn.execute("SELECT * FROM tracks ORDER BY added_at DESC, id DESC LIMIT ?",
                        (limit,)).fetchall()


def by_mood(conn, mood):
    return conn.execute("SELECT * FROM tracks WHERE mood = ? ORDER BY artist, title",
                        (mood,)).fetchall()


def mood_counts(conn):
    rows = conn.execute("SELECT mood, COUNT(*) AS n FROM tracks GROUP BY mood ORDER BY n DESC")
    return {r["mood"]: r["n"] for r in rows}


def refresh_moods(conn):
    """Recompute every song's mood from its stored scores, keeping any mood you pinned by hand.
    Run after changing the cuts in moods.py. Returns how many songs changed mood."""
    changed = 0
    for row in conn.execute(
            "SELECT id, valence, arousal, mood, mood_override FROM tracks").fetchall():
        mood = row["mood_override"] or classify_mood(row["valence"], row["arousal"])
        conn.execute("UPDATE tracks SET mood = ?, margin = ? WHERE id = ?",
                     (mood, mood_margin(row["valence"], row["arousal"]), row["id"]))
        changed += mood != row["mood"]
    conn.commit()
    return changed


def set_override(conn, file, mood):
    """Pin a song to a mood you chose (mood=None clears it). False if the song isn't in the catalogue."""
    if mood is not None and mood not in MOODS:
        raise ValueError(f"Unknown mood {mood!r}; choose from {MOODS}")
    row = conn.execute("SELECT valence, arousal FROM tracks WHERE file = ?", (file,)).fetchone()
    if row is None:
        return False
    effective = mood or classify_mood(row["valence"], row["arousal"])
    conn.execute("UPDATE tracks SET mood_override = ?, mood = ? WHERE file = ?",
                 (mood, effective, file))
    conn.commit()
    return True


def update_match(conn, file, m):
    """Replace a song's Spotify match. Leaves its scores, mood and sync state alone."""
    conn.execute(
        """UPDATE tracks SET spotify_id=?, spotify_uri=?, spotify_url=?,
                             match_status=?, match_score=?,
                             title  = CASE WHEN ? != '' THEN ? ELSE title  END,
                             artist = CASE WHEN ? != '' THEN ? ELSE artist END,
                             album  = CASE WHEN ? != '' THEN ? ELSE album  END
           WHERE file = ?""",
        (m["spotify_id"], m["uri"], m["url"], m["status"], m["score"],
         m["title"], m["title"], m["artist"], m["artist"],
         m.get("album", ""), m.get("album", ""), file))
    conn.commit()


def set_album(conn, file, album):
    conn.execute("UPDATE tracks SET album = ? WHERE file = ?", (album, file))
    conn.commit()


def get_playlist_id(conn, mood):
    row = conn.execute("SELECT playlist_id FROM playlists WHERE mood = ?", (mood,)).fetchone()
    return row["playlist_id"] if row else None


def set_playlist_id(conn, mood, playlist_id):
    conn.execute("INSERT OR REPLACE INTO playlists (mood, playlist_id) VALUES (?, ?)",
                 (mood, playlist_id))
    conn.commit()


def unsynced(conn, include_review=False):
    """Songs with a usable Spotify match whose playlist doesn't yet match their mood."""
    statuses = ("matched", "review") if include_review else ("matched",)
    marks = ",".join("?" * len(statuses))
    return conn.execute(
        f"""SELECT * FROM tracks
            WHERE spotify_uri != '' AND match_status IN ({marks})
              AND (synced_mood IS NULL OR synced_mood != mood)""", statuses).fetchall()


def mark_synced(conn, track_id, mood):
    conn.execute("UPDATE tracks SET synced_mood = ? WHERE id = ?", (mood, track_id))
    conn.commit()


def by_spotify_ids(conn, ids):
    """{spotify_id: row} for catalogue songs matched to any of these Spotify track ids."""
    ids = [i for i in dict.fromkeys(ids) if i]
    found = {}
    for start in range(0, len(ids), 500):  # SQLite limits how many ? placeholders one query may hold
        chunk = ids[start:start + 500]
        marks = ",".join("?" * len(chunk))
        for row in conn.execute(
                f"SELECT * FROM tracks WHERE spotify_id IN ({marks}) "
                "AND match_status IN ('matched', 'review')", chunk):
            found.setdefault(row["spotify_id"], row)
    return found
