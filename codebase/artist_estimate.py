"""
artist_estimate.py
------------------
Estimates the mood of a song from other songs by the same artist
already present in the catalogue.
"""

import re
import unicodedata
from collections import Counter

from codebase.songkey import title_key


MIN_SONGS = 3
MIN_SHARE = 0.5
PIN_WEIGHT = 2


def artist_key(artist):
    """Normalize the primary artist name."""
    first = (artist or "").split(",")[0]

    text = unicodedata.normalize("NFKD", first)
    text = text.encode("ascii", "ignore").decode("ascii").lower()

    return " ".join(re.findall(r"[a-z0-9]+", text))


def song_key(artist, title):
    """Return normalized artist/title identity."""
    artist_id = artist_key(artist)
    title_id = title_key(title)

    if not artist_id or not title_id:
        return None

    return artist_id, title_id


def index_by_key(conn):
    """
    Return {song_key: row} for confidently matched catalogue tracks.

    Pinned copies are preferred when the same song exists more than once.
    """
    result = {}

    rows = conn.execute(
        """
        SELECT *
        FROM tracks
        WHERE match_status = 'matched'
          AND title IS NOT NULL
          AND TRIM(title) != ''
          AND artist IS NOT NULL
          AND TRIM(artist) != ''
        ORDER BY (mood_override IS NULL), id
        """
    )

    for row in rows:
        key = song_key(row["artist"], row["title"])

        if key is not None and key not in result:
            result[key] = row

    return result


def build_index(conn):
    """
    Return {artist_key: [song, ...]}.

    A song is counted once even when multiple releases or local files
    represent the same artist/title combination.
    """
    index = {}
    seen = set()

    rows = conn.execute(
        """
        SELECT
            file,
            title,
            mood,
            mood_override,
            artist,
            album,
            spotify_id
        FROM tracks
        WHERE match_status = 'matched'
          AND artist IS NOT NULL
          AND TRIM(artist) != ''
        ORDER BY (mood_override IS NULL), id
        """
    )

    for row in rows:
        artist_id = artist_key(row["artist"])
        identity = song_key(row["artist"], row["title"])

        if identity is None:
            if row["spotify_id"]:
                identity = ("spotify", row["spotify_id"])
            else:
                identity = ("file", row["file"])

        if identity in seen:
            continue

        seen.add(identity)

        mood = row["mood_override"] or row["mood"]

        index.setdefault(artist_id, []).append(
            {
                "file": row["file"],
                "spotify_id": row["spotify_id"],
                "mood": mood,
                "pinned": bool(row["mood_override"]),
                "album": row["album"] or "",
            }
        )

    return index


def estimate(songs, min_songs=MIN_SONGS, min_share=MIN_SHARE):
    """
    Estimate an artist's typical mood.

    Returns None if there are too few songs. Returns a dictionary with
    mood=None when the artist's songs are too varied for a confident guess.
    """
    if len(songs) < min_songs:
        return None

    votes = Counter()

    for song in songs:
        mood = song.get("mood")

        if not mood:
            continue

        weight = PIN_WEIGHT if song.get("pinned") else 1
        votes[mood] += weight

    if not votes:
        return None

    top_mood, top_votes = votes.most_common(1)[0]
    total_votes = sum(votes.values())
    share = top_votes / total_votes

    albums = {song.get("album", "") for song in songs}

    return {
        "mood": top_mood if share >= min_share else None,
        "top_mood": top_mood,
        "share": round(share, 2),
        "n": len(songs),
        "albums": len(albums) if all(albums) else None,
        "pinned": sum(bool(song.get("pinned")) for song in songs),
    }