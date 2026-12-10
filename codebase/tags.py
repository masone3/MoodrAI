"""
tags.py
--------
Tolerant MP3 tag reader using mutagen. Returns (artist, title, album) tuples.
Handles corrupt files and untagged files by returning empty values.

Usage:
    from codebase.tags import read_tags
    artist, title, album = read_tags("song.mp3")
"""
from __future__ import annotations

from mutagen import File


def read_tags(path):
    """Read MP3 tags from an audio file.

    Returns:
        tuple: (artist, title, album) - each may be None if tag is missing, corrupt, or N/A.
               For untagged files, returns (None, None, None).

    Example:
        >>> read_tags("Drowning Pool - Bodies.mp3")
        ('Drowning Pool', 'Bodies', 'Under The Influence')
    """
    if not path:
        return None, None, None
    path = str(path)

    try:
        audio = File(path, easy=True)
        if audio is None or audio.tags is None:
            return None, None, None
        artist = (audio.tags.get("artist") or [None])[0]
        title = (audio.tags.get("title") or [None])[0]
        album = (audio.tags.get("album") or [None])[0]
    except Exception:
        # Corrupt file or any other error - return empty values
        return None, None, None

    return (artist, title, album)


def load_tag_info(filename):
    """Load tag information from a song file. Returns structured dict."""
    artist, title, album = read_tags(filename)
    return {
        "artist": artist,
        "title": title,
        "album": album,
    }
