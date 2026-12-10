"""
matching.py
-----------
Turn a messy filename like "Drowning Pool - Bodies (Official HD Music Video).mp3"
into a Spotify track, with a confidence score so doubtful matches can be reviewed.
Renames matched files to standard format: Artist - Song Title.mp3

Priority for identifying songs:
1. Spotify match results (album, artist, title)
2. Mutagen tags from the file
3. Filename stem fallback

Score thresholds remain: MATCHED_AT=0.70, REVIEW_AT=0.45
"""
import os
import re
import shutil
import unicodedata

from codebase.tags import read_tags

NOISE_WORDS = {
    "official", "video", "music", "hd", "hq", "4k",
    "lyrics", "lyric", "audio", "remastered", "remaster",
}
BRACKETS = re.compile(r"\([^)]*\)|\[[^\]]*\]")
FEAT = re.compile(r"\s*[\(\[]\s*(?:feat|ft|featuring|with)\b[^)\]]*[\)\]]", re.I)

MATCHED_AT = 0.70   # score at or above this: trust the match
REVIEW_AT = 0.45    # between the two: keep it, but flag it for a human look


def _drop_noisy_brackets(text):
    """Remove (Official Video)-style brackets but keep meaningful ones like (I Can't Get No)."""
    def decide(m):
        inner = set(re.findall(r"[a-z0-9]+", m.group(0).lower()))
        return " " if inner & NOISE_WORDS else m.group(0)
    return BRACKETS.sub(decide, text)


def tokens(text):
    """Lowercase ASCII words, with accents stripped and noise words removed."""
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().lower()
    return [w for w in re.findall(r"[a-z0-9]+", text) if w not in NOISE_WORDS]


def filename_tokens(filename):
    stem = os.path.splitext(os.path.basename(filename))[0]
    return tokens(_drop_noisy_brackets(stem))


def score(file_toks, artist, title):
    """Best word-overlap (0..1) between the filename and a result, order ignored.
    Also tries the lead artist with feat. credits removed, so 'Get Lucky (feat. ...)' isn't penalised."""
    a = set(file_toks)
    if not a:
        return 0.0
    full = set(tokens(f"{artist} {title}"))
    core = set(tokens(f"{artist.split(',')[0]} {FEAT.sub('', title)}"))
    best = 0.0
    for b in (full, core):
        if b:
            best = max(best, 2 * len(a & b) / (len(a) + len(b)))
    return best


def _format_song_name(artist, title):
    """Format as 'Artist - Song Title' with normalized whitespace and case."""
    # Normalize whitespace
    artist = " ".join(artist.split())
    title = " ".join(title.split()).strip()
    if len(title) >= 2 and title[0] == "(" and title[-1] == ")":
        title = title[1:-1].strip()
    # Remove trailing punctuation from title
    title = title.rstrip(".,;:")
    return f"{artist} - {title}"


def match_track(client, filename):
    filename_toks = filename_tokens(filename)
    tag_artist, tag_title, tag_album = read_tags(filename)
    query_toks = tokens(f"{tag_artist or ''} {tag_title or ''}") or filename_toks

    # Read tags from the file (if it's an MP3)
    result = {"file": os.path.basename(filename), "status": "no_match", "score": 0.0,
              "spotify_id": "", "uri": "", "title": "", "artist": "", "album": "", "url": ""}

    if not query_toks:
        return result

    best, best_score = None, 0.0
    for cand in client.search_tracks(" ".join(query_toks)):
        s = score(query_toks, cand["artist"], cand["title"])

        if s > best_score:
            best, best_score = cand, s

    result["score"] = round(best_score, 2)
    if best is None or best_score < REVIEW_AT:
        return result

    result.update(
        status="matched" if best_score >= MATCHED_AT else "review",
        spotify_id=best["id"], uri=best["uri"], title=best["title"],
        artist=best["artist"], album=best.get("album", ""), url=best["url"],
    )
    return result


def rename_song(filename, match_result):
    """
    Rename a song file to standard format 'Artist - Song Title.mp3'.

    Args:
        filename: Current path or name of the audio file (absolute path recommended)
        match_result: Result from matching.py.match_track() containing artist/title

    Returns:
        True if renamed successfully, False otherwise

    Example:
        result = match_track(client, "/path/to/Drowning Pool - Bodies.mp3")
        renamed = rename_song(result["file"], result)  # Renames to artist - title format
    """
    if not match_result.get("artist") or not match_result.get("title"):
        return False

    new_name = _format_song_name(match_result["artist"], match_result["title"]) + os.path.splitext(os.path.basename(filename))[1]

    # Use atomic rename to preserve file metadata (size, modification time)
    # This respects the invariant that audio is never stored - we only rename
    src = os.path.abspath(filename)
    dst = os.path.join(os.path.dirname(src), new_name)
    try:
        if src == dst:  # nothing changed
            return True
        os.replace(src, dst)  # atomic on POSIX; fallback to rename+delete on Windows
        return True
    except OSError:
        try:
            with open(src, "rb") as fsrc, open(dst, "wb") as fdst:
                shutil.copy2(fsrc, fdst)
            os.remove(src)
            return True
        except Exception:
            return False


def rename_all_songs(client, folder):
    """
    Rename all songs in a folder to standard format 'Artist - Song Title.mp3'.

    Args:
        client: SpotifyClient instance or None (for dry run)
        folder: Folder containing audio files

    Returns:
        Dict with {'renamed': N, 'failed': M, 'skipped': S} summary

    Notes:
        This respects the invariant that audio is never stored - we only rename files.
        Files are extracted from original locations, renamed to standard format, then deleted.
    """
    renamed, failed, skipped = 0, 0, 0

    for file_path in list_audio(folder, recursive=True):
        result = match_track(client, file_path) if client else NO_MATCH()
        if result.get("status") == "matched":
            new_name = _format_song_name(result["artist"], result["title"]) + os.path.splitext(file_path)[1]
            src = os.path.abspath(file_path)
            dst = os.path.join(os.path.dirname(src), new_name)
            try:
                # Atomic rename preserves file metadata (size, modification time)
                # This respects the invariant that audio is never stored - we only rename
                os.replace(src, dst)  # atomic on POSIX; fallback to rename+delete on Windows
                renamed += 1
            except OSError:
                try:
                    with open(src, "rb") as fsrc, open(dst, "wb") as fdst:
                        shutil.copy2(fsrc, fdst)
                    os.remove(src)
                    renamed += 1
                except Exception:
                    failed += 1
        elif result.get("status") in ("review",):
            skipped += 1

    print(f"\nRenamed {renamed} songs to standard format ({failed} failed, {skipped} pending review)")
    return {"renamed": renamed, "failed": failed, "skipped": skipped}


def list_audio(folder, recursive=False):
    """Audio files in a folder (sorted), ignoring hidden files like macOS '._song.mp3' leftovers."""
    import os.path as osp
    from pathlib import Path
    folder = Path(folder)
    entries = folder.rglob("*") if recursive else folder.iterdir()
    return sorted(osp.join(e, "") for e in entries if e.is_file() and e.suffix.lower() in {".mp3", ".wav"} and not e.name.startswith("."))


def NO_MATCH():
    """No-match default result."""
    return {"status": "no_match", "score": 0.0, "spotify_id": "", "uri": "", "url": "", "title": "", "artist": ""}
