"""
suggest.py
----------
"Songs I might like": take the mood profile of a Spotify playlist and pick songs from YOUR
catalogue that fit it but aren't on it. This finds songs you have already added, not new music,
and it matches mood, which is not the same as taste.
"""
from collections import Counter

from codebase.artist_estimate import artist_key, song_key
from codebase.moods import GRID
from codebase.playlist_classify import classify_playlist

ESTIMATE_WEIGHT = 0.5      # an artist-based estimate counts half a real classification
MIN_PROFILE_WEIGHT = 3.0   # a profile built from less than this is too thin to trust
MIN_SCORE = 0.4            # same mood = 1.0, a neighbouring mood = 0.5, two steps away = 0.25
MAX_PER_ARTIST = 3
COUNT = 25

_BANDS = ("low", "mid", "high")
POSITION = {mood: (_BANDS.index(a), _BANDS.index(v)) for (a, v), mood in GRID.items()}


def distance(mood_a, mood_b):
    """Steps between two moods on the 3x3 grid (up/down/left/right)."""
    (a1, v1), (a2, v2) = POSITION[mood_a], POSITION[mood_b]
    return abs(a1 - a2) + abs(v1 - v2)


def fit(mood, profile):
    """How well a song of this mood fits a profile {mood: share}: 1.0 is a perfect fit."""
    return sum(share * 0.5 ** distance(mood, m) for m, share in profile.items())


def build_suggestions(conn, tracks, count=COUNT, min_score=MIN_SCORE, max_per_artist=MAX_PER_ARTIST):
    classified = classify_playlist(conn, tracks)
    weights, basis = Counter(), {"classified": 0, "estimated": 0}
    for it in classified["items"]:
        if it["status"] == "classified":
            weights[it["mood"]] += 1.0
            basis["classified"] += 1
        elif it["status"] == "estimated":
            weights[it["mood"]] += ESTIMATE_WEIGHT
            basis["estimated"] += 1
    total = sum(weights.values())
    if total < MIN_PROFILE_WEIGHT:
        raise ValueError(
            f"Only {basis['classified']} of this playlist's {len(tracks)} tracks are in your "
            f"catalogue (plus {basis['estimated']} estimated from artists you've added). That is "
            "too few to build a mood profile. Add more of its songs first.")
    profile = {m: w / total for m, w in weights.most_common()}

    on_playlist = {t["id"] for t in tracks}
    on_playlist_keys = {k for k in (song_key(t["artist"], t["title"]) for t in tracks) if k}
    rows = conn.execute(
        "SELECT * FROM tracks WHERE match_status = 'matched' AND spotify_uri != '' "
        "AND spotify_id != '' ORDER BY (mood_override IS NULL), id").fetchall()
    seen, seen_keys, scored = set(), set(), []
    for r in rows:
        key = song_key(r["artist"], r["title"])
        if (r["spotify_id"] in seen or r["spotify_id"] in on_playlist
                or (key and (key in on_playlist_keys or key in seen_keys))):
            continue
        seen.add(r["spotify_id"])  # a song added under two file names or releases counts once
        if key:
            seen_keys.add(key)
        s = fit(r["mood"], profile)
        if s >= min_score:
            scored.append((s, r))
    # best fit first; then a mood you pinned; then the more certain model score
    scored.sort(key=lambda x: (-x[0], not x[1]["mood_override"], -x[1]["margin"],
                               x[1]["artist"] or "", x[1]["title"] or ""))

    picks, per_artist = [], Counter()
    for s, r in scored:
        key = artist_key(r["artist"])
        if key and per_artist[key] >= max_per_artist:
            continue
        per_artist[key] += 1
        picks.append({"file": r["file"], "title": r["title"] or r["file"], "artist": r["artist"] or "",
                      "mood": r["mood"], "pinned": bool(r["mood_override"]),
                      "score": round(s, 2), "url": r["spotify_url"] or "", "uri": r["spotify_uri"]})
        if len(picks) >= count:
            break
    return {"profile": profile, "basis": basis, "candidates": len(seen),
            "fitting": len(scored), "picks": picks}


def create_picks_playlist(client, source_name, picks):
    """Write the picks to a private 'Moodr picks: <name>' playlist, reusing it if it exists."""
    name = f"Moodr picks: {source_name}"[:100]
    existing = next((p["id"] for p in client.my_playlists() if p.get("name") == name), None)
    if existing:
        playlist_id = existing
        have = {t["uri"] for t in client.playlist_tracks(existing)}
    else:
        playlist_id = client.create_playlist(
            name, f'Songs from my Moodr catalogue that fit the mood of "{source_name}"')
        have = set()
    new = [p["uri"] for p in picks if p["uri"] not in have]
    if new:
        client.add_items(playlist_id, new)
    return {"name": name, "playlist_id": playlist_id, "added": len(new),
            "kept": len(picks) - len(new)}