"""
Synchronize the MoodrAI catalogue with Spotify.

Creates or reuses one private Spotify playlist per mood.

Examples:
    python -m codebase.sync_playlists --dry-run
    python -m codebase.sync_playlists
    python -m codebase.sync_playlists --include-review
"""

import argparse
from collections import defaultdict

from codebase.catalogue import (
    open_db,
    get_playlist_id,
    set_playlist_id,
    mark_synced,
)
from codebase.spotify_client import SpotifyClient


PLAYLIST_PREFIX = "Moodr: "


def playlist_name(mood):
    """Return the Spotify playlist name for a MoodrAI mood."""
    return f"{PLAYLIST_PREFIX}{mood}"


def _existing_playlist_map(client):
    """Return {playlist_name: playlist_id} for the user's Spotify playlists."""
    playlists = client.my_playlists()
    found = {}

    for playlist in playlists or []:
        name = playlist.get("name")
        playlist_id = playlist.get("id")

        if name and playlist_id:
            found[name] = playlist_id

    return found


def _resolve_playlist_id(conn, client, mood, existing):
    """
    Find a mood playlist in the catalogue or Spotify.

    Create it only if it does not already exist.
    """
    playlist_id = get_playlist_id(conn, mood)

    if playlist_id:
        return playlist_id

    name = playlist_name(mood)
    playlist_id = existing.get(name)

    if not playlist_id:
        playlist_id = client.create_playlist(
            name,
            description=f"Songs classified as {mood} by MoodrAI.",
        )

    set_playlist_id(conn, mood, playlist_id)
    existing[name] = playlist_id

    return playlist_id


def plan(conn, include_review=False):
    """
    Generate the Spotify additions and removals required.

    A track is added when its effective catalogue mood differs from
    synced_mood. If it was previously synchronized to another mood,
    it is also removed from the old mood playlist.
    """
    statuses = ("matched", "review") if include_review else ("matched",)
    placeholders = ",".join("?" for _ in statuses)

    rows = conn.execute(
        f"""
        SELECT *
        FROM tracks
        WHERE spotify_uri IS NOT NULL
          AND TRIM(spotify_uri) != ''
          AND match_status IN ({placeholders})
        ORDER BY id
        """,
        statuses,
    ).fetchall()

    adds = defaultdict(list)
    removes = defaultdict(list)

    for track in rows:
        new_mood = track["mood_override"] or track["mood"]
        old_mood = track["synced_mood"]

        if not new_mood or new_mood == old_mood:
            continue

        adds[new_mood].append(track)

        if old_mood:
            removes[old_mood].append(track)

    return dict(adds), dict(removes)


def apply(conn, client, adds, removes):
    """
    Apply a synchronization plan.

    Removals happen before additions. Catalogue rows are marked as
    synchronized only after the corresponding Spotify addition succeeds.

    Returns counts:
        {"added": int, "removed": int}
    """
    existing = _existing_playlist_map(client)

    added_count = 0
    removed_count = 0

    # Remove tracks from their previous mood playlists first.
    for mood, tracks in removes.items():
        playlist_id = _resolve_playlist_id(
            conn, client, mood, existing
        )

        uris = list(dict.fromkeys(
            track["spotify_uri"]
            for track in tracks
            if track["spotify_uri"]
        ))

        if not uris:
            continue

        success = client.remove_items(playlist_id, uris)

        if success is False:
            raise RuntimeError(
                f"Spotify failed to remove tracks from {playlist_name(mood)!r}"
            )

        removed_count += len(uris)

    # Add tracks to their current mood playlists.
    for mood, tracks in adds.items():
        playlist_id = _resolve_playlist_id(
            conn, client, mood, existing
        )

        uris = list(dict.fromkeys(
            track["spotify_uri"]
            for track in tracks
            if track["spotify_uri"]
        ))

        if not uris:
            continue

        success = client.add_items(playlist_id, uris)

        if success is False:
            raise RuntimeError(
                f"Spotify failed to add tracks to {playlist_name(mood)!r}"
            )

        added_count += len(uris)

        for track in tracks:
            mark_synced(conn, track["id"], mood)

    return {
        "added": added_count,
        "removed": removed_count,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Synchronize MoodrAI mood playlists with Spotify."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show planned changes without modifying Spotify.",
    )
    parser.add_argument(
        "--include-review",
        action="store_true",
        help="Also synchronize tracks with review-level matches.",
    )

    args = parser.parse_args(argv)

    conn = open_db()

    try:
        adds, removes = plan(conn, args.include_review)

        if not adds and not removes:
            print("Nothing to sync. All eligible tracks are up to date.")
            return

        for mood, tracks in sorted(adds.items()):
            print(f"+ {playlist_name(mood)}: {len(tracks)} track(s)")

            for track in tracks:
                artist = track["artist"] or "Unknown artist"
                title = track["title"] or track["file"]
                print(f"    {artist} - {title}")

        for mood, tracks in sorted(removes.items()):
            print(f"- {playlist_name(mood)}: {len(tracks)} track(s)")

        if args.dry_run:
            print("\nDry run only. Nothing was changed.")
            return

        result = apply(conn, SpotifyClient(), adds, removes)

        print("\nSynchronization complete.")
        print(f"Added: {result['added']}")
        print(f"Removed: {result['removed']}")

    finally:
        conn.close()


if __name__ == "__main__":
    main()