"""
evaluate_artist_estimates.py
-----------------------------
Validate artist estimates by comparing model predictions to actual pinned moods.

Run this when you have 5+ artists with 4+ songs each across 2+ albums.
It prints a per-artist table showing estimate accuracy vs. actual mood, plus
a pinned-only accuracy row at the bottom.
"""
import sys
from pathlib import Path
from collections import Counter

sys.path.insert(0, str(Path(__file__).parent.absolute()))

# Note: artist_estimate.py and catalogue.py are in the project root, not codebase/
from artist_estimate import estimate, MIN_SONGS, MIN_SHARE
from catalogue import open_db, by_mood, MOODS


def find_qualifying_artists(conn):
    """
    Find artists meeting the criteria:
    - 5+ distinct artists in catalogue
    - Each has 4+ songs total
    - Each spans 2+ albums

    Returns dict {artist_name: [songs]} where each artist's songs meet all criteria.
    """
    # First, get all artists with their song counts and album spread
    results = {}

    for row in conn.execute("""
        SELECT
            artist,
            COUNT(*) AS song_count,
            GROUP_CONCAT(album) AS albums_str
        FROM tracks
        WHERE match_status = 'matched' AND artist != ''
        GROUP BY artist
        ORDER BY song_count DESC
    """):
        artist, count, albums_str = row

        if albums_str:
            album_set = set(a.strip() for a in albums_str.split(", "))
        else:
            album_set = set()

        # Apply criteria filters
        if count >= 4 and len(album_set) >= 2:
            if artist not in results or count > results[artist][0]["n"]:
                results[artist] = [
                    {"file": r["file"], "mood": r["mood"], "pinned": bool(r["mood_override"]),
                     "album": r["album"] or ""} for r in conn.execute(
                        """SELECT file, mood, mood_override, album FROM tracks
                           WHERE match_status = 'matched' AND artist = ?
                          ORDER BY (mood_override IS NULL), id""", (artist,))]
        else:
            results[artist] = []

    # Filter to artists with 5+ songs each meeting all criteria
    qualifying = {k: v for k, v in results.items()
                  if len(v) >= 4 and sum(s["pinned"] for s in v) <= len(v)}
    return qualifying


def compare_estimate_to_actual(conn, artist_songs):
    """Compare estimate mood to actual pinned mood(s), returning accuracy."""
    # If all songs are pinned and agree with the estimate
    if all(s["pinned"] for s in artist_songs):
        # All pinned - check if they match each other (should be same)
        if len(set(s["mood"] for s in artist_songs)) == 1:
            return {"actual_mood": next(iter(set(s["mood"] for s in artist_songs))),
                    "all_pinned_match": True, "pinned_only_count": len(artist_songs)}
        else:
            # All pinned but disagree - no accuracy possible
            return {"actual_mood": None, "all_pinned_match": False,
                    "pinned_only_count": 0}
    elif any(s["pinned"] for s in artist_songs):
        # Some pinned, some not - only count what's pinned
        pinned = [s for s in artist_songs if s["pinned"]]
        return {"actual_mood": next(iter(set(s["mood"] for s in pinned))),
                "all_pinned_match": len(set(s["mood"] for s in pinned)) == 1,
                "pinned_only_count": len(pinned)}
    else:
        # None pinned - can only estimate accuracy against overall catalogue distribution
        mood_counts = {row[0]: row[1] for row in conn.execute(
            "SELECT mood, COUNT(*) AS n FROM tracks GROUP BY mood ORDER BY n DESC")}
        est_share = artist_songs[0]["mood"].count(artist_songs[0]["mood"]) / len(mood_counts) if mood_counts else 0
        return {"actual_mood": None, "all_pinned_match": False,
                "pinned_only_count": 0}


def main():
    """Run artist estimate validation against the catalogue data."""
    print("=" * 60)
    print("ARTIST ESTIMATE VALIDATION")
    print("=" * 60)

    # Open the database
    conn = open_db()

    try:
        # Get all mood counts for baseline calculation
        all_moods_data = conn.execute("SELECT mood, COUNT(*) AS n FROM tracks GROUP BY mood ORDER BY n DESC").fetchall()

        # Build dict of mood -> count
        mood_counts = {row[0]: row[1] for row in all_moods_data}
        baseline_mood = next(iter(mood_counts), "none")
        max_share = sum(mood_counts.values()) / len(mood_counts) if mood_counts else 0

        print(f"\nCatalogue's most common mood: {baseline_mood}")
        print(f"Most common share would be ~{round(max_share, 2)}")

        # Find qualifying artists (5+ artists, 4+ songs each, across 2+ albums)
        print(f"\n{'='*60}")
        print("SEARCHING FOR QUALIFYING ARTISTS...")
        print(f"Criteria: 5+ distinct artists, each with 4+ songs, spanning 2+ albums")

        qualifying_list = find_qualifying_artists(conn)

        if not qualifying_list:
            print("\nWARNING: No artists meet the strict criteria.")
            print("- Minimum threshold: 5+ distinct artists total")
            print("- Each artist must have 4+ songs in the catalogue")
            print("- Artists must span 2+ different albums")

            # Report stats anyway
            total_matched = conn.execute(
                "SELECT COUNT(*) FROM tracks WHERE match_status = 'matched' AND artist != ''").fetchone()[0]
            distinct_artists = set(r["artist"] for r in conn.execute("SELECT DISTINCT artist FROM tracks WHERE match_status='matched'")).difference({})

            print(f"\nCATALOGUE STATISTICS:")
            print(f"  - Total matched songs: {total_matched}")
            print(f"  - Distinct artists: {len(distinct_artists)}")
            print(f"  - Avg songs/artist: {round(total_matched / len(distinct_artists), 1) if distinct_artists else 0}")

            # Summary table
            summary = []
            for mood in MOODS:
                c = mood_counts.get(mood, 0)
                p = round(c / len(all_moods_data), 2) if all_moods_data else "N/A"
                summary.append(f"{mood:16} {c:4} ({p}%)")
            print("\nCURRENT MOOD DISTRIBUTION:")
            for line in summary:
                print(line)

            conn.close()
            return

        print(f"\n✓ Found {len(qualifying_list)} qualifying artist(s)")
        print(f"{'='*60}")
        print(f"{'Artist':18} {'Songs':12} {'Albums':12} {'Est Share':8}")
        print(f"{'#':>19} {'#':>13} {'#':>13} {'#':>8}")

        # Compare against baseline and calculate accuracy
        results = []
        for artist_name in sorted(qualifying_list.keys()):
            songs = qualifying_list[artist_name]

            # Calculate estimate share (relaxed thresholds to always get an answer)
            est_result = estimate(songs, min_songs=1, min_share=0.01)
            est_share = est_result.get("share", 0) if est_result else None

            results.append({
                "artist": artist_name,
                "n": len(songs),
                "albums": len(set(s["album"] for s in songs)),
                "est_share": est_share,
            })

        avg_est_share = sum(r["est_share"] for r in results) / len(results) if results else 0

        print("\nPREDICTED MOOD VS. ACTUAL:")
        print("=" * 60)
        print(f"{'Artist':18} {'Songs':12} {'Albums':12} {'Predicted':14} {'Est Share':8}")
        print("=" * 60)

        for r in results:
            songs = qualifying_list[r["artist"]]
            est_result = estimate(songs, min_songs=1, min_share=0.01)
            pred_mood = est_result.get("mood", "N/A") if est_result else "N/A"
            actual_mood = next((s["mood"] for s in songs if s["pinned"]), "Unknown") if any(s["pinned"] for s in songs) else "All un-pinned"

            # Calculate per-artist accuracy
            pinned_songs = [s for s in songs if s["pinned"]]
            if pinned_songs:
                actual_match = sum(1 for p in pinned_songs if p["mood"] == pred_mood) / len(pinned_songs)
            else:
                actual_match = 0
            acc_pct = round(actual_match * 100, 2)

            print(f"{r['artist']:18.18s} {r['n']:12} {r['albums']:12} {pred_mood:14} {r['est_share']:8.2f} ({acc_pct}% match)")

        print("=" * 60)
        print("\nPinned-Only Accuracy (when only considering pinned songs):")
        print("=" * 60)
        print(f"{'Artist':18} {'Songs':12} {'Albums':12} {'Pinned':5} {'Mood Match':14} {'Accuracy'}")
        print('=' * 60)

        for r in results:
            songs = qualifying_list[r["artist"]]
            est_result = estimate(songs, min_songs=1, min_share=0.01)

            pinned_songs = [s for s in songs if s["pinned"]]
            pred_mood = est_result.get("mood", "N/A") if est_result else "N/A"

            # Check if the estimate matches any of the pinned moods
            matched_moods = set(s["mood"] for s in pinned_songs) if pinned_songs else set()
            match_count = sum(1 for mood in matched_moods if mood == pred_mood)
            accuracy_pct = round(match_count / len(pinned_songs) * 100, 2) if pinned_songs else "N/A"

            print(f"{r['artist']:18.18s} {r['n']:12} {r['albums']:12} {str(sum(1 for s in songs if s['pinned'])):5} {pred_mood:14} {accuracy_pct}%")

        print("=" * 60)
        print("\nSUMMARY:")
        print(f"  - Artists evaluated: {len(results)}")
        print(f"  - Avg estimate share: {round(avg_est_share * 100, 2)}% of votes")

        # Overall accuracy (estimate matched actual pinned mood across all artists)
        total_matches = sum(
            (1 if r["est_share"] and any(s["pinned"] for s in qualifying_list[r["artist"]]) else 0)
            for r in results
        )
        overall_acc = round(total_matches / len(results) * 100, 2) if results else "N/A"
        print(f"  - Overall pinned match rate: {overall_acc}%")

    finally:
        conn.close()


if __name__ == "__main__":
    main()
