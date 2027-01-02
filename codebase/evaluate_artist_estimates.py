"""
Evaluate how well artist-based mood estimates perform.

Each song is estimated from the OTHER songs by its artist.

Run:
    python evaluate_artist_estimates.py
"""

from collections import Counter

from codebase.artist_estimate import (
    MIN_SONGS,
    artist_key,
    build_index,
    estimate,
)
from codebase.catalogue import open_db


def main():
    conn = open_db()

    try:
        index = build_index(conn)

        estimated = 0
        varied = 0
        correct = 0
        pinned = 0
        pinned_correct = 0

        artist_stats = []

        for key, songs in index.items():
            artist_estimated = 0
            artist_varied = 0
            artist_correct = 0

            for song in songs:
                others = [
                    other
                    for other in songs
                    if other["spotify_id"] != song["spotify_id"]
                ]

                result = estimate(others)

                if result is None:
                    continue

                if result["mood"] is None:
                    varied += 1
                    artist_varied += 1
                    continue

                estimated += 1
                artist_estimated += 1

                hit = result["mood"] == song["mood"]

                if hit:
                    correct += 1
                    artist_correct += 1

                if song["pinned"]:
                    pinned += 1
                    if hit:
                        pinned_correct += 1

            if artist_estimated:
                artist_stats.append(
                    (
                        key,
                        len(songs),
                        artist_correct / artist_estimated,
                        artist_varied,
                        artist_estimated,
                    )
                )

        all_songs = [
            song
            for songs in index.values()
            for song in songs
        ]

        total = len(all_songs)

        print(
            f"{total} unique matched songs. "
            f"An estimate needs {MIN_SONGS} OTHER songs by the artist."
        )
        print(
            f"Testable: {estimated + varied} | "
            f"Estimated: {estimated} | "
            f"Too varied: {varied}"
        )

        if estimated == 0:
            print("There were not enough testable songs to calculate accuracy.")
            return

        baseline_counts = Counter(song["mood"] for song in all_songs)
        baseline = baseline_counts.most_common(1)[0][1] / total

        print(
            f"\nArtist estimate accuracy: "
            f"{correct / estimated:.1%} "
            f"({correct} of {estimated})"
        )
        print(
            f"Always guessing the most common catalogue mood: {baseline:.1%}"
        )
        print(f"Random guessing across 9 moods: {1 / 9:.1%}")

        if pinned:
            print(
                f"Pinned-song accuracy: {pinned_correct / pinned:.1%} "
                f"({pinned_correct} of {pinned})"
            )

        print(
            "\nCaution: unpinned moods are model-assigned, so this partly "
            "measures whether the model scores an artist's songs alike. "
            "The pinned-song result is a more independent check."
        )

        if artist_stats:
            print("\nPer-artist statistics:")
            print("-" * 78)
            print(
                f"{'Artist':<24} {'Songs':>7} "
                f"{'Accuracy':>10} {'Varied':>8} {'Tested':>8}"
            )

            for key, count, accuracy, artist_varied, tested in sorted(
                artist_stats,
                key=lambda item: item[2],
                reverse=True,
            ):
                print(
                    f"{key[:24]:<24} {count:>7} "
                    f"{accuracy:>9.1%} {artist_varied:>8} {tested:>8}"
                )

            print("-" * 78)

    finally:
        conn.close()


if __name__ == "__main__":
    main()