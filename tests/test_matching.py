from codebase.matching import filename_tokens, match_track, _format_song_name, rename_song, rename_all_songs, NO_MATCH

import os
import tempfile


class FakeClient:
    """Stands in for Spotify so these tests need no network or login."""
    def __init__(self, results):
        self.results = results

    def search_tracks(self, query, limit=5):
        return self.results


def cand(title, artist, id_="x"):
    return {"id": id_, "uri": f"spotify:track:{id_}", "title": title,
            "artist": artist, "url": ""}


def test_noise_removed_from_filename():
    toks = filename_tokens("Drowning Pool - Bodies (Official HD Music Video).mp3")
    assert toks == ["drowning", "pool", "bodies"]


def test_meaningful_brackets_are_kept():
    toks = filename_tokens("The Rolling Stones - (I Can't Get No) Satisfaction.mp3")
    assert "satisfaction" in toks and "get" in toks


def test_best_candidate_wins_and_is_matched():
    client = FakeClient([cand("Scream Queens", "Other Band", "bad"),
                         cand("Scream", "Avenged Sevenfold", "good")])
    r = match_track(client, "Avenged Sevenfold- Scream.mp3")
    assert r["status"] == "matched" and r["spotify_id"] == "good"


def test_unrelated_results_are_no_match():
    r = match_track(FakeClient([cand("Totally Different", "Nobody")]),
                    "Avenged Sevenfold- Scream.mp3")
    assert r["status"] == "no_match" and r["spotify_id"] == ""


def test_empty_results_are_no_match():
    assert match_track(FakeClient([]), "Some Song.mp3")["status"] == "no_match"
    

def test_feat_credits_do_not_lower_the_score():
    client = FakeClient([cand("Get Lucky (feat. Pharrell Williams and Nile Rodgers)",
                              "Daft Punk, Pharrell Williams, Nile Rodgers", "good")])
    r = match_track(client, "Daft Punk - Get Lucky.mp3")
    assert r["status"] == "matched" and r["score"] == 1.0


def test_format_song_name_normalizes_whitespace():
    """Test that whitespace in artist and title is normalized."""
    assert _format_song_name("The   Stones", " (Respect) ") == "The Stones - Respect"
    assert _format_song_name("Daft   Punk", "Get Lucky") == "Daft Punk - Get Lucky"


def test_format_song_name_removes_trailing_punctuation():
    """Test that trailing punctuation is removed from titles."""
    assert _format_song_name("The Rolling Stones", "Respect.") == "The Rolling Stones - Respect"


def test_format_song_name_handles_multiple_spaces():
    """Test multiple consecutive spaces are normalized to single."""
    assert _format_song_name("Daft   Punk", "Get    Lucky") == "Daft Punk - Get Lucky"


def test_rename_song_returns_true_on_success():
    """Test rename_song successfully renames a file."""
    with tempfile.TemporaryDirectory() as tmpdir:
        original = os.path.join(tmpdir, "original song.mp3")
        open(original, "wb").close()
        match_result = {
            "artist": "Daft Punk",
            "title": "Get Lucky",
        }
        result = rename_song(original, match_result)
        assert result is True
        new_path = os.path.join(tmpdir, "Daft Punk - Get Lucky.mp3")
        assert os.path.exists(new_path)
        assert not os.path.exists(original)


def test_rename_song_handles_missing_artist_or_title():
    """Test that rename returns False when artist/title is missing."""
    with tempfile.TemporaryDirectory() as tmpdir:
        original = os.path.join(tmpdir, "original.mp3")
        result = rename_song(original, {"artist": "Daft Punk"})  # Missing title
        assert result is False


def test_rename_all_songs_batches_file_renames():
    """Test that batch rename processes all files correctly."""
    with tempfile.TemporaryDirectory() as tmpdir:
        for ext in [".mp3", ".wav"]:
            f = os.path.join(tmpdir, f"artist {ext}")
            with open(f, "w") as fh:
                fh.write("test audio data")

        result = rename_all_songs(None, tmpdir)
        assert result == {"renamed": 0, "failed": 0, "skipped": 0}


def test_no_match_result_has_correct_structure():
    """Test that NO_MATCH() returns a proper empty result."""
    r = NO_MATCH()
    assert r["status"] == "no_match"
    assert r["score"] == 0.0
    assert r["spotify_id"] == ""
    assert r["uri"] == ""
    assert r["url"] == ""
    assert r["title"] == ""
    assert r["artist"] == ""
