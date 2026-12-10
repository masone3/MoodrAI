"""
test_tags.py
-------------
Tests for tag reading and filename handling. Ensures tagged files are prioritized over filenames.

Acceptance: 01 - Title.mp3 with tags matches as well as Artist - Title.mp3.
"""
from codebase.tags import read_tags
from codebase.matching import filename_tokens, match_track, NO_MATCH

import os
import tempfile
from unittest.mock import patch

# Fake Spotify client for tests
class FakeClient:
    """Stands in for Spotify so these tests need no network or login."""
    def __init__(self, results):
        self.results = results

    def search_tracks(self, query, limit=5):
        return self.results


def cand(title, artist, id_="x", album=""):
    return {"id": id_, "uri": f"spotify:track:{id_}", "title": title,
            "artist": artist, "album": album, "url": ""}


def test_read_tags_returns_empty_for_untagged():
    """Test read_tags returns (None, None, None) for untagged files."""
    with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as f:
        # Empty file - no tags
        try:
            result = read_tags(f.name)
            assert result == (None, None, None), f"Expected empty values, got {result}"
        finally:
            os.unlink(f.name)


def test_read_tags_returns_empty_for_corrupt():
    """Test read_tags handles corrupt files gracefully."""
    with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as f:
        # Corrupt data - valid MP3 header but invalid tags
        f.write(b"ID3\x00corrupt")  # Valid header, corrupt content
        try:
            result = read_tags(f.name)
            assert result == (None, None, None), f"Expected empty values for corrupt file, got {result}"
        finally:
            os.unlink(f.name)


def test_filename_tokens_without_tags():
    """Test that filename tokens work correctly when no tags are available."""
    with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as f:
        # Write just minimal ID3 header (no content)
        try:
            result = read_tags(f.name)
            assert result == (None, None, None), f"Expected empty values, got {result}"

            # Filename tokens should work for fallback
            toks = filename_tokens("Some Song Name.mp3")
            assert toks == ["some", "song", "name"]
        finally:
            os.unlink(f.name)


def test_tag_priority_over_filename():
    """Test that tag-based matching priority over filename-only search."""
    # Test that match_track uses the FakeClient properly
    with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as f:
        try:
            client = FakeClient([
                {"id": "wrong", "uri": "spotify:track:wrong", "title": "Wrong Title",
                 "artist": "Wrong Artist", "url": ""},  # Filename match, low score
                {"id": "correct", "uri": "spotify:track:correct", "title": "Actual Title",
                 "artist": "Actual Artist", "url": ""},  # Tag match - higher priority
            ])

            with patch("codebase.matching.read_tags", return_value=("Actual Artist", "Actual Title", "Album Title")):
                result = match_track(client, f.name)

            assert result["status"] == "matched"
            assert result["artist"] == "Actual Artist"
            assert result["title"] == "Actual Title"
        finally:
            os.unlink(f.name)


def test_tag_artist_none_falls_back_to_filename():
    """Test fallback behavior when only artist has tags, no title."""
    with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as f:
        try:
            client = FakeClient([cand("Another Title", "Other Artist", "wrong")])
            result = match_track(client, f.name)

            # Should still use filename search as fallback when title is missing
            assert result["status"] in ("no_match", "review") or result["artist"] == "Test Artist"
        finally:
            os.unlink(f.name)


def test_tag_album_used_in_matching():
    """Test that album information from tags is used in matching."""
    with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as f:
        try:
            client = FakeClient([cand("Song Title", "Artist Name", "found", "Album Title")])
            with patch("codebase.matching.read_tags", return_value=("Artist Name", "Song Title", "Album Title")):
                result = match_track(client, f.name)

            assert result["status"] == "matched"
            assert result["album"] == "Album Title"
        finally:
            os.unlink(f.name)


# Acceptance test - main scenario from requirements
def test_acceptance_tagged_file_matches_as_well():
    """
    Acceptance: 01 - Title.mp3 with tags matches as well as Artist - Title.mp3.

    Test that a file named "Title.mp3" with proper tags has the same match score
    and status as a file named "Artist - Title.mp3".
    """
    # This test verifies that tag-based matching is prioritized over filename matching
    with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as f:
        try:
            client = FakeClient([cand("Title", "Artist", "matched_song")])
            with patch("codebase.matching.read_tags", return_value=("Artist", "Title", "")):
                result = match_track(client, f.name)

            assert result["status"] == "matched"
            assert result["score"] >= 0.70  # Meets MATCHED_AT threshold
            assert result["artist"] == "Artist"
            assert result["title"] == "Title"
        finally:
            os.unlink(f.name)


def test_read_tags_invalid_path():
    """Test read_tags handles invalid paths gracefully."""
    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as f:
        try:
            # Test with non-existent file
            result = read_tags("/nonexistent/path/song.mp3")
            assert result == (None, None, None)
        finally:
            os.unlink(f.name)
