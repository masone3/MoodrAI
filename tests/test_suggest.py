import pytest

from codebase.catalogue import add_track, open_db, set_override
from codebase.suggest import build_suggestions, create_picks_playlist, fit


@pytest.fixture
def conn():
    c = open_db(":memory:")
    yield c
    c.close()


def song(conn, name, v=0.9, a=0.9, artist="Band", sid=None, status="matched", uri=None):
    add_track(conn, file=name, valence=v, arousal=a, model_type="reg", artist=artist,
              spotify_id=sid or "sp-" + name,
              spotify_uri="spotify:track:" + name if uri is None else uri,
              match_status=status)


def playlist(*ids, artist="A"):
    return [{"id": i, "uri": "", "title": "T", "artist": artist, "url": ""} for i in ids]


def seeded(conn):
    """A playlist of three euphoric songs the catalogue knows about."""
    for i in (1, 2, 3):
        song(conn, f"p{i}.mp3", sid=f"p{i}")
    return playlist("p1", "p2", "p3")


def test_fit_falls_off_with_distance():
    assert fit("euphoric", {"euphoric": 1.0}) == 1.0
    assert fit("serene", {"euphoric": 1.0}) == 0.25
    assert fit("melancholy", {"euphoric": 1.0}) == 0.5 ** 4


def test_picks_fitting_songs_that_are_not_on_the_playlist(conn):
    tracks = seeded(conn)
    song(conn, "same.mp3", artist="X")                 # euphoric: perfect fit
    song(conn, "near.mp3", v=0.5, a=0.9, artist="Y")   # energetic: one step away
    song(conn, "far.mp3", v=0.1, a=0.1, artist="Z")    # melancholy: too far
    out = build_suggestions(conn, tracks)
    assert [p["file"] for p in out["picks"]] == ["same.mp3", "near.mp3"]
    assert out["picks"][0]["score"] == 1.0 and out["picks"][1]["score"] == 0.5
    assert out["profile"] == {"euphoric": 1.0}
    assert out["basis"] == {"classified": 3, "estimated": 0}
    assert not {"p1.mp3", "p2.mp3", "p3.mp3"} & {p["file"] for p in out["picks"]}


def test_a_thin_profile_is_refused(conn):
    song(conn, "p1.mp3", sid="p1")
    with pytest.raises(ValueError, match="too few"):
        build_suggestions(conn, playlist("p1", *[f"u{i}" for i in range(20)]))


def test_artist_estimates_count_half_and_are_reported(conn):
    for i in range(3):
        song(conn, f"f{i}.mp3", artist="Fan", sid=f"f{i}")
    tracks = playlist(*[f"x{i}" for i in range(6)], artist="Fan")  # not in the catalogue
    out = build_suggestions(conn, tracks)
    assert out["basis"] == {"classified": 0, "estimated": 6}
    assert len(out["picks"]) == 3


def test_no_artist_dominates_the_list(conn):
    tracks = seeded(conn)
    for i in range(5):
        song(conn, f"s{i}.mp3", artist="Same Band")
    assert len(build_suggestions(conn, tracks)["picks"]) == 3


def test_duplicates_unmatched_and_pinned_songs(conn):
    tracks = seeded(conn)
    song(conn, "a.mp3", artist="X", sid="dup")
    song(conn, "a (video).mp3", artist="X", sid="dup")  # the same Spotify track again
    song(conn, "n.mp3", artist="Y", status="no_match")
    song(conn, "q.mp3", artist="Z")
    set_override(conn, "q.mp3", "melancholy")            # you say it is sad, so it no longer fits
    assert [p["file"] for p in build_suggestions(conn, tracks)["picks"]] == ["a.mp3"]


class FakeClient:
    def __init__(self, existing=None):
        self.existing = existing or []
        self.created, self.added, self.tracks = [], [], {}

    def my_playlists(self):
        return self.existing

    def playlist_tracks(self, playlist_id):
        return [{"uri": u} for u in self.tracks.get(playlist_id, [])]

    def create_playlist(self, name, description=""):
        self.created.append(name)
        return "new1"

    def add_items(self, playlist_id, uris):
        self.added.append((playlist_id, list(uris)))


PICKS = [{"uri": "spotify:track:a"}, {"uri": "spotify:track:b"}]


def test_create_makes_a_picks_playlist():
    c = FakeClient()
    out = create_picks_playlist(c, "Road trip", PICKS)
    assert c.created == ["Moodr picks: Road trip"] and out["added"] == 2
    assert c.added == [("new1", ["spotify:track:a", "spotify:track:b"])]


def test_create_reuses_an_existing_playlist_and_adds_only_new_songs():
    c = FakeClient(existing=[{"id": "old", "name": "Moodr picks: Road trip"}])
    c.tracks["old"] = ["spotify:track:a"]
    out = create_picks_playlist(c, "Road trip", PICKS)
    assert not c.created and c.added == [("old", ["spotify:track:b"])]
    assert out["added"] == 1 and out["kept"] == 1


def test_playlist_name_is_capped_at_100_characters():
    c = FakeClient()
    create_picks_playlist(c, "x" * 300, PICKS)
    assert len(c.created[0]) == 100


def test_the_same_song_on_another_release_is_not_suggested(conn):
    tracks = seeded(conn)
    add_track(conn, file="dih.mp3", valence=0.9, arousal=0.9, model_type="reg",
              artist="Alice In Chains", title="Down In A Hole", spotify_id="album-id",
              spotify_uri="spotify:track:album-id", match_status="matched")
    remaster = {"id": "remaster-id", "uri": "", "artist": "Alice In Chains", "url": "",
                "title": "Down In A Hole (2022 Remaster)"}
    picks = build_suggestions(conn, tracks + [remaster])["picks"]
    assert "dih.mp3" not in [p["file"] for p in picks]