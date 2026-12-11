import http.client
import json
import threading
import sys
import os
import pytest
from pathlib import Path

# Add project root to sys.path
current = os.path.dirname(os.path.realpath(__file__))
parent = os.path.dirname(current)
sys.path.insert(0, parent)

from codebase.catalogue import add_track, open_db
from serve import make_server


class FakeSpotify:
    def __init__(self):
        self.made, self.items = {}, {}

    def my_playlists(self):
        return [{"id": "pl1", "name": "Road trip"}] + \
               [{"id": i, "name": n} for n, i in self.made.items()]

    def playlist_tracks(self, playlist_id):
        if playlist_id == "pl1":
            return [{"id": f"sp{i}", "uri": f"spotify:track:sp{i}", "title": "T",
                     "artist": "A", "url": ""} for i in (1, 2, 3)]
        return [{"id": u.split(":")[-1], "uri": u, "title": "", "artist": "", "url": ""}
                for u in self.items.get(playlist_id, [])]

    def create_playlist(self, name, description=""):
        self.made[name] = "id-" + name
        return "id-" + name

    def add_items(self, playlist_id, uris):
        self.items.setdefault(playlist_id, []).extend(uris)


@pytest.fixture
def app(tmp_path):
    db = tmp_path / "c.db"
    conn = open_db(db)
    for i in (1, 2, 3):
        add_track(conn, file=f"p{i}.mp3", valence=0.9, arousal=0.9, model_type="reg",
                  artist="Band", spotify_id=f"sp{i}", spotify_uri=f"spotify:track:sp{i}",
                  match_status="matched")
    add_track(conn, file="c1.mp3", valence=0.9, arousal=0.9, model_type="reg", artist="Other",
              spotify_id="sp9", spotify_uri="spotify:track:sp9", match_status="matched")
    add_track(conn, file="m.mp3", valence=0.1, arousal=0.1, model_type="reg", artist="Sad",
              spotify_id="sp8", spotify_uri="spotify:track:sp8", match_status="matched")
    conn.close()
    fake = FakeSpotify()
    server = make_server(db_path=db, spotify_factory=lambda: fake, port=0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server, fake
    server.shutdown()
    server.server_close()


def post(server, path, body, token=True):
    headers = {"Content-Type": "application/json"}
    if token:
        headers["X-Moodr-Token"] = server.token
    c = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=10)
    c.request("POST", path, body=json.dumps(body), headers=headers)
    r = c.getresponse()
    data = json.loads(r.read() or b"{}")
    c.close()
    return r.status, data


def test_suggest_previews_without_creating_anything(app):
    server, fake = app
    status, out = post(server, "/api/suggest", {"playlist_id": "pl1"})
    assert status == 200 and [p["file"] for p in out["picks"]] == ["c1.mp3"]
    assert out["playlist_name"] == "Road trip" and not fake.made


def test_create_writes_the_playlist_once_even_if_run_twice(app):
    server, fake = app
    status, out = post(server, "/api/suggest/create", {"playlist_id": "pl1"})
    assert status == 200 and out["created"]["added"] == 1
    assert fake.items == {"id-Moodr picks: Road trip": ["spotify:track:sp9"]}
    status, out = post(server, "/api/suggest/create", {"playlist_id": "pl1"})
    assert out["created"]["added"] == 0 and len(fake.made) == 1


def test_unknown_or_malformed_playlist_ids_are_rejected(app):
    server, _ = app
    assert post(server, "/api/suggest", {"playlist_id": "../me"})[0] == 400
    assert post(server, "/api/suggest", {"playlist_id": "nope"})[0] == 400


def test_suggest_routes_need_the_token(app):
    server, _ = app
    assert post(server, "/api/suggest", {"playlist_id": "pl1"}, token=False)[0] == 403
    assert post(server, "/api/suggest/create", {"playlist_id": "pl1"}, token=False)[0] == 403


def test_page_has_the_button(app):
    server, _ = app
    c = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=10)
    c.request("GET", "/")
    page = c.getresponse().read()
    c.close()
    assert b"Find similar songs" in page and b"Create playlist" in page
