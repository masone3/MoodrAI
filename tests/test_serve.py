import http.client
import json
import threading

import pytest

from codebase.serve import make_server


class FakeSpotify:
    def my_playlists(self):
        return [
            {
                "id": "playlist123",
                "name": "Test Playlist",
                "tracks": {"total": 5},
            }
        ]


@pytest.fixture
def server(tmp_path):
    db_path = tmp_path / "test_catalogue.db"

    app = make_server(
        db_path=str(db_path),
        spotify_factory=FakeSpotify,
        port=0,
    )

    thread = threading.Thread(target=app.serve_forever, daemon=True)
    thread.start()

    yield app

    app.shutdown()
    thread.join(timeout=5)
    app.server_close()


def request(server, method, path, body=None, token=True, host="127.0.0.1"):
    connection = http.client.HTTPConnection(
        "127.0.0.1",
        server.server_address[1],
        timeout=5,
    )

    headers = {"Host": host}

    if token:
        headers["X-Moodr-Token"] = server.token

    payload = None

    if body is not None:
        payload = json.dumps(body)
        headers["Content-Type"] = "application/json"

    connection.request(method, path, body=payload, headers=headers)
    response = connection.getresponse()

    data = response.read()
    status = response.status
    connection.close()

    return status, data


def test_api_playlists_endpoint(server):
    status, data = request(server, "GET", "/api/playlists")

    assert status == 200
    playlists = json.loads(data)
    assert playlists[0]["id"] == "playlist123"
    assert playlists[0]["name"] == "Test Playlist"


def test_api_have_endpoint(server):
    status, data = request(
        server,
        "POST",
        "/api/have",
        {"names": []},
    )

    assert status == 200
    assert json.loads(data) == {"have": []}


def test_api_pin_requires_valid_song(server):
    status, data = request(
        server,
        "POST",
        "/api/pin",
        {"file": "missing.mp3", "mood": "euphoric"},
    )

    assert status == 400
    assert "error" in json.loads(data)


def test_api_classify_rejects_invalid_playlist_id(server):
    status, data = request(
        server,
        "POST",
        "/api/classify",
        {"playlist_id": "../invalid"},
    )

    assert status == 400
    assert "error" in json.loads(data)


def test_api_missing_token_is_rejected(server):
    status, _ = request(
        server,
        "POST",
        "/api/have",
        {"names": []},
        token=False,
    )

    assert status == 403


def test_api_wrong_token_is_rejected(server):
    connection = http.client.HTTPConnection(
        "127.0.0.1",
        server.server_address[1],
        timeout=5,
    )
    connection.request(
        "POST",
        "/api/have",
        body=json.dumps({"names": []}),
        headers={
            "Host": "127.0.0.1",
            "X-Moodr-Token": "incorrect-token",
            "Content-Type": "application/json",
        },
    )

    response = connection.getresponse()
    response.read()
    connection.close()

    assert response.status == 403


def test_api_rejects_non_local_host(server):
    status, _ = request(
        server,
        "POST",
        "/api/have",
        {"names": []},
        host="evil.example",
    )

    assert status == 403


def test_api_unknown_endpoint_returns_404(server):
    status, _ = request(server, "GET", "/api/does-not-exist")

    assert status == 404


def test_api_pin_get_is_not_implemented(server):
    status, _ = request(server, "GET", "/api/pin")

    assert status == 404


def test_api_moods_get_is_not_implemented(server):
    status, _ = request(server, "GET", "/api/moods")

    assert status == 404


def test_api_search_get_is_not_implemented(server):
    status, _ = request(server, "GET", "/api/search?q=test")

    assert status == 404


def test_api_upload_rejects_invalid_filename(server):
    status, data = request(
        server,
        "POST",
        "/api/upload?name=../bad.mp3",
    )

    assert status == 400
    assert "error" in json.loads(data)


def test_api_have_rejects_invalid_body(server):
    status, data = request(
        server,
        "POST",
        "/api/have",
        {"names": "not-a-list"},
    )

    assert status == 400
    assert "error" in json.loads(data)