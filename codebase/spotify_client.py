"""
spotify_client.py
-----------------
Thin wrapper over the Spotify Web API: login, an HTTP helper that survives
rate limits, track search, and playlist reading and writing. Plain `requests`
is used because the February 2026 API changes renamed endpoints that some
helper libraries still call.
"""
import os
import time

import requests
from dotenv import load_dotenv
from spotipy.oauth2 import SpotifyPKCE

load_dotenv()

API = "https://api.spotify.com/v1"
SCOPES = "playlist-modify-private playlist-read-private"


class SpotifyClient:
    def __init__(self):
        self._auth = SpotifyPKCE(
            client_id=os.environ["SPOTIFY_CLIENT_ID"],
            redirect_uri=os.environ["SPOTIFY_REDIRECT_URI"],
            scope=SCOPES,
            cache_path=".spotify_cache",
        )

    def _headers(self):
        token = self._auth.get_access_token()  # refreshes automatically when expired
        token = token["access_token"] if isinstance(token, dict) else token
        return {"Authorization": f"Bearer {token}"}

    def request(self, method, path, **kwargs):
        """Send one request, waiting and retrying if Spotify says we're going too fast."""
        for _ in range(4):
            resp = requests.request(method, f"{API}{path}", headers=self._headers(),
                                    timeout=20, **kwargs)
            if resp.status_code != 429:
                return resp
            time.sleep(int(resp.headers.get("Retry-After", "2")) + 1)
        return resp

    def search_tracks(self, query, limit=5):
        resp = self.request("GET", "/search",
                            params={"q": query, "type": "track", "limit": limit})
        resp.raise_for_status()
        items = resp.json().get("tracks", {}).get("items", [])
        return [
            {
                "id": t["id"],
                "uri": t["uri"],
                "title": t["name"],
                "artist": ", ".join(a["name"] for a in t["artists"]),
                "url": t.get("external_urls", {}).get("spotify", ""),
                "album": (t.get("album") or {}).get("name", ""),
            }
            for t in items if t
        ]

    def get_track(self, track_id):
        """One track by Spotify id, in the same shape as search results; None if unavailable."""
        resp = self.request("GET", f"/tracks/{track_id}")
        if not resp.ok:
            return None
        t = resp.json()
        return {
            "id": t.get("id", ""), "uri": t.get("uri", ""), "title": t.get("name", ""),
            "artist": ", ".join(a["name"] for a in t.get("artists", [])),
            "album": (t.get("album") or {}).get("name", ""),
            "url": t.get("external_urls", {}).get("spotify", ""),
        }

    def my_playlists(self):
        """Every playlist in your library (paged, 50 at a time)."""
        found, offset = [], 0
        while True:
            resp = self.request("GET", "/me/playlists", params={"limit": 50, "offset": offset})
            resp.raise_for_status()
            batch = resp.json().get("items", [])
            found += [p for p in batch if p]
            if len(batch) < 50:
                return found
            offset += 50

    def playlist_tracks(self, playlist_id):
        """Every track in a playlist as dicts with id, uri, title, artist and url."""
        found, offset = [], 0
        while True:
            resp = self.request("GET", f"/playlists/{playlist_id}/items",
                                params={"limit": 50, "offset": offset})
            resp.raise_for_status()
            batch = resp.json().get("items", [])
            for entry in batch:
                # February 2026 renamed the nested "track" object to "item"; accept either
                t = (entry or {}).get("item") or (entry or {}).get("track")
                if t and t.get("id"):  # skips deleted tracks and local files
                    found.append({
                        "id": t["id"], "uri": t.get("uri", ""), "title": t.get("name", ""),
                        "artist": ", ".join(a["name"] for a in t.get("artists", [])),
                        "url": t.get("external_urls", {}).get("spotify", ""),
                    })
            if len(batch) < 50:
                return found
            offset += 50

    def create_playlist(self, name, description=""):
        resp = self.request("POST", "/me/playlists",
                            json={"name": name, "public": False, "description": description})
        resp.raise_for_status()
        return resp.json()["id"]

    def add_items(self, playlist_id, uris):
        for i in range(0, len(uris), 100):  # Spotify accepts at most 100 per request
            resp = self.request("POST", f"/playlists/{playlist_id}/items",
                                json={"uris": uris[i:i + 100]})
            resp.raise_for_status()

    def remove_items(self, playlist_id, uris):
        ok = True
        for i in range(0, len(uris), 100):
            resp = self.request("DELETE", f"/playlists/{playlist_id}/items",
                                json={"items": [{"uri": u} for u in uris[i:i + 100]]})
            ok = ok and resp.ok
        return ok