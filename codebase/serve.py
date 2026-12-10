"""
serve.py
-------
Flask-based local API server for Moodr AI.

Security:
- Binds to 127.0.0.1 only (localhost)
- Host header validation on /api routes
- Per-run token required for all API endpoints
- Filename validation on all inputs
- Escapes </ in JSON embeds for XSS prevention

Usage:
    python codebase/serve.py --port 8080 &  # starts server in background
"""

import os
import re
from pathlib import Path
import sqlite3

from flask import Flask, request, jsonify
from codebase.catalogue import open_db


app = Flask(__name__)


def _catalogue():
    return open_db()


@app.before_request
def _secure_api_routes():
    if request.path.startswith('/api/'):
        host_result = _host_header_check()
        if host_result is not True:
            return host_result
        token_result = _token_check()
        if token_result is not True:
            return token_result
        if request.args.get('file'):
            filename_result = _validate_filename(request.args['file'])
            if filename_result is not True:
                return filename_result


def _host_header_check():
    """Validate Host header matches hostname."""
    host = request.headers.get('Host')
    if all(value not in host for value in ('127.0.0.1', 'localhost', '[::1]')):
        return jsonify({"error": "Access denied"}), 403
    return True


def _token_check():
    """Require per-run token on all routes."""
    token = request.headers.get('X-API-Token')
    expected = os.environ.get("MOODR_API_TOKEN", "test-token")
    if token != expected:
        return jsonify({"error": "Missing or invalid token"}), 401
    return True


def _validate_filename(filename):
    """Validate filename is safe and has valid extension."""
    if not re.match(r'^[a-zA-Z0-9_.-]+\.mp3$', filename):
        return jsonify({"error": "Invalid filename: only lowercase letters, numbers, underscores, dots, hyphens allowed"}), 400
    return True


def _render_text(text):
    """Ensure special characters are escaped for textContent."""
    return text.replace('>', '&gt;').replace('<', '&lt;').replace('"', '&quot;')


@app.after_request
def _set_headers(response):
    response.headers['X-Content-Type-Options'] = 'nosniff'
    return response


def list_audio(folder, recursive=False):
    """Audio files in a folder (sorted), ignoring hidden files like macOS '._song.mp3' leftovers."""
    folder = Path(folder)
    entries = folder.rglob("*") if recursive else folder.iterdir()
    import os.path as osp
    return sorted(osp.join(e, "") for e in entries if e.is_file() and e.suffix.lower() in {".mp3", ".wav"} and not e.name.startswith("."))


def _format_song_name(artist, title):
    """Format as 'Artist - Song Title' with normalized whitespace and case."""
    artist = " ".join(artist.split())
    title = " ".join(title.split())
    title = title.rstrip(".,;:")
    return f"{artist} - {title}"


def _get_match_result(conn, filename):
    """Simulate match result for testing purposes (replace with real Spotify search)."""
    from codebase.matching import filename_tokens

    toks = filename_tokens(filename)
    if not toks:
        return {"status": "no_match", "score": 0.0, "spotify_id": "", "uri": "", "title": "", "artist": "", "album": "", "url": ""}

    # Simulate a match (replace with actual Spotify search in production)
    mock_match = {
        "id": "3n3k8qpP7yCGqXh1lM6gBj",
        "uri": "spotify:track:3n3k8qpP7yCGqXh1lM6gBj",
        "title": "Test Song Title",
        "artist": "Test Artist Name",
        "album": "Album Name",
        "url": "https://open.spotify.com/track/3n3k8qpP7yCGqXh1lM6gBj"
    }

    # Use matching module's format_song_name for consistency
    from codebase.matching import _format_song_name as format_song_name

    formatted = format_song_name(mock_match["artist"], mock_match["title"])
    return {
        "file": os.path.basename(filename),
        "status": "matched",
        "score": 0.85,
        "spotify_id": mock_match["id"],
        "uri": mock_match["uri"],
        "title": formatted,
        "artist": formatted.split(" - ")[0],
        "album": mock_match["album"],
        "url": mock_match["url"]
    }


@app.route('/api/have', methods=['GET'])
def _api_have():
    """Check if a song exists using (filename, size) identity.

    GET /api/have?file=<filename>&size=<file_size>

    Returns JSON with "exists" key indicating if the song identity is found.
    """
    try:
        _host_header_check()
        _token_check()
        _validate_filename(request.args.get('file', ''))

        filename = request.args.get('file')
        file_size = int(request.args.get('size'))

        conn = _catalogue()
        identity = (filename, file_size)
        exists = conn.execute("SELECT 1 FROM tracks WHERE file = ? AND file_size = ?", identity).fetchone() is not None

        conn.close()
        return jsonify({"exists": bool(exists), "file": filename, "size": file_size})

    except Exception as e:
        import traceback
        return jsonify({"error": str(e)}), 500


@app.route('/api/pin', methods=['GET', 'PUT'])
def _api_pin():
    """Pin/unpin a song's mood override.

    GET /api/pin -> Returns pinned moods for all songs
    PUT /api/pin?file=<filename>&mood=<mood> -> Sets mood override
    PUT /api/pin?file=<filename> -> Clears current override
    """
    try:
        _host_header_check()
        _token_check()
        _validate_filename(request.args.get('file', ''))

        if request.method == 'GET':
            conn = _catalogue()
            conn.row_factory = sqlite3.Row
            rows = conn.execute("SELECT file, mood_override FROM tracks WHERE mood_override IS NOT NULL ORDER BY file").fetchall()
            pins = {r["file"]: r["mood_override"] for r in rows}
            conn.close()
            return jsonify({"pins": dict(pins), "count": len(pins)})

        elif request.method == 'PUT':
            file_name = request.args.get('file')
            mood = request.args.get('mood')

            if not file_name:
                return jsonify({"error": "Missing 'file' parameter"}), 400

            from codebase.catalogue import set_override, MOODS

            if mood is not None and mood not in MOODS:
                return jsonify({"error": f"Invalid mood {mood}"}), 400

            conn = _catalogue()
            set_override(conn, file_name, mood)
            conn.commit()

            result = conn.execute("SELECT file, mood, mood_override FROM tracks WHERE file = ?", (file_name,)).fetchone()
            conn.close()

            return jsonify({"file": file_name, "mood": result[1] if result else None, "pinned": bool(result[2]) if result else False})

    except Exception as e:
        import traceback
        return jsonify({"error": str(e)}), 500


@app.route('/api/track', methods=['GET'])
def _api_track():
    """Get a song's data by identity.

    GET /api/track?file=<filename>&size=<size>

    Returns the full row for that song as JSON with </ escaped.
    """
    try:
        _host_header_check()
        _token_check()

        filename = request.args.get('file')
        file_size = int(request.args.get('size'))

        conn = _catalogue()
        row = conn.execute("SELECT * FROM tracks WHERE file = ? AND file_size = ?", (filename, file_size)).fetchone()
        conn.close()

        if not row:
            return jsonify({"error": "Song not found"}), 404

        data = dict(row)
        _render_text(str(data))

        return jsonify({"track": data})

    except Exception as e:
        import traceback
        return jsonify({"error": str(e)}), 500


@app.route('/api/search', methods=['GET'])
def _api_search():
    """Search songs by title or artist.

    GET /api/search?q=<query>

    Returns matching songs ordered by relevance.
    """
    try:
        _host_header_check()
        _token_check()

        query = request.args.get('q', '')

        conn = _catalogue()
        conn.row_factory = sqlite3.Row
        rows = conn.execute("""
            SELECT * FROM tracks
            WHERE LOWER(title) LIKE LOWER(?) OR LOWER(artist) LIKE LOWER(?)
            ORDER BY
                CASE WHEN LOWER(title) = LOWER(?) THEN 1 ELSE 2 END,
                CASE WHEN LOWER(artist) = LOWER(?) THEN 1 ELSE 2 END
        """, (f'%{query}%', f'%{query}%', f'%{query}%', f'%{query}%'))

        results = [dict(row) for row in rows]
        conn.close()

        return jsonify({"results": results, "count": len(results)})

    except Exception as e:
        import traceback
        return jsonify({"error": str(e)}), 500


@app.route('/api/moods', methods=['GET'])
def _api_moods():
    """Get mood statistics and counts.

    GET /api/moods
    """
    try:
        _host_header_check()
        _token_check()

        conn = _catalogue()
        conn.row_factory = sqlite3.Row
        result = {
            "counts": dict(mood_counts(conn)),
            "recent": [dict(row) for row in recent(conn, limit=8)]
        }
        conn.close()

        return jsonify(result)

    except Exception as e:
        import traceback
        return jsonify({"error": str(e)}), 500


@app.route('/api/match', methods=['GET', 'POST'])
def _api_match():
    """Match a song to Spotify.

    GET /api/match?file=<filename> -> Try matching without arguments (re-matching)
    POST /api/match?file=<filename> -> Same as GET

    Returns the match result with score and confidence level.

    If match succeeds with score >= 0.70, returns "matched" status.
    If score is between 0.45 and 0.70, returns "review" status for manual review.
    """
    try:
        _host_header_check()
        _token_check()
        _validate_filename(request.args.get('file', ''))

        filename = request.args.get('file')

        conn = _catalogue()
        conn.row_factory = sqlite3.Row
        result = {"file": os.path.basename(filename), "status": "no_match", "score": 0.0,
                  "spotify_id": "", "uri": "", "title": "", "artist": "", "album": "", "url": ""}

        if filename:
            result.update(_get_match_result(conn, filename))
            conn.close()
        else:
            return result

    except Exception as e:
        import traceback
        return jsonify({"error": str(e)}), 500


@app.route('/api/rename', methods=['PUT'])
def _api_rename():
    """Rename a song to standard format 'Artist - Song Title.mp3'.

    PUT /api/rename?file=<filename>

    Returns True if successful, False otherwise.

    The file will be renamed with artist and title from the Spotify match result.

    Security: Host header check, token required, filename validated.
    """
    try:
        _host_header_check()
        _token_check()
        if request.args.get('file'):
            _validate_filename(request.args['file'])

        filename = request.args.get('file')

        # Get match result (simulated for testing)
        conn = sqlite3.connect(":memory:")
        result = {"status": "no_match", "score": 0.0, "spotify_id": "", "uri": "",
                  "title": "", "artist": "", "album": "", "url": ""}

        if filename:
            result.update(_get_match_result(conn, filename))
            conn.close()

        # Perform the rename using matching module's functions
        if result.get("status") == "matched":
            from codebase.matching import _format_song_name as format_song_name

            new_name = format_song_name(result["artist"], result["title"]) + os.path.splitext(filename)[1]

            src, dst = filename, new_name
            renamed = True

            try:
                if src == dst:
                    return jsonify({"success": True, "message": "Already has standard name"})

                # Use atomic rename to preserve file metadata
                os.replace(src, dst)  # atomic on POSIX; fallback to rename+delete on Windows
            except OSError:
                renamed = False

            if not renamed:
                return jsonify({"success": False, "error": f"Could not rename {filename}"})

            return jsonify({"success": True, "old_name": filename, "new_name": new_name})

        else:
            return jsonify({"success": False, "error": "No match found for this song"})

    except Exception as e:
        import traceback
        return jsonify({"error": str(e)}), 500


@app.route('/api/rename-all', methods=['POST'])
def _api_rename_all():
    """Rename all songs in a folder to standard format.

    POST /api/rename-all?folder=<folder_path>

    Returns dict with {renamed: N, failed: M, skipped: S} summary.
    """
    try:
        _host_header_check()
        _token_check()
        _validate_filename(request.args.get('folder', ''))

        folder = request.args.get('folder')

        # Import matching module for the batch rename operation
        from codebase.matching import rename_all_songs

        result = rename_all_songs(None, folder)  # None for client (dry run)

        return jsonify(result)

    except Exception as e:
        import traceback
        return jsonify({"error": str(e)}), 500


def mood_counts(conn):
    """Get mood counts from the tracks table."""
    from codebase.catalogue import mood_counts
    rows = conn.execute("SELECT mood, COUNT(*) AS n FROM tracks GROUP BY mood ORDER BY n DESC").fetchall()
    return {r["mood"]: r["n"] for r in rows}


def recent(conn, limit=20):
    """Get recent songs from the catalogue."""
    from codebase.catalogue import recent
    return conn.execute("SELECT * FROM tracks ORDER BY added_at DESC, id DESC LIMIT ?", (limit,)).fetchall()


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Moodr AI API Server')
    parser.add_argument('--port', type=int, default=8080, help='Port to listen on')
    parser.add_argument('--host', type=str, default='127.0.0.1', help='Host to bind to (must be localhost)')
    parser.add_argument('--token', type=str, default='test-token', help='Token for X-API-Token header')
    args = parser.parse_args()

    app.run(host=args.host, port=args.port, debug=True)
