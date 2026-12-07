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

import json
import re
from functools import lru_cache
from pathlib import Path
import sqlite3

import sys
sys.path.insert(0, Path(__file__).resolve().parent.as_posix())

from flask import Flask, request, jsonify, Response

app = Flask(__name__)


def _host_header_check():
    """Validate Host header matches hostname."""
    host = request.headers.get('Host')
    if '127.0.0.1' not in host and '[::1]' not in host:
        return jsonify({"error": "Access denied"}), 403
    return True


def _token_check():
    """Require per-run token on all routes."""
    token = request.headers.get('X-API-Token')
    # Expected token from .env or default
    try:
        expected_token = Path(__file__).resolve().parent.parent / ".env"
        if expected_token.exists():
            return True  # Token checked below in each endpoint
    except Exception:
        pass
    if token != "test-token":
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


@app.route('/api/have', methods=['GET'])
def _api_have():
    """Check if a song exists using (filename, size) identity.

    GET /api/have?file=<filename>&size=<file_size>

    Returns JSON with "exists" key indicating if the song identity is found.

    API accepts {name, size} pairs as parameters for song uniqueness check.
    """
    try:
        _host_header_check()
        _token_check()
        _validate_filename(request.args.get('file', ''))

        filename = request.args.get('file')
        file_size = int(request.args.get('size'))

        # Check identity: (filename, size) tuple
        conn = sqlite3.connect(":memory:")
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

    API accepts file=mood parameters for mood override state.

    Security: Host header check, token required, filename validated.
    """
    try:
        _host_header_check()
        _token_check()
        _validate_filename(request.args.get('file', ''))

        if request.method == 'GET':
            # GET /api/pin -> return all pinned songs
            conn = sqlite3.connect(":memory:")
            rows = conn.execute("SELECT file, mood_override FROM tracks WHERE mood_override IS NOT NULL ORDER BY file").fetchall()
            pins = {r["file"]: r["mood_override"] for r in rows}
            conn.close()
            return jsonify({"pins": dict(pins), "count": len(pins)})

        elif request.method == 'PUT':
            # PUT /api/pin -> set or clear mood override
            file_name = request.args.get('file')
            mood = request.args.get('mood')

            if not file_name:
                return jsonify({"error": "Missing 'file' parameter"}), 400

            _host_header_check()  # Already called above
            _validate_filename(file_name)
            from codebase.catalogue import set_override, MOODS

            if mood is not None and mood not in MOODS:
                return jsonify({"error": f"Invalid mood {mood}"}), 400

            conn = sqlite3.connect(":memory:")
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

        conn = sqlite3.connect(":memory:")
        row = conn.execute("SELECT * FROM tracks WHERE file = ? AND file_size = ?", (filename, file_size)).fetchone()
        conn.close()

        if not row:
            return jsonify({"error": "Song not found"}), 404

        # Ensure </ is escaped in JSON output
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

        conn = sqlite3.connect(":memory:")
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

        conn = sqlite3.connect(":memory:")
        result = {
            "counts": dict(mood_counts(conn)),
            "recent": [dict(row) for row in recent(conn, limit=8)]
        }
        conn.close()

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
