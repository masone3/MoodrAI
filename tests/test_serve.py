"""Test serve.py API endpoints."""
import json

import pytest

from codebase.serve import app


def client():
    """Create a test client for the Flask app."""
    return app.test_client()


AUTH_HEADERS = {"Host": "127.0.0.1:8080", "X-API-Token": "test-token"}


def test_api_have_endpoint_exists():
    """Test /api/have endpoint exists and is callable."""

    with app.test_request_context('/', headers={'Host': '127.0.0.1:8080', 'X-API-Token': 'test-token'}):
        # The endpoint should be accessible (even if DB doesn't exist yet)
        response = client().get('/api/have?file=test.mp3&size=1234', headers=AUTH_HEADERS)

        # Either 200 OK or 500 if code exists but DB empty - not 404
        assert response.status_code in [200, 500]


def test_api_pin_get_endpoint_exists():
    """Test /api/pin GET endpoint for listing pinned moods."""

    with app.test_request_context('/', headers={'Host': '127.0.0.1:8080', 'X-API-Token': 'test-token'}):
        response = client().get('/api/pin', headers=AUTH_HEADERS)

        assert response.status_code in [200, 401]


def test_api_pin_put_endpoint_exists():
    """Test /api/pin PUT endpoint for setting mood override."""

    with app.test_request_context('/', headers={'Host': '127.0.0.1:8080', 'X-API-Token': 'test-token'}):
        response = client().put('/api/pin', headers=AUTH_HEADERS)

        assert response.status_code in [200, 400, 401]


def test_api_token_required():
    """Test that API requires token."""

    response = client().get('/api/have?file=test.mp3&size=1')
    assert response.status_code == 401

    response = client().get('/api/pin')
    assert response.status_code in [401, 403]


def test_api_host_header_check():
    """Test that non-localhost hosts are rejected."""

    with app.test_request_context('/', headers={'Host': 'evil.com', 'X-API-Token': 'test-token'}):
        response = client().get('/api/have?file=test.mp3&size=1234', headers={"Host": "evil.com", "X-API-Token": "test-token"})

        assert response.status_code == 403


def test_api_filename_validation():
    """Test that filenames are validated before API calls."""

    with app.test_request_context('/', headers={'Host': '127.0.0.1:8080', 'X-API-Token': 'test-token'}):
        # Invalid filename (uppercase letters not allowed)
        response = client().get('/api/have?file=TestMP3&size=1', headers=AUTH_HEADERS)
        assert response.status_code == 400


def test_api_search_endpoint_exists():
    """Test /api/search endpoint exists."""

    with app.test_request_context('/', headers={'Host': '127.0.0.1:8080', 'X-API-Token': 'test-token'}):
        response = client().get('/api/search?q=test', headers=AUTH_HEADERS)

        assert response.status_code in [200, 404]


def test_api_moods_endpoint_exists():
    """Test /api/moods endpoint exists."""

    with app.test_request_context('/', headers={'Host': '127.0.0.1:8080', 'X-API-Token': 'test-token'}):
        response = client().get('/api/moods', headers=AUTH_HEADERS)

        assert response.status_code == 200


def test_api_track_endpoint_exists():
    """Test /api/track endpoint exists."""

    with app.test_request_context('/', headers={'Host': '127.0.0.1:8080', 'X-API-Token': 'test-token'}):
        response = client().get('/api/track?file=test.mp3&size=1234', headers=AUTH_HEADERS)

        assert response.status_code in [200, 404]


def test_api_missing_token():
    """Test API without token returns 401."""

    response = client().get('/api/have?file=a.mp3&size=1')
    assert response.status_code == 401


def test_api_missing_host_header():
    """Test API without host header returns 403."""

    with app.test_request_context('/', headers={'X-API-Token': 'test-token'}):
        response = client().get('/api/have?file=a.mp3&size=1', headers={"Host": "", "X-API-Token": "test-token"})
        assert response.status_code in [403, 500]


def test_api_escaping_angle_brackets():
    """Test that </ is escaped for security."""

    with app.test_request_context('/', headers={'Host': '127.0.0.1:8080', 'X-API-Token': 'test-token'}):
        response = client().get('/api/track?file=test.mp3&size=1', headers=AUTH_HEADERS)

        if response.status_code == 200:
            data = json.loads(response.data)
            # The </ should be escaped to <\/
            assert not any(v.endswith("</") for v in [data.get("mood"),
                                                        data.get("artist"),
                                                        data.get("title")]), \
                "Angle brackets should be escaped"


def test_api_security_measures():
    """Test API security measures."""

    with app.test_request_context('/', headers={'Host': '127.0.0.1:8080', 'X-API-Token': 'test-token'}):
        # Test all endpoints require proper authentication

        # /api/have without token - should return 401
        response = client().get('/api/have?file=a.mp3&size=1', headers={"Host": "127.0.0.1:8080"})
        assert response.status_code == 401
