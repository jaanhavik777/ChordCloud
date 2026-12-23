from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit

import pytest

from spotify import LoginAttempts, SpotifyConfig, SpotifyError, SpotifySession


def test_callback_is_single_use_and_requires_a_pending_state():
    attempts = LoginAttempts()
    first = attempts.begin()
    second = attempts.begin()
    assert not attempts.complete("unknown", "code", False)
    assert not attempts.complete(first, "two words", False)
    assert attempts.complete(first, "code", False)
    assert not attempts.complete(first, "replacement", False)
    assert attempts.take(second) is None
    assert attempts.take(first) == ("code", False)
    with pytest.raises(SpotifyError):
        attempts.take(first)


def test_save_uses_authenticated_account_and_private_playlist_endpoints():
    config = SpotifyConfig("client", "http://127.0.0.1:8501/")
    playlist_id = "a" * 22
    track_id = "b" * 22
    with patch("spotify.spotify_request") as request:
        request.side_effect = [
            {"access_token": "access", "refresh_token": "refresh", "expires_in": 3600},
            {"id": playlist_id},
            {"snapshot_id": "snapshot"},
        ]
        session = SpotifySession.exchange(config, code="code", verifier="a" * 43)
        assert session.refreshed(config) is session
        assert session.create_playlist("ChordCloud") == playlist_id
        session.set_tracks(playlist_id, (track_id,))

    token, create, populate = request.call_args_list
    assert token.args == ("POST", "https://accounts.spotify.com/api/token")
    assert token.kwargs["data"] == {
        "client_id": "client", "grant_type": "authorization_code", "code": "code",
        "redirect_uri": config.redirect_uri, "code_verifier": "a" * 43,
    }
    assert create.args == ("POST", "https://api.spotify.com/v1/me/playlists")
    assert create.kwargs["json"] == {"name": "ChordCloud", "public": False}
    assert populate.args == ("PUT", f"https://api.spotify.com/v1/playlists/{playlist_id}/items")
    assert populate.kwargs["json"] == {"uris": [f"spotify:track:{track_id}"]}


def test_authorization_uses_s256_and_never_sends_verifier_to_browser():
    config = SpotifyConfig("client", "http://127.0.0.1:8501/")
    verifier = "dBjftJeZ4CVP-mB92K27uhbUJU1p1r_wW1gFWFOEjXk"
    query = parse_qs(urlsplit(config.authorize_url("state", verifier)).query)
    assert query["code_challenge_method"] == ["S256"]
    assert query["code_challenge"] == ["E9Melhoa2OwvFrEMTJguCHaoeK1t8URWbuGJSstw-cM"]
    assert verifier not in config.authorize_url("state", verifier)


@pytest.mark.parametrize("uri", ["http://example.test/", "https://user@example.test/", "https://example.test/#fragment"])
def test_unsafe_redirect_configuration_is_rejected(uri):
    with pytest.raises(SpotifyError):
        SpotifyConfig.from_settings({"SPOTIPY_CLIENT_ID": "client", "SPOTIPY_REDIRECT_URI": uri})


def test_refresh_token_is_retained_and_hidden_from_representations():
    config = SpotifyConfig("client", "https://example.test/")
    expired = SpotifySession("old-access", "old-refresh", 0)
    with patch("spotify.spotify_request", return_value={"access_token": "new-access", "expires_in": 3600}) as request:
        refreshed = expired.refreshed(config)
    assert refreshed.refresh_token == "old-refresh"
    assert "new-access" not in repr(refreshed) and "old-refresh" not in repr(refreshed)
    assert request.call_args.kwargs["data"] == {
        "client_id": "client", "grant_type": "refresh_token", "refresh_token": "old-refresh",
    }
