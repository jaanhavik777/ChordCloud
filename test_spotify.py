from unittest.mock import patch

import pytest

from spotify import LoginAttempts, SpotifyConfig, SpotifyError, SpotifySession


def test_callback_is_single_use_and_requires_a_pending_state():
    attempts = LoginAttempts()
    first = attempts.begin()
    second = attempts.begin()
    assert not attempts.complete("unknown", "code", False)
    assert attempts.complete(first, "code", False)
    assert not attempts.complete(first, "replacement", False)
    assert attempts.take(second) is None
    assert attempts.take(first) == ("code", False)
    with pytest.raises(SpotifyError):
        attempts.take(first)


def test_save_uses_authenticated_account_and_private_playlist_endpoints():
    config = SpotifyConfig("client", "secret", "http://127.0.0.1:8501/")
    playlist_id = "a" * 22
    track_id = "b" * 22
    with patch("spotify.spotify_request") as request:
        request.side_effect = [
            {"access_token": "access", "refresh_token": "refresh", "expires_in": 3600},
            {"id": playlist_id},
            {"snapshot_id": "snapshot"},
        ]
        session = SpotifySession.exchange(
            config, grant_type="authorization_code", code="code", redirect_uri=config.redirect_uri
        )
        assert session.refreshed(config) is session
        assert session.create_playlist("ChordCloud") == playlist_id
        session.set_tracks(playlist_id, (track_id,))

    token, create, populate = request.call_args_list
    assert token.args == ("POST", "https://accounts.spotify.com/api/token")
    assert create.args == ("POST", "https://api.spotify.com/v1/me/playlists")
    assert create.kwargs["json"] == {"name": "ChordCloud", "public": False}
    assert populate.args == ("PUT", f"https://api.spotify.com/v1/playlists/{playlist_id}/items")
    assert populate.kwargs["json"] == {"uris": [f"spotify:track:{track_id}"]}
