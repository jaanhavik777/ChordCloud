"""Spotify authorization and private playlist operations."""

from dataclasses import dataclass
import re
from secrets import token_urlsafe
from threading import Lock
from time import monotonic
from urllib.parse import urlencode

import requests


ACCOUNTS = "https://accounts.spotify.com"
API = "https://api.spotify.com/v1"
SCOPE = "playlist-modify-private"


class SpotifyError(RuntimeError):
    pass


@dataclass(frozen=True)
class SpotifyConfig:
    client_id: str
    client_secret: str
    redirect_uri: str

    @classmethod
    def from_settings(cls, settings):
        values = tuple(
            str(settings.get(name) or "").strip()
            for name in ("SPOTIPY_CLIENT_ID", "SPOTIPY_CLIENT_SECRET", "SPOTIPY_REDIRECT_URI")
        )
        return cls(*values) if all(values) else None

    def authorize_url(self, state: str) -> str:
        return f"{ACCOUNTS}/authorize?" + urlencode({
            "client_id": self.client_id,
            "response_type": "code",
            "redirect_uri": self.redirect_uri,
            "scope": SCOPE,
            "state": state,
            "show_dialog": "true",
        })


class LoginAttempts:
    """Transfer the callback from its tab to the initiating Streamlit session."""

    def __init__(self):
        self._attempts = {}
        self._lock = Lock()

    def begin(self) -> str:
        with self._lock:
            now = monotonic()
            self._attempts = {
                state: entry for state, entry in self._attempts.items() if entry[0] > now
            }
            if len(self._attempts) >= 1024:
                raise SpotifyError("Too many pending sign-ins. Please try again in a few minutes.")
            state = token_urlsafe(32)
            self._attempts[state] = (now + 600, None)
            return state

    def complete(self, state: str, code: str, denied: bool) -> bool:
        with self._lock:
            entry = self._attempts.get(state)
            if not entry or entry[0] <= monotonic() or entry[1] is not None:
                return False
            self._attempts[state] = (entry[0], (code, denied))
            return True

    def take(self, state: str):
        with self._lock:
            entry = self._attempts.get(state)
            if not entry or entry[0] <= monotonic():
                self._attempts.pop(state, None)
                raise SpotifyError("This sign-in has expired. Start a new Spotify connection.")
            if entry[1] is None:
                return None
            return self._attempts.pop(state)[1]

    def cancel(self, state: str) -> None:
        with self._lock:
            self._attempts.pop(state, None)


def spotify_request(method: str, url: str, **options) -> dict:
    try:
        response = requests.request(method, url, timeout=10, allow_redirects=False, **options)
        if response.status_code == 403:
            raise SpotifyError("Spotify denied access. In Development Mode, this account must be on the app’s allowlist.")
        if response.status_code == 429:
            raise SpotifyError("Spotify’s request limit was reached. Please try again later.")
        if response.status_code == 401:
            raise SpotifyError("Spotify rejected the session or app credentials. Reconnect and try again.")
        if not 200 <= response.status_code < 300:
            raise SpotifyError("Spotify couldn’t complete that request. Please try again.")
        return response.json()
    except (requests.RequestException, ValueError) as exc:
        raise SpotifyError("Spotify couldn’t be reached or returned an unexpected response.") from exc


@dataclass(frozen=True)
class SpotifySession:
    access_token: str
    refresh_token: str
    expires_at: float

    @classmethod
    def exchange(cls, config: SpotifyConfig, **fields):
        data = spotify_request(
            "POST", f"{ACCOUNTS}/api/token",
            auth=(config.client_id, config.client_secret), data=fields,
        )
        try:
            access_token = data["access_token"]
            refresh_token = data.get("refresh_token") or fields.get("refresh_token")
            expires_at = monotonic() + int(data["expires_in"])
            if not access_token or not refresh_token:
                raise ValueError("Missing token")
        except (KeyError, TypeError, ValueError) as exc:
            raise SpotifyError("Spotify returned an incomplete sign-in response.") from exc
        return cls(access_token, refresh_token, expires_at)

    def refreshed(self, config: SpotifyConfig):
        if self.expires_at > monotonic() + 30:
            return self
        return self.exchange(
            config, grant_type="refresh_token", refresh_token=self.refresh_token
        )

    def create_playlist(self, name: str) -> str:
        data = spotify_request(
            "POST", f"{API}/me/playlists",
            headers={"Authorization": f"Bearer {self.access_token}"},
            json={"name": name, "public": False},
        )
        playlist_id = data.get("id", "")
        if not isinstance(playlist_id, str) or not re.fullmatch(r"[A-Za-z0-9]{22}", playlist_id):
            raise SpotifyError("Spotify didn’t return a playlist link. Check your Spotify library.")
        return playlist_id

    def set_tracks(self, playlist_id: str, track_ids: tuple[str, ...]) -> None:
        spotify_request(
            "PUT", f"{API}/playlists/{playlist_id}/items",
            headers={"Authorization": f"Bearer {self.access_token}"},
            json={"uris": [f"spotify:track:{track_id}" for track_id in track_ids]},
        )
