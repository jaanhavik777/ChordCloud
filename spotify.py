"""Spotify authorization and private playlist operations."""

from base64 import urlsafe_b64encode
from dataclasses import dataclass, field
from hashlib import sha256
from ipaddress import ip_address
import re
from secrets import token_urlsafe
from threading import Lock
from time import monotonic
from urllib.parse import urlencode, urlsplit

import requests


ACCOUNTS = "https://accounts.spotify.com"
API = "https://api.spotify.com/v1"
SCOPE = "playlist-modify-private"


class SpotifyError(RuntimeError):
    pass


@dataclass(frozen=True)
class SpotifyConfig:
    client_id: str
    redirect_uri: str

    @classmethod
    def from_settings(cls, settings):
        client_id = str(settings.get("SPOTIPY_CLIENT_ID") or "").strip()
        redirect_uri = str(settings.get("SPOTIPY_REDIRECT_URI") or "").strip()
        if not client_id or not redirect_uri:
            return None
        if not re.fullmatch(r"[\x21-\x7e]+", redirect_uri) or "\\" in redirect_uri:
            raise SpotifyError("The Spotify redirect URI is invalid.")
        try:
            url = urlsplit(redirect_uri)
            host = url.hostname
            port = url.port
            loopback = host is not None and ip_address(host).is_loopback if url.scheme == "http" else False
        except ValueError as exc:
            raise SpotifyError("The Spotify redirect URI is invalid.") from exc
        if (
            not host or url.username is not None or url.password is not None or "#" in redirect_uri
            or port == 0 or not (url.scheme == "https" or loopback)
        ):
            raise SpotifyError("The Spotify redirect URI must use HTTPS or an explicit loopback IP.")
        return cls(client_id, redirect_uri)

    def authorize_url(self, state: str, verifier: str) -> str:
        challenge = urlsafe_b64encode(sha256(verifier.encode("ascii")).digest()).rstrip(b"=").decode("ascii")
        return f"{ACCOUNTS}/authorize?" + urlencode({
            "client_id": self.client_id,
            "response_type": "code",
            "redirect_uri": self.redirect_uri,
            "scope": SCOPE,
            "state": state,
            "code_challenge_method": "S256",
            "code_challenge": challenge,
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
        if not re.fullmatch(r"[A-Za-z0-9_-]{43}", state):
            return False
        if not denied and not re.fullmatch(r"[\x21-\x7e]{1,4096}", code):
            return False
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
            raise SpotifyError("Spotify denied access. If the app uses the Personal tier, ask the owner to allowlist your account.")
        if response.status_code == 429:
            raise SpotifyError("Spotify’s request limit was reached. Please try again later.")
        if response.status_code == 401:
            raise SpotifyError("Spotify rejected the session or app credentials. Reconnect and try again.")
        if not 200 <= response.status_code < 300:
            raise SpotifyError("Spotify couldn’t complete that request. Please try again.")
        data = response.json()
        if not isinstance(data, dict):
            raise ValueError("Expected a JSON object")
        return data
    except (requests.RequestException, ValueError) as exc:
        raise SpotifyError("Spotify couldn’t be reached or returned an unexpected response.") from exc


@dataclass(frozen=True)
class SpotifySession:
    access_token: str = field(repr=False)
    refresh_token: str = field(repr=False)
    expires_at: float

    @classmethod
    def exchange(cls, config: SpotifyConfig, *, code: str, verifier: str):
        return cls._request_token(
            config, grant_type="authorization_code", code=code,
            redirect_uri=config.redirect_uri, code_verifier=verifier,
        )

    @classmethod
    def _request_token(cls, config: SpotifyConfig, **fields):
        data = spotify_request(
            "POST", f"{ACCOUNTS}/api/token",
            data={"client_id": config.client_id, **fields},
        )
        try:
            access_token = data["access_token"]
            refresh_token = data.get("refresh_token") or fields.get("refresh_token")
            expires_in = int(data["expires_in"])
            if (
                expires_in <= 0
                or not isinstance(access_token, str) or not re.fullmatch(r"[A-Za-z0-9._~+/\-]+=*", access_token)
                or not isinstance(refresh_token, str) or not re.fullmatch(r"[\x21-\x7e]+", refresh_token)
            ):
                raise ValueError("Invalid token response")
        except (KeyError, TypeError, ValueError) as exc:
            raise SpotifyError("Spotify returned an incomplete sign-in response.") from exc
        return cls(access_token, refresh_token, monotonic() + expires_in)

    def refreshed(self, config: SpotifyConfig):
        if self.expires_at > monotonic() + 30:
            return self
        return self._request_token(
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
