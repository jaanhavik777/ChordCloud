"""ChordCloud's playlist builder and Spotify connection flow."""

import logging
from os import environ
from pathlib import Path

import pandas as pd
import streamlit as st
from dotenv import dotenv_values

from playlist import GENRE_PICKS, MOODS, UNTAGGED, catalog_files, load_catalog, playlist_csv, recommend
from artist_model import load_affinity
from prompt import parse_prompt
from spotify import LoginAttempts, SpotifyConfig, SpotifyError, SpotifySession


@st.cache_resource
def login_attempts() -> LoginAttempts:
    return LoginAttempts()


def handle_spotify_callback() -> bool:
    query = st.query_params
    if not any(key in query for key in ("code", "state", "error")):
        return "spotify_callback" in st.session_state

    state = query.get_all("state")
    codes = query.get_all("code")
    errors = query.get_all("error")
    valid = len(state) == 1 and (
        (len(codes) == 1 and bool(codes[0]) and not errors)
        or (len(errors) == 1 and not codes)
    )
    delivered = valid and login_attempts().complete(
        state[0], codes[0] if codes else "", bool(errors)
    )
    st.session_state.spotify_callback = (
        "Return to your original ChordCloud tab and click Finish connecting."
        if delivered else "This Spotify sign-in link is invalid or has expired. Start again in ChordCloud."
    )
    query.clear()
    return True


def spotify_config() -> SpotifyConfig | None:
    settings = dotenv_values(Path(__file__).with_name(".env"))
    try:
        settings.update(st.secrets)
    except FileNotFoundError:
        pass
    settings.update(environ)
    return SpotifyConfig.from_settings(settings)


def spotify_controls(config: SpotifyConfig | None) -> None:
    if config is None:
        st.caption("Spotify account linking is unavailable on this deployment.")
        return

    session = st.session_state
    if "spotify_token" not in session:
        state = session.get("spotify_state")
        if not state:
            if st.button("Connect Spotify", type="primary"):
                try:
                    session.spotify_state = login_attempts().begin()
                    st.rerun()
                except SpotifyError as exc:
                    st.error(str(exc))
            return

        st.link_button("Open Spotify authorization ↗", config.authorize_url(state))
        st.caption("Authorize in the new tab, then return here to finish connecting.")
        finish, cancel = st.columns(2)
        if cancel.button("Cancel connection"):
            login_attempts().cancel(state)
            del session.spotify_state
            st.rerun()
        if finish.button("Finish connecting", type="primary"):
            try:
                outcome = login_attempts().take(state)
                if outcome is None:
                    st.info("Waiting for Spotify authorization in the other tab.")
                else:
                    del session.spotify_state
                    code, denied = outcome
                    if denied:
                        raise SpotifyError("Spotify authorization was declined. You can connect again.")
                    session.spotify_token = SpotifySession.exchange(
                        config, grant_type="authorization_code", code=code,
                        redirect_uri=config.redirect_uri,
                    )
                    st.rerun()
            except SpotifyError as exc:
                session.pop("spotify_state", None)
                st.error(str(exc))
                if st.button("Start over", key="spotify_retry"):
                    st.rerun()
        return

    st.caption("Spotify connected · Playlists are saved privately")
    if st.button("Disconnect Spotify"):
        session.pop("spotify_token", None)
        session.pop("spotify_saves", None)
        st.rerun()


def spotify_save(config: SpotifyConfig, mood: str, track_ids: tuple[str, ...]) -> None:
    session = st.session_state
    saves = session.setdefault("spotify_saves", {})
    mix_key = (mood, track_ids)
    playlist_id, saved = saves.get(mix_key, (None, False))
    if saved:
        st.link_button("Open saved playlist ↗", f"https://open.spotify.com/playlist/{playlist_id}")
        return

    save_error = session.pop("spotify_save_error", None)
    if save_error:
        st.error(save_error)
    if playlist_id:
        st.caption("Spotify created the playlist. Retry here to finish adding your tracks.")

    label = "Retry adding tracks" if playlist_id else "Save playlist to Spotify"
    if st.button(label, type="primary"):
        try:
            with st.spinner("Saving your playlist to Spotify…"):
                token = session.spotify_token.refreshed(config)
                session.spotify_token = token
                if playlist_id is None:
                    playlist_id = token.create_playlist(f"ChordCloud · {mood}")
                    saves[mix_key] = (playlist_id, False)
                token.set_tracks(playlist_id, track_ids)
                saves[mix_key] = (playlist_id, True)
            st.rerun()
        except SpotifyError as exc:
            session.spotify_save_error = str(exc)
            st.rerun()


@st.cache_resource(show_spinner="Loading the track catalog…", max_entries=1)
def get_catalog(source_versions: tuple[tuple[Path, int, int], ...]):
    catalog = load_catalog(sources=tuple(path for path, _, _ in source_versions))
    names = catalog[["catalog_artist_key", "artist_name"]].drop_duplicates("catalog_artist_key")
    artists = dict(zip(names["catalog_artist_key"], names["artist_name"].str.split(";", n=1).str[0]))
    genres = sorted(set(catalog["genre"].unique()) - {UNTAGGED}, key=str.casefold)
    return catalog, artists, genres


@st.cache_resource
def get_affinity() -> pd.DataFrame:
    return load_affinity()


def reset_builder() -> None:
    for key in ("mix_prompt", "mix_mood", "mix_genres", "mix_pick", "mix_length", "mix_discovery", "playlist_result"):
        st.session_state.pop(key, None)


def main() -> None:
    st.set_page_config(page_title="ChordCloud", page_icon="🎧", layout="wide")
    if handle_spotify_callback():
        st.title("ChordCloud")
        st.info(st.session_state.spotify_callback)
        return
    st.html(Path(__file__).with_name("masthead.html"))
    config = spotify_config()
    spotify_controls(config)

    try:
        sources = tuple((path, stat.st_size, stat.st_mtime_ns) for path in catalog_files() for stat in [path.stat()])
        catalog, artists, available_genres = get_catalog(sources)
    except (OSError, ValueError):
        logging.exception("Unable to load the track catalog")
        st.error("The track catalog couldn’t be loaded. Please try again later.")
        return

    settings, results = st.columns([1, 2], gap="large")
    with settings:
        with st.form("playlist_settings"):
            st.subheader("Shape your mix")
            prompt = st.text_area(
                "Describe your playlist",
                placeholder="Try: 15 Afrobeats tracks, K-pop hits, or lo-fi for studying",
                max_chars=400,
                key="mix_prompt",
            )
            mood = st.selectbox("Mood", list(MOODS), key="mix_mood")
            picks = {
                label: [genre for genre in options if genre in available_genres]
                for label, options in GENRE_PICKS.items()
            }
            pick = st.selectbox(
                "Quick picks", ["Any style", *(label for label, genres in picks.items() if genres)],
                key="mix_pick", help="Used when you leave the genre filter and prompt genre blank.",
            )
            genres = st.multiselect(
                "Genres", available_genres,
                placeholder="All genres",
                key="mix_genres",
            )
            length = st.select_slider("Tracks", [5, 10, 15, 20, 25, 30], value=15, key="mix_length")
            discovery = st.radio(
                "Discovery",
                ["More familiar", "Balanced", "Deeper cuts"],
                index=1,
                key="mix_discovery",
                help="Applies when you build a playlist. A discovery preference in your prompt takes precedence.",
            )
            submitted = st.form_submit_button("Build playlist", type="primary", width="stretch")
            st.form_submit_button("Reset builder", on_click=reset_builder, width="stretch")

    if submitted:
        amount = {"More familiar": 0, "Balanced": 50, "Deeper cuts": 100}[discovery]
        intent = parse_prompt(
            prompt, mood, genres or picks.get(pick, []), length, amount, available_genres, artists,
        )
        try:
            affinity = get_affinity() if intent.similar_artists else None
        except (OSError, ValueError):
            logging.exception("Unable to load the artist affinity model")
            affinity = None
        tracks = recommend(
            catalog, intent.mood, list(intent.genres), intent.length, intent.discovery,
            affinity_model=affinity, similar_artists=intent.similar_artists,
            only_artists=intent.only_artists, excluded_genres=intent.excluded_genres,
            adjustments=intent.adjustments,
        ) if getattr(intent, "recognized", True) else catalog.iloc[:0]
        st.session_state.playlist_result = (intent, tracks)

    with results:
        if "playlist_result" not in st.session_state:
            st.info("Describe a playlist or choose your settings, then select Build playlist.")
            return
        intent, tracks = st.session_state.playlist_result
        if not getattr(intent, "recognized", True):
            message = "I couldn’t match that request. Try a genre, mood, or an artist such as “like Daft Punk”."
            if intent.unknown_artists:
                message = f"Artist names I couldn’t match: {', '.join(intent.unknown_artists)}"
            st.warning(message)
            return
        st.subheader(f"{intent.mood} mix")
        discovery_label = {0: "More familiar", 50: "Balanced", 100: "Deeper cuts"}[intent.discovery]
        details = [f"{len(tracks)} tracks", ", ".join(intent.genres) or "All genres", discovery_label]
        if intent.excluded_genres:
            details.append(f"Excluding {', '.join(intent.excluded_genres)}")
        if intent.similar_artists:
            details.append(f"Inspired by {', '.join(intent.similar_artists)}")
        if intent.only_artists:
            details.append(f"By {', '.join(intent.only_artists)}")
        st.caption(" · ".join(details))
        if intent.unknown_artists:
            st.warning(f"Artist names I couldn’t match: {', '.join(intent.unknown_artists)}")
        if len(tracks) < intent.length:
            st.info(f"The catalog has {len(tracks)} matches for this request. You asked for {intent.length}.")
        if tracks.empty:
            return
        if config is not None and "spotify_token" in st.session_state:
            spotify_save(config, intent.mood, tuple(tracks["track_id"]))

        display = tracks.assign(
            spotify_url="https://open.spotify.com/track/" + tracks["track_id"]
        )[["track_name", "artist_name", "genre", "spotify_url"]]
        st.dataframe(
            display,
            hide_index=True,
            width="stretch",
            column_config={
                "track_name": "Track",
                "artist_name": "Artist",
                "genre": "Genre",
                "spotify_url": st.column_config.LinkColumn("Spotify", display_text="Open track ↗"),
            },
        )
        st.download_button(
            "Download playlist CSV",
            playlist_csv(tracks),
            file_name="chordcloud-playlist.csv",
            mime="text/csv",
        )
        with st.expander("How this mix was made"):
            st.write(
                "ChordCloud ranks tracks by how closely their energy, positivity, "
                "danceability, acousticness, and instrumentalness match your mood. "
                "Artist-inspired requests can also use Last.fm co-listening patterns. "
                "Discovery adjusts the influence of catalog popularity. The mix "
                "spreads picks across artists before repeating them."
            )
            st.caption("The catalog is a historical snapshot. Track availability may vary by region.")


if __name__ == "__main__":
    main()
