"""ChordCloud's playlist builder and Spotify connection flow."""

import logging
from dataclasses import replace
from html import escape
from inspect import signature
from os import environ
from pathlib import Path
from secrets import token_urlsafe
from string import punctuation
from urllib.parse import quote

import pandas as pd
import streamlit as st
from dotenv import dotenv_values

from playlist import GENRE_PICKS, MOODS, UNTAGGED, catalog_files, load_catalog, playlist_csv, recommend
from artist_model import artist_key, load_affinity
from prompt import Intent, parse_prompt
from spotify import LoginAttempts, SpotifyConfig, SpotifyError, SpotifySession


DISCOVERY_LEVELS = {"More familiar": 0, "Balanced": 50, "Deeper cuts": 100}
KNOWN_GENRES = tuple(dict.fromkeys(genre for group in GENRE_PICKS.values() for genre in group))
MARKDOWN_ESCAPES = str.maketrans({char: "\\" + char for char in punctuation})


def markdown_text(value: str) -> str:
    """Render catalog or prompt text literally in Streamlit's Markdown widgets."""
    return " ".join(value.split()).translate(MARKDOWN_ESCAPES)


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
        st.caption("Connect Spotify is unavailable here. You can still build mixes and download them as CSV.")
        return

    session = st.session_state
    if "spotify_token" not in session:
        attempt = session.get("spotify_login")
        if not attempt:
            if st.button("Connect Spotify", type="primary"):
                try:
                    session.spotify_login = (login_attempts().begin(), token_urlsafe(32))
                    st.rerun()
                except SpotifyError as exc:
                    st.error(str(exc))
            return

        state, verifier = attempt
        st.link_button("Open Spotify authorization ↗", config.authorize_url(state, verifier))
        st.caption("Authorize in the new tab, then return here to finish connecting.")
        finish, cancel = st.columns(2)
        if cancel.button("Cancel connection"):
            login_attempts().cancel(state)
            del session.spotify_login
            st.rerun()
        if finish.button("Finish connecting", type="primary"):
            try:
                outcome = login_attempts().take(state)
                if outcome is None:
                    st.info("Waiting for Spotify authorization in the other tab.")
                else:
                    del session.spotify_login
                    code, denied = outcome
                    if denied:
                        raise SpotifyError("Spotify authorization was declined. You can connect again.")
                    session.spotify_token = SpotifySession.exchange(config, code=code, verifier=verifier)
                    st.rerun()
            except SpotifyError as exc:
                session.pop("spotify_login", None)
                st.error(str(exc))
                if st.button("Start over", key="spotify_retry"):
                    st.rerun()
        return

    st.caption("Spotify connected · Playlists are saved privately")
    if st.button("Disconnect Spotify"):
        session.pop("spotify_token", None)
        session.pop("spotify_saves", None)
        session.pop("spotify_save_errors", None)
        st.rerun()


def spotify_save(config: SpotifyConfig, mood: str, track_ids: tuple[str, ...]) -> None:
    session = st.session_state
    saves = session.setdefault("spotify_saves", {})
    errors = session.setdefault("spotify_save_errors", {})
    mix_key = (mood, track_ids)
    playlist_id, saved = saves.get(mix_key, (None, False))
    if saved:
        st.link_button("Open saved playlist ↗", f"https://open.spotify.com/playlist/{playlist_id}")
        return

    save_error = errors.get(mix_key)
    if save_error:
        st.error(save_error)
    if playlist_id:
        st.caption("Spotify created the playlist. Retry here to finish adding your tracks.")

    label = "Retry adding tracks" if playlist_id else "Save playlist to Spotify"
    if st.button(label, type="primary"):
        errors.pop(mix_key, None)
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
            errors[mix_key] = str(exc)
            st.rerun()


def render_privacy() -> None:
    with st.expander("Privacy and Spotify access"):
        st.write(
            "Your prompt and mix stay in your ChordCloud session. If you connect Spotify, "
            "ChordCloud uses temporary access to save private playlists on your account. "
            "It sends Spotify the playlist name and track IDs when you choose to save. "
            "It doesn’t request your listening history or use your Spotify account data for ranking."
        )
        st.write(
            "Disconnect Spotify clears the connection from this session. You can revoke "
            "ChordCloud’s access from your [Spotify account settings](https://www.spotify.com/account/apps/)."
        )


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
    for key in (
        "mix_prompt", "mix_mood", "mix_genres", "mix_pick", "mix_length", "mix_discovery",
        "playlist_result", "prompt_review",
    ):
        st.session_state.pop(key, None)
    clear_mix_edits()


def clear_mix_edits() -> None:
    for key in ("mix_kept", "mix_alternates", "mix_discarded", "mix_edit_feedback", "mix_undo"):
        st.session_state.pop(key, None)


def rank_mix(
    catalog: pd.DataFrame, intent: Intent, length: int,
    excluded_track_ids: tuple[str, ...] = (),
) -> pd.DataFrame:
    excluded = {artist_key(artist) for artist in getattr(intent, "excluded_artists", ())}
    if excluded:
        catalog = catalog[~catalog["catalog_artist_key"].isin(excluded)]
    if getattr(intent, "tagged_only", False):
        catalog = catalog[catalog["genre"].ne(UNTAGGED)]
    try:
        affinity = get_affinity() if intent.similar_artists else None
    except (OSError, ValueError):
        logging.error("Unable to load the artist affinity model")
        affinity = None
    return recommend(
        catalog, intent.mood, list(intent.genres), length, intent.discovery,
        affinity_model=affinity, similar_artists=intent.similar_artists,
        only_artists=intent.only_artists, excluded_genres=intent.excluded_genres,
        adjustments=intent.adjustments, excluded_track_ids=excluded_track_ids,
        separate_regional=True,
    )


def build_mix(catalog: pd.DataFrame, intent: Intent) -> None:
    clear_mix_edits()
    if getattr(intent, "unavailable_genres", ()) or (
        getattr(intent, "missing_only_artists", ()) and not intent.only_artists
    ):
        st.session_state.playlist_result = (intent, catalog.iloc[:0])
        return
    chosen = []
    used = []
    only_keys = {artist_key(artist) for artist in intent.only_artists}
    for artist in getattr(intent, "include_artists", ())[:intent.length]:
        if only_keys and artist_key(artist) not in only_keys:
            continue
        artist_intent = replace(intent, only_artists=(artist,))
        match = rank_mix(catalog, artist_intent, 1, tuple(used))
        if match.empty and intent.genres:
            # The artist is an explicit request. Keep exclusions in force.
            match = rank_mix(catalog, replace(artist_intent, genres=()), 1, tuple(used))
        if not match.empty:
            chosen.append(match)
            used.append(match.iloc[0]["track_id"])
    other_tracks = rank_mix(catalog, intent, intent.length + 30 - len(used), tuple(used))
    candidates = (
        pd.concat([*chosen, other_tracks], ignore_index=True)
        .drop_duplicates(["artist_key", "title_key"])
        if chosen else other_tracks
    )
    st.session_state.playlist_result = (intent, candidates.iloc[:intent.length])
    st.session_state.mix_alternates = candidates.iloc[intent.length:]


def review_prompt(catalog: pd.DataFrame, available_genres: list[str]) -> None:
    session = st.session_state
    draft = session.prompt_review
    st.subheader("Review your mix")
    st.caption("Check how ChordCloud read your request. Change any settings before building.")
    unavailable = getattr(draft, "unavailable_genres", ())
    if unavailable:
        st.warning(f"This catalog has no tracks tagged {markdown_text(', '.join(unavailable))}.")
        st.caption("Choose replacement genres below, or leave the list empty for a general mix.")
    missing_artists = (*draft.unknown_artists, *getattr(draft, "missing_only_artists", ()))
    if missing_artists:
        st.warning(f"Artist names I couldn’t match: {markdown_text(', '.join(missing_artists))}")
        st.caption("Edit your original prompt to correct the names, or continue without the unmatched requests.")
    elif not getattr(draft, "recognized", True):
        st.info("I couldn’t identify preferences in the prompt. You can set them here.")

    with st.form(f"review_prompt_{session.prompt_review_version}"):
        mood = st.selectbox("Review mood", list(MOODS), index=list(MOODS).index(draft.mood))
        include = st.multiselect(
            "Include genres", available_genres, default=list(draft.genres), placeholder="All genres",
        )
        exclude = st.multiselect("Exclude genres", available_genres, default=list(draft.excluded_genres))
        length = st.number_input("Track count", min_value=5, max_value=30, value=draft.length)
        levels = list(DISCOVERY_LEVELS)
        discovery = st.radio(
            "Review discovery", levels, index=list(DISCOVERY_LEVELS.values()).index(draft.discovery),
        )
        similar = st.multiselect(
            "Similar to", list(draft.similar_artists), default=list(draft.similar_artists),
        ) if draft.similar_artists else []
        only = st.multiselect(
            "Only tracks by", list(draft.only_artists), default=list(draft.only_artists),
        ) if draft.only_artists else []
        requested_artists = list(getattr(draft, "include_artists", ()))
        include_artists = st.multiselect(
            "Include at least one track by", requested_artists, default=requested_artists,
        ) if requested_artists else []
        blocked_artists = list(getattr(draft, "excluded_artists", ()))
        excluded_artists = st.multiselect(
            "Exclude artists", blocked_artists, default=blocked_artists,
        ) if blocked_artists else []
        adjustments = st.multiselect(
            "Audio preferences", list(draft.adjustments), default=list(draft.adjustments),
            format_func=lambda feature: f"{feature.capitalize()} · {draft.adjustments[feature]:.0%} target",
        ) if draft.adjustments else []
        if unavailable and missing_artists:
            build_label = "Build without unavailable matches"
        elif unavailable:
            build_label = "Build without unavailable genres"
        elif missing_artists:
            build_label = "Build without unmatched artists"
        else:
            build_label = "Build reviewed mix"
        build = st.form_submit_button(build_label, type="primary")
        cancel = st.form_submit_button("Cancel review")

    if cancel:
        del session.prompt_review
        st.rerun()
    if build:
        if set(include) & set(exclude):
            st.error("A genre can’t be included and excluded at the same time.")
            return
        intent = replace(
            draft, mood=mood, genres=tuple(include), excluded_genres=tuple(exclude),
            length=length, discovery=DISCOVERY_LEVELS[discovery], similar_artists=tuple(similar),
            only_artists=tuple(only), adjustments={feature: draft.adjustments[feature] for feature in adjustments},
            unknown_artists=(), recognized=True, include_artists=tuple(include_artists),
            excluded_artists=tuple(excluded_artists), missing_only_artists=(), unavailable_genres=(),
        )
        build_mix(catalog, intent)
        del session.prompt_review
        st.rerun()


def remember_mix_edit(intent: Intent, tracks: pd.DataFrame) -> None:
    session = st.session_state
    session.mix_undo = (intent, tracks, session.get("mix_alternates"), set(session.get("mix_discarded", ())))


def render_undo() -> None:
    session = st.session_state
    if "mix_undo" not in session or not st.button("Undo last edit"):
        return
    intent, tracks, alternates, discarded = session.pop("mix_undo")
    session.playlist_result = (intent, tracks)
    session.mix_alternates = alternates
    session.mix_discarded = discarded
    session.mix_kept.intersection_update(tracks["track_id"])
    session.mix_edit_feedback = "Restored the previous mix."
    st.rerun()


def fresh_tracks(candidates: pd.DataFrame, tracks: pd.DataFrame, used: set[str]) -> pd.DataFrame:
    if candidates.empty:
        return candidates
    song_columns = ["artist_key", "title_key"]
    songs = pd.MultiIndex.from_frame(tracks[song_columns])
    choices = pd.MultiIndex.from_frame(candidates[song_columns])
    return candidates.loc[~candidates["track_id"].isin(used) & ~choices.isin(songs)]


def refresh_mix(catalog: pd.DataFrame, intent: Intent, tracks: pd.DataFrame) -> None:
    session = st.session_state
    kept = session.setdefault("mix_kept", set())
    discarded = session.setdefault("mix_discarded", set())
    protected = set(kept)
    for artist in getattr(intent, "include_artists", ()):
        matches = tracks.loc[tracks["catalog_artist_key"].eq(artist_key(artist)), "track_id"]
        if not matches.empty and not protected.intersection(matches):
            protected.add(matches.iloc[0])

    replaceable = ~tracks["track_id"].isin(protected)
    remaining = int(replaceable.sum())
    if remaining == 0:
        session.mix_edit_feedback = "Every track is kept or included by request."
        return

    used = set(tracks["track_id"]) | discarded
    alternatives = rank_mix(catalog, intent, remaining + len(tracks) + 30, tuple(used))
    alternatives = fresh_tracks(alternatives, tracks, used)
    count = min(remaining, len(alternatives))
    if count == 0:
        session.mix_edit_feedback = "There are no fresh tracks matching these settings."
        return

    positions = replaceable.to_numpy().nonzero()[0][:count]
    updated = tracks.reset_index(drop=True).copy()
    remember_mix_edit(intent, tracks)
    discarded.update(updated.iloc[positions]["track_id"])
    changed = alternatives.iloc[:count].set_axis(positions)
    updated = pd.concat([updated.drop(positions), changed]).sort_index()
    session.playlist_result = (intent, updated)
    session.mix_alternates = alternatives.iloc[count:]
    session.mix_edit_feedback = f"Refreshed {count} of {remaining} tracks eligible for replacement."


def edit_mix(catalog: pd.DataFrame, intent: Intent, tracks: pd.DataFrame) -> None:
    session = st.session_state
    kept = session.setdefault("mix_kept", set())
    st.markdown("**Edit this mix**")
    if feedback := session.pop("mix_edit_feedback", None):
        st.info(markdown_text(feedback))
    render_undo()
    if st.button(
        "Try another mix", help="Refresh tracks while keeping your settings and any tracks you kept.",
    ):
        with st.spinner("Finding fresh tracks…"):
            refresh_mix(catalog, intent, tracks)
        st.rerun()
    labels = {
        position: f"{position + 1}. {row.track_name} · {row.artist_name}"
        + (" · Kept" if row.track_id in kept else "")
        for position, row in enumerate(tracks.itertuples(index=False))
    }
    position = st.selectbox("Track to edit", list(labels), format_func=labels.__getitem__)
    selected = tracks.iloc[position]
    track_id = selected["track_id"]
    locked = track_id in kept
    keep, replace_column, remove = st.columns(3)
    if keep.button("Unkeep" if locked else "Keep track", width="stretch"):
        if locked:
            kept.discard(track_id)
        else:
            kept.add(track_id)
        st.rerun()

    replace_clicked = replace_column.button("Replace", disabled=locked, width="stretch")
    remove_clicked = remove.button("Remove", disabled=locked, width="stretch")
    if not (replace_clicked or remove_clicked):
        return

    discarded = session.setdefault("mix_discarded", set())
    replacement = None
    alternates = session.get("mix_alternates")
    if replace_clicked:
        with st.spinner("Finding a replacement…"):
            used = set(tracks["track_id"]) | discarded
            requested = {
                artist_key(name): name for name in getattr(intent, "include_artists", ())
            }
            key = selected["catalog_artist_key"]
            last_requested = key in requested and tracks["catalog_artist_key"].eq(key).sum() == 1
            if last_requested:
                artist_intent = replace(intent, only_artists=(requested[key],))
                ranked = rank_mix(catalog, artist_intent, 30, tuple(used))
                choices = fresh_tracks(ranked, tracks, used)
                if choices.empty and intent.genres:
                    ranked = rank_mix(catalog, replace(artist_intent, genres=()), 30, tuple(used))
                    choices = fresh_tracks(ranked, tracks, used)
            else:
                if alternates is not None:
                    alternates = fresh_tracks(alternates, tracks, used)
                if alternates is None or alternates.empty:
                    ranked = rank_mix(catalog, intent, 30 + len(tracks), tuple(used))
                    alternates = fresh_tracks(ranked, tracks, used)
                choices = alternates
            if choices.empty:
                st.info("There are no more matching replacements. Try broader settings in a new mix.")
                return
            other_artists = tracks.iloc[[i for i in range(len(tracks)) if i != position]]["artist_key"]
            different_artist = choices[~choices["artist_key"].isin(other_artists)]
            replacement = (different_artist if not different_artist.empty else choices).head(1)

    remember_mix_edit(intent, tracks)
    session.mix_alternates = alternates
    parts = [tracks.iloc[:position], tracks.iloc[position + 1:]]
    if replacement is not None:
        parts.insert(1, replacement)
        session.mix_edit_feedback = f"Replaced track {position + 1} with {replacement.iloc[0]['track_name']}."
    else:
        session.mix_edit_feedback = f"Removed {selected['track_name']}."
    discarded.add(track_id)
    session.playlist_result = (intent, pd.concat(parts, ignore_index=True))
    st.rerun()


def render_tracklist(tracks: pd.DataFrame) -> None:
    rows = []
    for track in tracks.itertuples(index=False):
        title = escape(track.track_name)
        artist = escape(track.artist_name.replace(";", ", "))
        genre = f" · {escape(track.genre)}" if track.genre != UNTAGGED else ""
        url = "https://open.spotify.com/track/" + quote(track.track_id, safe="")
        rows.append(
            '<li><div class="chordcloud-track">'
            f'<div class="chordcloud-track-details"><strong>{title}</strong>'
            f'<small>{artist}{genre}</small></div>'
            f'<a href="{url}" target="_blank" rel="noopener noreferrer" '
            f'aria-label="Open {title} on Spotify in a new tab">Spotify ↗</a>'
            '</div></li>'
        )
    st.html(
        '<ol class="chordcloud-tracklist" aria-label="Playlist tracks" tabindex="0">'
        + "".join(rows) + "</ol>"
    )


def main() -> None:
    st.set_page_config(page_title="ChordCloud", page_icon="🎧", layout="wide")
    if handle_spotify_callback():
        st.title("ChordCloud")
        st.info(st.session_state.spotify_callback)
        return
    st.html(Path(__file__).with_name("masthead.html"))
    if "separate_regional" not in signature(recommend).parameters:
        st.error(
            "ChordCloud updated while this server was running. Restart Streamlit "
            "to load the current playlist engine."
        )
        return
    try:
        config = spotify_config()
    except SpotifyError as exc:
        st.warning(str(exc))
        config = None
    else:
        spotify_controls(config)
    render_privacy()

    try:
        sources = tuple((path, stat.st_size, stat.st_mtime_ns) for path in catalog_files() for stat in [path.stat()])
        catalog, artists, available_genres = get_catalog(sources)
    except (OSError, ValueError):
        logging.error("Unable to load the track catalog")
        st.error("The track catalog couldn’t be loaded. Please try again later.")
        return

    settings, results = st.columns([1, 2], gap="large")
    with settings:
        with st.form("playlist_settings"):
            st.subheader("Shape your mix")
            prompt = st.text_area(
                "Describe your playlist",
                placeholder="Try: morning coffee, indie road trip, or 10 tracks for golden hour",
                max_chars=400,
                key="mix_prompt",
            )
            mood = st.selectbox(
                "Mood", list(MOODS), key="mix_mood",
                help="Choose Any to infer a mood from your prompt or browse without a mood target.",
            )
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
                list(DISCOVERY_LEVELS),
                index=1,
                key="mix_discovery",
                help="Applies when you build a playlist. A discovery preference in your prompt takes precedence.",
            )
            submitted = st.form_submit_button("Build playlist", type="primary", width="stretch")
            review = st.form_submit_button("Review prompt", width="stretch")
            st.form_submit_button("Reset builder", on_click=reset_builder, width="stretch")

    if submitted or review:
        intent = parse_prompt(
            prompt, mood, genres or picks.get(pick, []), length, DISCOVERY_LEVELS[discovery],
            available_genres, artists, known_genres=KNOWN_GENRES,
        )
        needs_review = (
            intent.unavailable_genres or intent.unknown_artists or intent.missing_only_artists
            or set(intent.genres).intersection(intent.excluded_genres)
        )
        if review or needs_review:
            st.session_state.prompt_review = intent
            st.session_state.prompt_review_version = st.session_state.get("prompt_review_version", 0) + 1
        else:
            st.session_state.pop("prompt_review", None)
            build_mix(catalog, intent)

    with results:
        if "prompt_review" in st.session_state:
            review_prompt(catalog, available_genres)
            return
        if "playlist_result" not in st.session_state:
            st.info("Describe a playlist or choose your settings, then select Build playlist.")
            return
        intent, tracks = st.session_state.playlist_result
        st.subheader("Your mix" if intent.mood == "Any" else f"{intent.mood} mix")
        if not getattr(intent, "recognized", True):
            st.warning(
                "I couldn’t interpret the prompt, so I used your builder settings. "
                "Select Review prompt to refine them."
            )
        discovery_label = {0: "More familiar", 50: "Balanced", 100: "Deeper cuts"}[intent.discovery]
        details = [f"{len(tracks)} tracks", ", ".join(intent.genres) or "General mix", discovery_label]
        if intent.excluded_genres:
            details.append(f"Excluding {', '.join(intent.excluded_genres)}")
        if intent.similar_artists:
            details.append(f"Inspired by {', '.join(intent.similar_artists)}")
        if intent.only_artists:
            details.append(f"By {', '.join(intent.only_artists)}")
        if artists_to_exclude := getattr(intent, "excluded_artists", ()):
            details.append(f"Without {', '.join(artists_to_exclude)}")
        st.caption(markdown_text(" · ".join(details)))
        if conflicting_genres := set(intent.genres).intersection(intent.excluded_genres):
            names = markdown_text(", ".join(sorted(conflicting_genres)))
            st.warning(f"Requested and excluded: {names}. You can resolve this in Review prompt.")
        requested_artists = getattr(intent, "include_artists", ())
        if requested_artists:
            matched_keys = set(tracks["catalog_artist_key"])
            matched = [name for name in requested_artists if artist_key(name) in matched_keys]
            if matched:
                st.caption(f"Included by request: {markdown_text(', '.join(matched))}")
                if intent.genres and tracks.loc[
                    tracks["catalog_artist_key"].isin(map(artist_key, matched)), "genre"
                ].isin(intent.genres).eq(False).any():
                    st.caption("Some requested artist tracks fall outside the selected genres.")
            missing = [name for name in requested_artists if name not in matched]
            if missing:
                st.warning(f"This mix has no matching track by {markdown_text(', '.join(missing))}.")
        missing_artists = (*intent.unknown_artists, *getattr(intent, "missing_only_artists", ()))
        if missing_artists:
            st.warning(f"Artist names I couldn’t match: {markdown_text(', '.join(missing_artists))}")
        if tracks.empty and st.session_state.get("mix_discarded"):
            st.info("This mix is empty. Build another playlist to start fresh.")
            render_undo()
            return
        if len(tracks) < intent.length and not st.session_state.get("mix_discarded"):
            st.info(f"The catalog has {len(tracks)} matches for this request. You asked for {intent.length}.")
        if tracks.empty:
            st.info("Try changing the genre or artist filters in Review prompt.")
            return
        if config is not None and "spotify_token" in st.session_state:
            spotify_save(config, intent.mood, tuple(tracks["track_id"]))

        render_tracklist(tracks)
        edit_mix(catalog, intent, tracks)
        st.download_button(
            "Download playlist CSV",
            playlist_csv(tracks),
            file_name="chordcloud-playlist.csv",
            mime="text/csv",
        )
        with st.expander("How this mix was made"):
            st.caption("Average audio characteristics of this mix")
            for feature, label in (
                ("energy", "Energy"), ("valence", "Musical positivity"),
                ("danceability", "Danceability"), ("acousticness", "Acoustic character"),
                ("instrumentalness", "Instrumental character"),
            ):
                value = float(tracks[feature].mean())
                st.progress(value, text=f"{label} · {value:.0%}")
            st.write(
                "ChordCloud ranks tracks by how closely their energy, positivity, "
                "danceability, acousticness, and instrumentalness match your mood. "
                "Artist-inspired requests can also use Last.fm co-listening patterns. "
                "Discovery adjusts the influence of catalog popularity. The mix "
                "spreads picks across artists before repeating them."
            )
            st.caption("Regional styles appear when requested through a genre or artist.")
            st.caption("The catalog is a historical snapshot. Track availability may vary by region.")


if __name__ == "__main__":
    main()
