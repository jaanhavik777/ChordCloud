from io import BytesIO

import pandas as pd

from playlist import CATALOG_PATH, load_catalog, playlist_csv, recommend


def test_missing_prompt_genres_do_not_inherit_builder_genres():
    from app import KNOWN_GENRES
    from prompt import parse_prompt

    def parse(text):
        return parse_prompt(text, "Any", ["Pop"], 15, 50, ["Pop", "Jazz"], {}, known_genres=KNOWN_GENRES)

    missing = parse("15 bedroom pop and phonk tracks")
    assert missing.genres == ()
    assert missing.unavailable_genres == ("Bedroom Pop", "Phonk")
    assert missing.recognized

    mixed = parse("jazz and phonk")
    assert mixed.genres == ("Jazz",)
    assert mixed.unavailable_genres == ("Phonk",)
    assert parse("jazz, no phonk").unavailable_genres == ()


def test_refresh_keeps_slots_and_explicit_artists(monkeypatch):
    from types import SimpleNamespace

    import app
    from prompt import parse_prompt

    catalog = load_catalog(CATALOG_PATH)
    intent = parse_prompt(
        "jazz, include George Benson", "Focus", [], 5, 50, ["Jazz"], {"georgebenson": "George Benson"},
    )
    class Session(dict):
        __getattr__ = dict.__getitem__
        __setattr__ = dict.__setitem__

    session = Session()
    monkeypatch.setattr(app, "st", SimpleNamespace(session_state=session))
    app.build_mix(catalog, intent)
    original = session.playlist_result[1]
    session.mix_kept = {original.iloc[2]["track_id"]}
    assert original.iloc[0]["catalog_artist_key"] == "georgebenson"

    app.refresh_mix(catalog, intent, original)
    refreshed_intent, refreshed = session.playlist_result
    assert refreshed_intent == intent
    assert len(refreshed) == len(original)
    assert refreshed["track_id"].is_unique
    assert refreshed.iloc[[0, 2]]["track_id"].tolist() == original.iloc[[0, 2]]["track_id"].tolist()
    assert session.mix_discarded == set(original.iloc[[1, 3, 4]]["track_id"])
    assert not session.mix_discarded.intersection(refreshed["track_id"])


def test_replacement_filters_duplicate_recordings():
    from app import fresh_tracks

    current = pd.DataFrame([("a", "artist", "song")], columns=["track_id", "artist_key", "title_key"])
    candidates = pd.DataFrame(
        [("b", "artist", "song"), ("c", "artist", "other"), ("d", "other", "fresh")],
        columns=current.columns,
    )
    assert fresh_tracks(candidates, current, {"c"})["track_id"].tolist() == ["d"]


def test_situations_override_ambiguous_words_and_previous_requests():
    from prompt import parse_prompt

    for prompt, mood in [
        ("running on empty", "Slow down"),
        ("slow dancing", "Romantic"),
        ("sad, play something for golden hour", "Feel good"),
        ("academic comeback", "Focus"),
        ("homesick", "After dark"),
        ("happy songs for a road trip", "Feel good"),
    ]:
        assert parse_prompt(prompt, "Any", [], 15, 50, [], {}).mood == mood


def test_catalog_and_prompt_display_as_literal_text(monkeypatch):
    import app

    rendered = []
    monkeypatch.setattr(app.st, "html", rendered.append)
    app.render_tracklist(pd.DataFrame([{
        "track_name": 'Song <Live> & "Friends"',
        "artist_name": "Band;Guest",
        "genre": "R&B",
        "track_id": "a" * 22,
    }]))
    assert "Song &lt;Live&gt; &amp; &quot;Friends&quot;" in rendered[0]
    assert 'href="https://open.spotify.com/track/' + "a" * 22 + '"' in rendered[0]
    assert app.markdown_text("![Artist](https://example.invalid)\nnext line") == (
        r"\!\[Artist\]\(https\:\/\/example\.invalid\) next line"
    )


def test_bundled_catalog_builds_a_diverse_filtered_mix():
    catalog = load_catalog(CATALOG_PATH)
    focus = recommend(catalog, "Focus", ["Jazz"], 15, 50)
    dance = recommend(catalog, "Get moving", ["Jazz"], 15, 50)

    assert len(focus) == 15
    assert set(focus["genre"]) == {"Jazz"}
    assert focus["track_id"].is_unique
    assert focus["artist_key"].is_unique
    assert focus["energy"].mean() < dance["energy"].mean()

    exported = pd.read_csv(BytesIO(playlist_csv(focus)), keep_default_na=False)
    assert exported["spotify_url"].tolist() == [
        f"https://open.spotify.com/track/{track_id}" for track_id in focus["track_id"]
    ]

def test_prompt_drives_hybrid_ranking_and_keeps_constraints():
    from artist_model import load_affinity
    from prompt import parse_prompt

    catalog = load_catalog(CATALOG_PATH)
    intent = parse_prompt(
        '12 upbeat EDM tracks like "Daft Punk", no pop, no vocals',
        "Focus", [], 15, 50, ["Electronic", "Pop"], {"daftpunk": "Daft Punk"},
    )
    assert (intent.mood, intent.length, intent.genres) == ("Feel good", 12, ("Electronic",))
    assert intent.excluded_genres == ("Pop",)
    assert intent.adjustments["instrumentalness"] == 0.95
    settings = dict(similar_artists=intent.similar_artists, adjustments=intent.adjustments)
    content = recommend(catalog, intent.mood, list(intent.genres), intent.length, 50, **settings)
    hybrid = recommend(
        catalog, intent.mood, list(intent.genres), intent.length, 50,
        affinity_model=load_affinity(), **settings,
    )
    assert len(hybrid) == 12
    assert set(hybrid["genre"]) == {"Electronic"}
    assert "daftpunk" not in set(hybrid["catalog_artist_key"])
    assert hybrid["track_id"].tolist() != content["track_id"].tolist()

def test_regional_prompts_use_only_matching_catalog_tracks():
    from prompt import parse_prompt

    catalog = load_catalog(CATALOG_PATH)
    genres = list(catalog["genre"].unique())
    for prompt, genre, mood in (
        ("kpop", "K-Pop", "Focus"),
        ("k-pop", "K-Pop", "Focus"),
        ("hindi romantic", "Hindi Film", "Romantic"),
        ("bollywood romantic", "Bollywood", "Romantic"),
    ):
        intent = parse_prompt(prompt, "Focus", [], 15, 50, genres, {})
        assert intent.recognized
        assert intent.genres == (genre,)
        assert intent.mood == mood
        tracks = recommend(catalog, intent.mood, list(intent.genres), 15, 50)
        assert set(tracks["genre"]) == {genre}

    assert not parse_prompt("something unmapped", "Focus", [], 15, 50, genres, {}).recognized


def test_expansion_keeps_source_genres_and_deduplicates_track_ids(tmp_path):
    from playlist import FEATURES

    track_id = "a" * 22
    feature_values = dict.fromkeys(FEATURES, 0.5)
    csv = tmp_path / "source.csv"
    parquet = tmp_path / "source.parquet"
    pd.DataFrame([
        dict(track_id=track_id, track_name="First", artists="BTS", track_genre=genre,
             popularity=60, **feature_values)
        for genre in ("k-pop", "pop")
    ]).to_csv(csv, index=False)
    pd.DataFrame([
        dict(track_id=identifier, track_name=title, artists="Artist", **feature_values)
        for identifier, title in ((track_id, "First"), ("b" * 22, "Second"))
    ]).to_parquet(parquet, index=False)

    catalog = load_catalog(sources=(csv, parquet))
    assert set(catalog.loc[catalog["track_id"] == track_id, "genre"]) == {"K-Pop", "Pop"}
    assert catalog["track_id"].nunique() == 2
    assert list(recommend(catalog, "Focus", ["K-Pop"], 5, 50)["track_id"]) == [track_id]
    assert list(recommend(catalog, "Focus", [], 5, 50, excluded_genres=("K-Pop",))["track_id"]) == ["b" * 22]


def test_gen_z_prompt_prefers_specific_genre_over_parent_word():
    from prompt import parse_prompt

    available = ["Alt Pop", "Pop", "Hip-Hop", "Desi Hip-Hop", "Lo-Fi", "Afrobeat", "Afrobeats"]
    for phrase, expected in (
        ("alt-pop", "Alt Pop"),
        ("desi hip-hop", "Desi Hip-Hop"),
        ("chill beats for studying", "Lo-Fi"),
        ("afrobeats", "Afrobeats"),
    ):
        intent = parse_prompt(phrase, "Focus", [], 15, 50, available, {})
        assert intent.genres == (expected,)


def test_include_artist_is_distinct_from_artist_filter():
    from prompt import parse_prompt

    intent = parse_prompt(
        "cool indie, include tame impala", "Focus", [], 20, 50,
        ["Indie", "Rock"], {"tameimpala": "Tame Impala"},
    )
    assert intent.genres == ("Indie",)
    assert intent.include_artists == ("Tame Impala",)
    assert not intent.only_artists and not intent.similar_artists


def test_blank_prompt_and_no_genre_uses_tagged_catalog():
    from prompt import parse_prompt

    assert parse_prompt("   ", "Focus", [], 15, 50, ["Jazz"], {}).tagged_only
    assert not parse_prompt("focus", "Focus", [], 15, 50, ["Jazz"], {}).tagged_only
    assert not parse_prompt("", "Focus", ["Jazz"], 15, 50, ["Jazz"], {}).tagged_only


def test_any_mood_infers_context_and_prefers_an_explicit_request():
    from prompt import parse_prompt

    def parse(text, mood="Any"):
        return parse_prompt(text, mood, [], 15, 50, ["Indie"], {"daftpunk": "Daft Punk"})

    exam = parse("how the world feels after your worst exam")
    assert exam.recognized and exam.mood == "After dark"
    assert exam.adjustments["valence"] < 0.3
    assert parse("how the world feels after your worst exam, play something upbeat").mood == "Feel good"
    assert parse("I feel happy, play something sad").mood == "After dark"
    assert parse("I need to decompress after a long day").mood == "Slow down"
    assert parse("indie").mood == "Any"
    assert parse("after my worst exam", "Focus").mood == "Focus"

    travel = parse("travel")
    assert travel.recognized and travel.mood == "Feel good"
    assert travel.adjustments == {"energy": 0.62, "valence": 0.72}
    picked_travel = parse_prompt("travel", "Feel good", ["Pop"], 15, 50, ["Pop"], {})
    assert picked_travel.recognized and picked_travel.mood == "Feel good"
    assert picked_travel.genres == ("Pop",) and picked_travel.adjustments == travel.adjustments
    assert parse("travel", "Focus").mood == "Focus"
    assert parse("indie road trip").genres == ("Indie",)
    assert parse("indie road trip").mood == "Feel good"
    assert parse("night drive").mood == "After dark"
    assert parse("long flight").mood == "Slow down"
    assert parse("travel, play something mellow").mood == "Slow down"

    for text, expected in (
        ("morning coffee", "Slow down"),
        ("something that feels like a slow Sunday morning", "Slow down"),
        ("getting ready to go out", "Get moving"),
        ("main character energy", "Get moving"),
        ("walking home at night", "After dark"),
        ("first date", "Romantic"),
        ("locking in before a deadline", "Focus"),
        ("the credits roll", "After dark"),
        ("golden hour", "Feel good"),
    ):
        intent = parse(text)
        assert intent.recognized and intent.mood == expected, text
        assert intent.adjustments and not intent.unknown_artists, text

    prompt = parse("10 indie songs for golden hour, like Daft Punk")
    assert prompt.genres == ("Indie",) and prompt.length == 10
    assert prompt.mood == "Feel good"
    assert prompt.similar_artists == ("Daft Punk",)


def test_regional_styles_require_opt_in_even_with_overlapping_pop_tags(tmp_path):
    from playlist import FEATURES

    path = tmp_path / "tracks.csv"
    features = dict.fromkeys(FEATURES, 0.5)
    pd.DataFrame([
        dict(track_id=letter * 22, track_name=letter, artist_name=artist,
             genre=genre, popularity=80, **features)
        for letter, artist, genre in (
            ("a", "BTS", "Pop"),
            ("b", "Red Velvet", "Pop"),
            ("c", "Feid", "Pop"),
            ("d", "Daft Punk", "Pop"),
        )
    ]).to_csv(path, index=False)
    catalog = load_catalog(path)

    def mix(genres, **options):
        return set(recommend(catalog, "Get moving", genres, 15, 0,
                             separate_regional=True, **options)["artist_name"])

    assert mix([]) == {"Daft Punk"}
    assert mix(["Pop"]) == {"Daft Punk"}
    assert mix(["K-Pop"]) == {"BTS", "Red Velvet"}
    assert mix(["Pop", "K-Pop"]) == {"BTS", "Red Velvet", "Daft Punk"}
    assert mix([], similar_artists=("BTS",)) == {"Red Velvet"}
    assert mix([], only_artists=("Feid",)) == {"Feid"}


def test_prompt_preserves_connected_genres_and_reports_conflicts():
    from prompt import parse_prompt

    genres = ["Pop", "Indie", "Jazz", "K-Pop", "Reggaeton", "Latin"]
    def parse(text, selected=()):
        return parse_prompt(text, "Any", list(selected), 15, 50, genres, {})

    request = parse("party, no K‑pop or reggaeton")
    assert request.mood == "Get moving" and not request.genres
    assert request.excluded_genres == ("K-Pop", "Reggaeton")
    assert parse("15 indie tracks without pop, Latin or reggaeton").excluded_genres == (
        "Pop", "Latin", "Reggaeton",
    )
    request = parse("pop, no pop", ["Jazz"])
    assert request.genres == request.excluded_genres == ("Pop",)
    assert parse("no pop, plus jazz").genres == ("Jazz",)
    assert parse("include jazz").genres == ("Jazz",)


def test_prompt_keeps_artist_lists_and_the_rest_of_the_sentence():
    from prompt import parse_prompt

    names = {
        "daftpunk": "Daft Punk", "justice": "Justice", "mgmt": "MGMT",
        "tameimpala": "Tame Impala", "nodoubt": "No Doubt", "taylorswift": "Taylor Swift",
        "train": "Train", "vocals": "Vocals", "jazz": "Jazz",
    }
    def parse(text):
        return parse_prompt(text, "Any", [], 15, 50, ["Pop", "Indie", "Jazz"], names)

    request = parse('like No Doubt and Justice, include "Tame Impala" and MGMT, no Taylor Swift')
    assert request.similar_artists == ("No Doubt", "Justice")
    assert request.include_artists == ("Tame Impala", "MGMT")
    assert request.excluded_artists == ("Taylor Swift",)
    assert parse("like Daft Punk and include Justice").include_artists == ("Justice",)
    missing = parse("like Made Up Artist for a road trip")
    assert missing.unknown_artists == ("Made Up Artist",)
    assert missing.mood == "Feel good"
    assert parse('only by "Made Up Artist"').missing_only_artists == ("Made Up Artist",)
    assert parse('only by "Music for Cats"').missing_only_artists == ("Music for Cats",)
    train_trip = parse("travel by train for morning coffee")
    assert train_trip.mood == "Slow down" and not train_trip.only_artists
    assert parse("songs by Train").only_artists == ("Train",)
    assert parse("include jazz").genres == ("Jazz",)
    assert parse("no vocals").adjustments["instrumentalness"] == 0.95
    assert parse("don't include Taylor Swift").excluded_artists == ("Taylor Swift",)


def test_negated_music_cues_do_not_become_positive_targets():
    from prompt import parse_prompt

    def parse(text):
        return parse_prompt(text, "Any", [], 15, 50, ["Indie"], {})

    assert parse("not sad, just something for a road trip").mood == "Feel good"
    quiet = parse("not too upbeat, for morning coffee")
    assert quiet.mood == "Slow down" and quiet.adjustments["energy"] < 0.4
    assert parse("not obscure, 10 indie tracks").discovery == 50
    assert parse("indie tracks I've never heard before").discovery == 100


def test_sentiment_handles_unlisted_phrases_without_reinterpreting_filters():
    from prompt import parse_prompt

    def parse(text, mood="Any"):
        return parse_prompt(text, mood, [], 15, 50, ["Gospel", "Pop"], {})

    defeated = parse("I feel defeated")
    assert defeated.recognized and defeated.mood == "After dark"
    assert 0 < defeated.adjustments["valence"] < 0.5
    assert defeated.adjustments["energy"] < 0.4
    assert parse("What a fantastic day!").mood == "Feel good"
    assert parse("I feel defeated", "Focus").mood == "Focus"
    assert parse("I feel awful, play something upbeat").mood == "Feel good"
    assert parse("no gospel").mood == "Any"
    assert parse("anything but pop").excluded_genres == ("Pop",)
    for wording in ("random songs", "surprise me", "I feel awful, give me anything"):
        intent = parse(wording)
        assert intent.recognized and intent.mood == "Any" and intent.tagged_only
    assert not parse("the blue umbrella on a bench").recognized


def test_general_pool_excludes_worship_across_genre_labels(tmp_path):
    from playlist import FEATURES

    path = tmp_path / "tracks.csv"
    features = dict.fromkeys(FEATURES, 0.5)
    pd.DataFrame([
        dict(track_id=letter * 22, track_name=title, artist_name=artist,
             genre=genre, popularity=80, **features)
        for letter, title, artist, genre in (
            ("a", "Amazing Grace", "Band A", "Pop"),
            ("b", "A Song", "Band B", "Gospel"),
            ("b", "A Song", "Band B", "Pop"),
            ("c", "A Different Song", "Band C", "Pop"),
            ("d", "Graves Into Gardens", "Elevation Worship", "Untagged"),
        )
    ]).to_csv(path, index=False)
    catalog = load_catalog(path)
    assert set(recommend(catalog, "Any", [], 15, 50).track_id) == {"c" * 22}
    assert set(recommend(catalog, "Any", ["Pop"], 15, 50).track_id) == {"c" * 22}
    assert set(recommend(catalog, "Any", ["Gospel"], 15, 50).track_id) == {"b" * 22}
    assert set(recommend(catalog, "Any", ["Worship"], 15, 50).track_id) == {"a" * 22, "d" * 22}
    assert set(recommend(
        catalog, "Any", [], 15, 50, only_artists=("Elevation Worship",),
    ).track_id) == {"d" * 22}
