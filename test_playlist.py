from io import BytesIO

import pandas as pd

from playlist import CATALOG_PATH, load_catalog, playlist_csv, recommend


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
