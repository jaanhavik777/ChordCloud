"""Build diverse playlists from a local snapshot of track audio features."""

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc

from artist_model import COLLABORATIVE_WEIGHT, artist_affinity, artist_key


CATALOG_PATH = Path(__file__).with_name("SpotifyFeatures.csv")
DATA_DIR = CATALOG_PATH.parent / "data"
RELEASE_CATALOG = DATA_DIR / "release-catalog.csv"
GENRE_CATALOG = DATA_DIR / "spotify-genre-tracks.csv"
MILLION_CATALOG = DATA_DIR / "spotify-million.zip"
EXPANDED_CATALOG = DATA_DIR / "spotify-expanded.parquet"
UNTAGGED = "Untagged"
WORSHIP_GENRES = frozenset({
    "Gospel", "Worship", "Christian", "Christian Pop", "Christian Rock", "Hymns",
    "Praise And Worship", "Religious",
})
WORSHIP_ARTIST_PATTERN = (
    r"(?i)\b(?:hillsong|elevation worship|bethel music|maverick city music|jesus culture"
    r"|gaither vocal band|kirk franklin|tasha cobbs leonard|cece winans|church choir"
    r"|worship (?:collective|team|choir)|gospel choir)\b"
)
WORSHIP_TITLE_PATTERN = (
    r"(?i)^(?:amazing grace|how great thou art|how great is our god|blessed assurance"
    r"|holy holy holy|great is thy faithfulness|what a friend we have in jesus"
    r"|worthy is the lamb|the old rugged cross)(?:\s*[(-].*|\s*)$"
)
FEATURES = ("energy", "valence", "danceability", "acousticness", "instrumentalness")
MOODS = {
    "Any": (0.5, 0.5, 0.5, 0.5, 0.5),
    "Focus": (0.30, 0.45, 0.38, 0.72, 0.90),
    "Slow down": (0.25, 0.38, 0.42, 0.75, 0.36),
    "Feel good": (0.65, 0.87, 0.73, 0.25, 0.05),
    "Get moving": (0.88, 0.65, 0.87, 0.10, 0.05),
    "After dark": (0.52, 0.26, 0.66, 0.20, 0.30),
    "Romantic": (0.39, 0.58, 0.49, 0.66, 0.10),
}
WEIGHTS = (1.5, 1.25, 1, 0.75, 0.9)
K_POP_ARTISTS = {
    "2ne1", "2pm", "4minute", "aespa", "agustd", "apink", "astro", "ateez",
    "babymonster", "beast", "bigbang", "billlie", "blackpink", "blockb", "boa",
    "bts", "btob", "chungha", "cl", "cravity", "day6", "dreamcatcher", "enhypen",
    "everglow", "exo", "fromis9", "gdragon", "gfriend", "gidle", "girlsgeneration",
    "got7", "highlight", "hyuna", "ikon", "infinite", "itzy", "iu", "ive", "izone",
    "jennie", "jhope", "jimin", "jin", "jisoo", "jungkook", "kara", "kissoflife",
    "lesserafim", "lisa", "loona", "mamamoo", "missa", "monstax", "nct", "nct127",
    "nctdream", "nctu", "newjeans", "nmixx", "ohmygirl", "oneus", "p1harmony",
    "pentagon", "redvelvet", "riize", "rose", "seventeen", "sf9", "shinee",
    "stayc", "straykids", "sunmi", "superjunior", "taemin", "taeyeon", "theboyz",
    "tomorrowxtogether", "treasure", "twice", "vixx", "wannaone", "winner",
    "wondergirls", "zerobaseone",
}
HINDI_FILM_TRACKS = {
    "1Wf5q34m4hTnAxCljiAonb",  # Enna Sona
    "0H2iJVgorRR0ZFgRqGUjUM",  # Channa Mereya
}
HINDI_FILM_ARTISTS = {
    "alkayagnik", "arijitsingh", "atifaslam", "jubinnautiyal", "kumarsanu",
    "latamangeshkar", "mohitchauhan", "sonunigam", "uditnarayan",
}
GENRE_PICKS = {
    "Pop": ("Pop", "Bedroom Pop", "Alt Pop", "Hyperpop"),
    "Hip-hop & Rap": ("Hip-Hop", "Rap", "Trap", "Emo Rap", "Melodic Rap"),
    "R&B & Neo-soul": ("R&B", "Alt R&B", "Neo-Soul"),
    "Electronic & Dance": ("Electronic", "Dance", "House", "Techno", "Phonk"),
    "Indie & Alternative": ("Indie", "Alternative", "Indie Rock", "Indie Pop", "Alternative Rock"),
    "Rock & Punk": ("Pop-Punk", "Shoegaze", "Nu-Metal", "Punk Rock"),
    "Global & Regional": ("K-Pop", "Afrobeats", "Latin", "Reggaeton", "Desi Hip-Hop", "Desi Pop", "Bollywood", "Hindi Film", "Filmi"),
    "Lo-fi & Chill Beats": ("Lo-Fi", "Chill"),
}
REGIONAL_GENRES = frozenset({
    "K-Pop", "J-Pop", "J Dance", "J Idol", "J Rock", "Cantopop", "Mandopop",
    "Afrobeat", "Afrobeats", "Desi Hip-Hop", "Desi Pop", "Bollywood", "Filmi", "Hindi Film",
    "Indian", "Latin", "Latino", "Reggaeton", "Salsa", "Tango", "Samba", "Forro",
    "Pagode", "Sertanejo", "Mpb", "Brazil", "Reggae", "Dancehall", "World",
    "Spanish", "French", "German", "Swedish", "Turkish", "Iranian", "Malay",
})
# Snapshots omit some contemporary tags. Add them using artist credits.
ARTIST_GENRES = {
    "Bedroom Pop": ("Clairo", "beabadoobee", "Cavetown", "Rex Orange County", "Cuco", "mxmtoon", "Men I Trust", "Boy Pablo"),
    "Alt Pop": ("Billie Eilish", "Lorde", "Halsey", "Melanie Martinez", "Lana Del Rey", "MARINA", "FKA twigs"),
    "Hyperpop": ("100 gecs", "Dorian Electra", "SOPHIE", "Glaive", "ericdoa", "underscores", "A. G. Cook"),
    "Trap": ("Future", "Young Thug", "Migos", "21 Savage", "Gunna", "Metro Boomin", "Travis Scott", "Lil Baby"),
    "Emo Rap": ("Lil Peep", "Juice WRLD", "XXXTENTACION", "nothing,nowhere.", "Lil Tracy", "Wicca Phase Springs Eternal"),
    "Melodic Rap": ("Rod Wave", "Polo G", "Lil Tjay", "A Boogie Wit da Hoodie", "Juice WRLD", "Trippie Redd", "Don Toliver"),
    "Alt R&B": ("SZA", "Frank Ocean", "The Internet", "Kelela", "Tinashe", "FKA twigs", "Brent Faiyaz"),
    "Neo-Soul": ("Erykah Badu", "D'Angelo", "Jill Scott", "Maxwell", "Cleo Sol", "Moonchild", "India.Arie"),
    "Phonk": ("Kordhell", "INTERWORLD", "DVRST", "MoonDeity", "Pharmacist", "Ghostface Playa", "KSLV Noh", "DJ Smokey", "Soudiere"),
    "Indie Rock": ("Arctic Monkeys", "The Strokes", "Vampire Weekend", "The National", "Japanese Breakfast", "Alvvays", "Wet Leg"),
    "Pop-Punk": ("blink-182", "Green Day", "Paramore", "Sum 41", "New Found Glory", "Neck Deep", "The Story So Far", "State Champs"),
    "Shoegaze": ("Slowdive", "Ride", "My Bloody Valentine", "Lush", "Nothing", "Whirr", "DIIV", "Chapterhouse", "Catherine Wheel"),
    "Nu-Metal": ("Korn", "Limp Bizkit", "Linkin Park", "Deftones", "Coal Chamber", "Static-X", "Papa Roach", "Mudvayne"),
    "Afrobeats": ("Burna Boy", "Wizkid", "Davido", "Rema", "Tems", "Ayra Starr", "Fireboy DML", "Asake", "Omah Lay", "CKay", "Oxlade", "BNXN"),
    "Latin": ("Daddy Yankee", "Feid", "Bad Bunny", "Rauw Alejandro", "J Balvin",
              "Karol G", "Ozuna", "Anuel AA", "Myke Towers", "Maluma", "Natti Natasha",
              "Wisin & Yandel", "Don Omar", "Nicky Jam", "Becky G", "Peso Pluma"),
    "Desi Hip-Hop": ("DIVINE", "Naezy", "Prabh Deep", "Seedhe Maut", "KR$NA", "Raftaar", "Emiway Bantai", "Talha Anjum", "Young Stunners", "Hanumankind"),
    "Desi Pop": ("Ritviz", "Anuv Jain", "Prateek Kuhad", "Jasleen Royal", "Diljit Dosanjh", "AP Dhillon", "Jasleen Aulakh", "King", "The Local Train"),
    "Lo-Fi": ("Jinsang", "idealism", "potsu", "Kupla", "Nujabes", "J Dilla", "Tomppabeats", "eevee", "Wun Two", "J'san", "Chillhop Music", "Sleepy Fish"),
}
GENRE_LABELS = {
    **{genre.casefold(): genre for group in GENRE_PICKS.values() for genre in group},
    "k-pop": "K-Pop", "j-pop": "J-Pop", "hip-hop": "Hip-Hop", "r-n-b": "R&B",
    "r&b": "R&B", "edm": "Electronic", "world-music": "World", "pop-film": "Filmi",
    "alt-rock": "Alternative Rock", "children": "Children's Music",
    "children’s music": "Children's Music",
}
TEXT_COLUMNS = ("track_id", "track_name", "artist_name", "genre")
CATALOG_COLUMNS = (*TEXT_COLUMNS, "popularity", *FEATURES)
TEXT_DTYPE = "string[pyarrow]"


def catalog_files() -> tuple[Path, ...]:
    optional = (RELEASE_CATALOG, GENRE_CATALOG, MILLION_CATALOG, EXPANDED_CATALOG)
    return (CATALOG_PATH, *(path for path in optional if path.is_file()))


def _read_source(path: Path) -> pd.DataFrame:
    if path.suffix == ".parquet":
        columns = ["track_id", "track_name", "artists", *FEATURES]
        frame = pd.read_parquet(path, columns=columns, dtype_backend="pyarrow")
        frame = frame.rename(columns={"artists": "artist_name"}).assign(genre=UNTAGGED, popularity=50)
    else:
        aliases = {"artists": "artist_name", "track_genre": "genre"}
        frame = pd.read_csv(
            path, usecols=lambda name: aliases.get(name, name) in CATALOG_COLUMNS,
            keep_default_na=False,
        ).rename(columns=aliases)
    for column in TEXT_COLUMNS:
        frame[column] = frame[column].astype(TEXT_DTYPE).fillna("").str.strip()
    for column in (*FEATURES, "popularity"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce").astype("float32")
    valid = frame[list(FEATURES)].ge(0) & frame[list(FEATURES)].le(1)
    frame = frame.loc[
        valid.all(axis=1) & frame["track_id"].str.fullmatch(r"[A-Za-z0-9]{22}")
        & frame["track_name"].ne("") & frame["artist_name"].ne("") & frame["genre"].ne("")
    ].copy()
    labels = {
        genre: GENRE_LABELS.get(genre.casefold(), genre.replace("-", " ").title())
        for genre in frame["genre"].unique()
    }
    frame["genre"] = frame["genre"].map(labels).astype(TEXT_DTYPE)
    frame["popularity"] = frame["popularity"].fillna(50).clip(0, 100)
    return frame[list(CATALOG_COLUMNS)]


def load_catalog(path: Path | None = None, *, sources: tuple[Path, ...] | None = None) -> pd.DataFrame:
    paths = sources or ((path,) if path is not None else catalog_files())
    tagged = pd.concat([_read_source(source) for source in paths if source.suffix != ".parquet"])
    frames = [tagged]
    known_ids = tagged["track_id"]
    for source in paths:
        if source.suffix == ".parquet":
            untagged = _read_source(source)
            matches = pc.is_in(pa.array(untagged["track_id"]), value_set=pa.array(known_ids))
            frames.append(untagged.loc[~matches.to_numpy(zero_copy_only=False)])
            known_ids = pd.concat([known_ids, frames[-1]["track_id"]])
            del untagged
    catalog = pd.concat(frames, ignore_index=True).drop_duplicates(
        ["track_id", "genre"], keep="last", ignore_index=True,
    )
    del frames, tagged, known_ids
    if catalog.empty:
        raise ValueError("The track catalog has no usable tracks.")
    keys = {name: artist_key(name.split(";", 1)[0]) for name in catalog["artist_name"].unique()}
    catalog["catalog_artist_key"] = catalog["artist_name"].map(keys).astype(TEXT_DTYPE)
    filmi = catalog[catalog["genre"].eq("Filmi")]
    hindi_artist = filmi["artist_name"].str.split(";").map(
        lambda names: any(artist_key(name) in HINDI_FILM_ARTISTS for name in names)
    ).astype(bool)
    # Source K-pop tags have unrelated tracks. Use high-confidence artist credits.
    k_pop = catalog["catalog_artist_key"].isin(K_POP_ARTISTS)
    catalog.loc[catalog["genre"].eq("K-Pop") & ~k_pop, "genre"] = UNTAGGED
    verified_film_tracks = catalog[catalog["track_id"].isin(HINDI_FILM_TRACKS)]
    hindi_filmi = filmi.loc[hindi_artist]
    # Require a soundtrack credit in addition to the Filmi tag and artist match.
    soundtrack_credits = hindi_filmi["track_name"].str.contains(
        r"(?i)\bfrom\s+[\"“']|\boriginal (?:motion picture )?soundtrack\b", regex=True,
    )
    regional = [
        catalog[k_pop].assign(genre="K-Pop"),
        verified_film_tracks.assign(genre="Hindi Film"),
        hindi_filmi.assign(genre="Hindi Film"),
        verified_film_tracks.assign(genre="Bollywood"),
        hindi_filmi.loc[soundtrack_credits].assign(genre="Bollywood"),
    ]
    artist_keys_by_genre = {
        genre: {artist_key(name) for name in names} for genre, names in ARTIST_GENRES.items()
    }
    regional_candidates = catalog[
        catalog["catalog_artist_key"].isin(set().union(*artist_keys_by_genre.values()))
    ]
    regional.extend(
        regional_candidates[regional_candidates["catalog_artist_key"].isin(keys)].assign(genre=genre)
        for genre, keys in artist_keys_by_genre.items()
    )
    worship_credits = catalog["artist_name"].str.contains(WORSHIP_ARTIST_PATTERN)
    worship_titles = catalog["track_name"].str.contains(WORSHIP_TITLE_PATTERN)
    regional.append(catalog.loc[worship_credits | worship_titles].assign(genre="Worship"))
    for subset in regional:
        subset["genre"] = subset["genre"].astype(TEXT_DTYPE)
    extra = pd.concat(regional, ignore_index=True).drop_duplicates(
        ["track_id", "genre"], keep="first", ignore_index=True,
    )
    overlap = catalog[catalog["genre"].isin(extra["genre"].unique())]
    existing = pd.MultiIndex.from_frame(overlap[["track_id", "genre"]])
    extra = extra.loc[~pd.MultiIndex.from_frame(extra[["track_id", "genre"]]).isin(existing)]
    catalog = pd.concat([catalog, extra], ignore_index=True)
    regional_ids = catalog.loc[catalog["genre"].isin(REGIONAL_GENRES), "track_id"].unique()
    catalog["regional_track"] = pc.is_in(
        pa.array(catalog["track_id"]), value_set=pa.array(regional_ids),
    ).to_numpy(zero_copy_only=False)
    worship_ids = catalog.loc[catalog["genre"].isin(WORSHIP_GENRES), "track_id"].unique()
    catalog["worship_track"] = pc.is_in(
        pa.array(catalog["track_id"]), value_set=pa.array(worship_ids),
    ).to_numpy(zero_copy_only=False)
    return catalog


def recommend(
    catalog: pd.DataFrame,
    mood: str,
    genres: list[str],
    length: int,
    discovery: int,
    *,
    affinity_model: pd.DataFrame | None = None,
    similar_artists: tuple[str, ...] = (),
    only_artists: tuple[str, ...] = (),
    excluded_genres: tuple[str, ...] = (),
    adjustments: dict[str, float] | None = None,
    excluded_track_ids: tuple[str, ...] = (),
    separate_regional: bool = False,
) -> pd.DataFrame:
    """Blend audio-feature distance, co-listening affinity, and popularity."""
    if length < 1 or not 0 <= discovery <= 100:
        raise ValueError("Choose a positive length and discovery between 0 and 100.")
    if "catalog_artist_key" not in catalog:
        catalog = catalog.assign(catalog_artist_key=catalog["artist_name"].map(artist_key))
    pool = catalog[catalog["genre"].isin(genres)] if genres else catalog
    seed_keys = {artist_key(artist) for artist in similar_artists}
    if not only_artists and not WORSHIP_GENRES.intersection(genres):
        if "worship_track" in catalog:
            worship = catalog["worship_track"]
        else:
            tagged = catalog.loc[catalog["genre"].isin(WORSHIP_GENRES), "track_id"]
            worship = catalog["track_id"].isin(tagged)
        worship_seed = seed_keys and worship[catalog["catalog_artist_key"].isin(seed_keys)].mean() >= 0.5
        if not worship_seed:
            pool = pool.loc[~worship.reindex(pool.index)]
    if separate_regional and not only_artists:
        opted_in = REGIONAL_GENRES.intersection(genres)
        if seed_keys:
            seed_genres = catalog.loc[catalog["catalog_artist_key"].isin(seed_keys), "genre"]
            opted_in = opted_in.union(REGIONAL_GENRES.intersection(seed_genres))
        if opted_in and not genres:
            pool = pool[pool["genre"].isin(opted_in)]
        else:
            if "regional_track" in pool:
                regional = pool["regional_track"]
            else:
                tagged_ids = catalog.loc[catalog["genre"].isin(REGIONAL_GENRES), "track_id"]
                regional = pool["track_id"].isin(tagged_ids)
            if opted_in:
                allowed_ids = catalog.loc[catalog["genre"].isin(opted_in), "track_id"].unique()
                regional = regional & ~pool["track_id"].isin(allowed_ids)
            pool = pool[~regional]
    if excluded_track_ids:
        pool = pool[~pool["track_id"].isin(excluded_track_ids)]
    if excluded_genres:
        excluded_ids = catalog.loc[catalog["genre"].isin(excluded_genres), "track_id"]
        pool = pool[~pool["track_id"].isin(excluded_ids)]
    if only_artists:
        pool = pool[pool["catalog_artist_key"].isin(map(artist_key, only_artists))]
    targets = pd.Series(MOODS[mood], index=FEATURES)
    weights = pd.Series(WEIGHTS, index=FEATURES)
    if mood == "Any" and not similar_artists:
        weights.loc[~weights.index.isin(adjustments or {})] = 0
    if similar_artists:
        exemplars = (
            catalog[catalog["catalog_artist_key"].isin(seed_keys)]
            .sort_values("popularity", ascending=False)
            .drop_duplicates("track_id")
            .groupby("catalog_artist_key").head(20)
        )
        if not exemplars.empty:
            profile = exemplars.groupby("catalog_artist_key")[list(FEATURES)].median().mean()
            targets = profile if mood == "Any" else 0.55 * targets + 0.45 * profile
        if not only_artists:
            pool = pool[~pool["catalog_artist_key"].isin(seed_keys)]
    for feature, value in (adjustments or {}).items():
        targets[feature] = value
    weight_total = weights.sum()
    if weight_total:
        delta = pool[list(FEATURES)].to_numpy(dtype=np.float32) - targets.to_numpy(dtype=np.float32)
        distance = np.square(delta) @ weights.to_numpy(dtype=np.float32)
        content = 1 - np.sqrt(distance / weight_total)
    else:
        content = np.ones(len(pool), dtype=np.float32)
    score = content
    if similar_artists and affinity_model is not None:
        affinity = artist_affinity(affinity_model, list(similar_artists))
        if not affinity.empty:
            co_listening = pool["catalog_artist_key"].map(affinity).fillna(0).to_numpy()
            score = (1 - COLLABORATIVE_WEIGHT) * content + COLLABORATIVE_WEIGHT * co_listening
    familiarity = (50 - discovery) / 50
    if not genres and not similar_artists and not only_artists and discovery == 50:
        familiarity = 0.25
    scores = score + 0.17 * familiarity * pool["popularity"].to_numpy() / 100
    if not genres and not similar_artists and not only_artists:
        scores -= 0.035 * pool["genre"].eq(UNTAGGED).to_numpy()
    order = np.argsort(-scores, kind="stable")
    ranked_ids = pool["track_id"].iloc[order]
    order = order[~ranked_ids.duplicated().to_numpy()]
    first_per_artist = ~pool["catalog_artist_key"].iloc[order].duplicated().to_numpy()
    if first_per_artist.sum() >= length:
        order = order[first_per_artist][:length]
    ranking = pool.iloc[order].assign(score=scores[order])
    ranking = ranking.assign(
        artist_key=ranking["catalog_artist_key"],
        title_key=ranking["track_name"].str.strip().str.casefold(),
    ).drop_duplicates(["artist_key", "title_key"])
    rounds = ranking.groupby("artist_key", sort=False).cumcount()
    return ranking.assign(artist_round=rounds).sort_values(
        "artist_round", kind="stable"
    ).head(length)


def playlist_csv(tracks: pd.DataFrame) -> bytes:
    export = tracks[["track_name", "artist_name", "genre", "track_id"]].copy()
    for column in ("track_name", "artist_name", "genre"):
        values = export[column]
        formula_like = values.str.match(r"^[\t\r\n]|^\s*[=+@-]")
        export.loc[formula_like, column] = "'" + values[formula_like]
    export["spotify_url"] = "https://open.spotify.com/track/" + export["track_id"]
    return export.drop(columns="track_id").to_csv(index=False).encode("utf-8-sig")
