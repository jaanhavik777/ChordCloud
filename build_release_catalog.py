"""Pack a small supplement from explicitly selected catalog sources."""

import argparse
from pathlib import Path

from playlist import CATALOG_COLUMNS, CATALOG_PATH, GENRE_PICKS, RELEASE_CATALOG, load_catalog


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", nargs="+", type=Path, help="Catalog sources cleared for public redistribution")
    parser.add_argument("--per-genre", type=int, default=300, help="Maximum new tracks per advertised genre")
    parser.add_argument("--output", type=Path, default=RELEASE_CATALOG)
    args = parser.parse_args()
    if args.per_genre < 1:
        parser.error("--per-genre must be positive")
    if args.output.resolve() in {path.resolve() for path in (CATALOG_PATH, *args.sources)}:
        parser.error("The output must be separate from its sources")

    # Keep meaningful genre memberships where the base already has the track
    # under a different tag. Preserve variety before taking more from an artist.
    base = load_catalog(CATALOG_PATH)
    catalog = load_catalog(sources=(CATALOG_PATH, *args.sources))
    genres = tuple(dict.fromkeys(genre for group in GENRE_PICKS.values() for genre in group))
    base_ids = base.loc[base["genre"].isin(genres), ["genre", "track_id"]]
    candidates = catalog.loc[catalog["genre"].isin(genres)].merge(
        base_ids.assign(in_base=True), how="left", on=["genre", "track_id"],
    )
    candidates = candidates.loc[candidates["in_base"].isna()].sort_values(
        ["popularity", "track_id"], ascending=[False, True],
    )
    rounds = candidates.groupby(["genre", "catalog_artist_key"]).cumcount()
    supplement = candidates.assign(artist_round=rounds).sort_values(
        "artist_round", kind="stable",
    ).groupby("genre", sort=False).head(args.per_genre)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8", newline="") as output:
        supplement[list(CATALOG_COLUMNS)].to_csv(output, index=False)
    original = base_ids.groupby("genre").size()
    extra = supplement.groupby("genre").size()
    for genre in genres:
        print(f"{genre}: {original.get(genre, 0)} base + {extra.get(genre, 0)} supplemental")
    print(f"Wrote {len(supplement):,} genre-tagged rows to {args.output}")


if __name__ == "__main__":
    main()
