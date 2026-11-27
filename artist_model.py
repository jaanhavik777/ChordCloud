"""Artist co-listening model and leakage-free offline benchmark."""

import argparse
import json
from pathlib import Path
import re
import unicodedata

import numpy as np
import pandas as pd


DATA_DIR = Path(__file__).with_name("data")
MODEL_PATH = DATA_DIR / "artist_affinity.npz"
MATRIX_PATH = DATA_DIR / "lastfm-matrix-germany.csv"
COLLABORATIVE_WEIGHT = 0.32


def artist_key(name: str) -> str:
    normalized = unicodedata.normalize("NFKD", name.casefold())
    return "".join(char for char in normalized if char.isalnum())


def fit_affinity(matrix: np.ndarray) -> np.ndarray:
    """Estimate artist similarity with listener weighting and support shrinkage."""
    support = matrix.T @ matrix
    listener_weight = 1 / np.sqrt(np.maximum(matrix.sum(axis=1), 1))
    weighted = matrix * listener_weight[:, None]
    overlap = weighted.T @ weighted
    norms = np.sqrt(np.diag(overlap))
    similarity = overlap / np.maximum(norms[:, None] * norms, 1e-12)
    affinity = similarity * (support / (support + 8))
    np.fill_diagonal(affinity, 0)
    return affinity


def load_affinity(path: Path = MODEL_PATH) -> pd.DataFrame:
    with np.load(path, allow_pickle=False) as model:
        artists = model["artists"]
        return pd.DataFrame(model["affinity"], index=artists, columns=artists)


def artist_affinity(model: pd.DataFrame, seeds: list[str]) -> pd.Series:
    keys = list(dict.fromkeys(artist_key(seed) for seed in seeds))
    known = model.index.intersection(keys)
    if known.empty:
        return pd.Series(dtype=float)
    scores = model.loc[known].mean(axis=0)
    return scores / max(scores.max(), 1e-12)


def benchmark(matrix: np.ndarray, artist_features: np.ndarray, k: int = 10) -> dict:
    """Hide one artist per eligible listener before fitting any collaborative scores."""
    rng = np.random.default_rng(42)
    train = matrix.copy()
    users = np.flatnonzero(matrix.sum(axis=1) >= 2)
    if not users.size or k < 1:
        raise ValueError("Evaluation requires an eligible listener and a positive cutoff.")
    held_out = np.array([rng.choice(np.flatnonzero(matrix[user])) for user in users])
    train[users, held_out] = 0

    affinity = fit_affinity(train)
    norms = np.linalg.norm(artist_features, axis=1, keepdims=True)
    normalized = artist_features / np.maximum(norms, 1e-12)
    features_present = (norms > 0).ravel()
    audio_similarity = np.clip(normalized @ normalized.T, 0, 1)
    popularity = train.sum(axis=0)
    hits = dict.fromkeys(("popularity", "content", "collaborative", "hybrid"), 0)
    for user, target in zip(users, held_out):
        known = train[user] > 0
        collaborative = affinity[known].mean(axis=0)
        collaborative /= max(collaborative.max(), 1e-12)
        content = audio_similarity[known & features_present]
        content = content.mean(axis=0) if content.size else np.zeros(train.shape[1])
        hybrid = collaborative.copy()
        if content.any():
            hybrid[features_present] = (
                COLLABORATIVE_WEIGHT * collaborative[features_present]
                + (1 - COLLABORATIVE_WEIGHT) * content[features_present]
            )
        scores_by_method = (popularity, content, collaborative, hybrid)
        for method, scores in zip(hits, scores_by_method):
            ranking = np.argsort(-np.where(known, -np.inf, scores), kind="stable")[:k]
            hits[method] += int(target in ranking)
    return {
        "users": int(len(users)),
        "artists_with_audio_features": int(features_present.sum()),
        "metrics": {
            method: {
                f"hit_rate@{k}": count / len(users),
                f"precision@{k}": count / (k * len(users)),
                f"recall@{k}": count / len(users),
            }
            for method, count in hits.items()
        },
    }


def main() -> None:
    from playlist import CATALOG_PATH, FEATURES, load_catalog

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix", type=Path, default=MATRIX_PATH)
    parser.add_argument("--output", type=Path, default=MODEL_PATH)
    parser.add_argument("--evaluate-only", action="store_true")
    args = parser.parse_args()
    interactions = pd.read_csv(args.matrix, index_col="user")
    interactions.columns = interactions.columns.map(artist_key)
    interactions = interactions.T.groupby(level=0, sort=True).max().T
    matrix = interactions.gt(0).to_numpy(dtype=np.float64)

    catalog = load_catalog(CATALOG_PATH).drop_duplicates("track_id")
    catalog_keys = catalog["artist_name"].map(artist_key)
    artist_features = catalog.groupby(catalog_keys)[list(FEATURES)].median()
    artist_features = artist_features.reindex(interactions.columns).fillna(0)
    print(json.dumps(benchmark(matrix, artist_features.to_numpy()), indent=2))

    if args.evaluate_only:
        return
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output, artists=interactions.columns.to_numpy(dtype=str),
        affinity=fit_affinity(matrix).astype(np.float32),
    )


if __name__ == "__main__":
    main()
