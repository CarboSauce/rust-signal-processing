#!/usr/bin/env python3
"""Compare RGB histograms in JSON files using OpenCV's K-Nearest Neighbors."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def load_histogram(path: Path, norm_type: int) -> tuple[str, np.ndarray]:
    """Load a histogram JSON file and return (label, normalized float32 vector)."""
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    hist = data["histogram"]
    vec = np.concatenate(
        [
            np.asarray(hist["red"], dtype=np.float32),
            np.asarray(hist["green"], dtype=np.float32),
            np.asarray(hist["blue"], dtype=np.float32),
        ]
    )
    normalized = cv2.normalize(vec, None, alpha=1.0, norm_type=norm_type).flatten()
    label = f"{path.name} ({data.get('source', 'unknown')})"
    return label, normalized


def find_neighbors(
    query: np.ndarray,
    train_samples: np.ndarray,
    candidate_names: list[str],
    k: int,
    norm_type: int,
) -> list[tuple[str, float]]:
    """Find the K nearest neighbors for a query histogram using OpenCV BFMatcher."""
    matcher = cv2.BFMatcher(norm_type)
    matches = matcher.knnMatch(query.reshape(1, -1), train_samples, k=k)[0]
    return [(candidate_names[m.trainIdx], float(m.distance)) for m in matches]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Test JSON histograms for similarity using OpenCV K-Nearest Neighbors."
    )
    parser.add_argument(
        "--dir",
        type=Path,
        default=Path("out"),
        help="Directory containing *_hist.json files (default: out)",
    )
    parser.add_argument(
        "-k",
        type=int,
        default=3,
        help="Number of nearest neighbors to return (default: 3)",
    )
    parser.add_argument(
        "--query",
        type=Path,
        default=None,
        help="Optional single histogram JSON to query against the directory",
    )
    parser.add_argument(
        "--norm",
        choices=("l1", "l2"),
        default="l1",
        help="Histogram normalization before KNN distance (default: l1)",
    )
    args = parser.parse_args()

    norm_type = cv2.NORM_L1 if args.norm == "l1" else cv2.NORM_L2
    files = sorted(args.dir.glob("*.json"))
    if not files:
        raise SystemExit(f"No JSON files found in {args.dir}")

    entries = [load_histogram(p, norm_type) for p in files]
    names = [name for name, _ in entries]
    vectors = np.vstack([vec for _, vec in entries])

    if args.query is not None:
        query_name, query_vec = load_histogram(args.query, norm_type)
        k = min(args.k, len(names))
        print(f"Query: {query_name}")
        for rank, (match_name, dist) in enumerate(
            find_neighbors(query_vec, vectors, names, k, norm_type), start=1
        ):
            print(f"  {rank}. {match_name}  (dist={dist:.6f})")
        return

    if len(names) < 2:
        raise SystemExit("Need at least 2 histograms for leave-one-out comparison.")

    k = min(args.k, len(names) - 1)
    for i, (query_name, query_vec) in enumerate(entries):
        mask = np.arange(len(names)) != i
        other_names = [names[j] for j in range(len(names)) if j != i]
        print(f"{query_name}:")
        for rank, (match_name, dist) in enumerate(
            find_neighbors(query_vec, vectors[mask], other_names, k, norm_type),
            start=1,
        ):
            print(f"  {rank}. {match_name}  (dist={dist:.6f})")


if __name__ == "__main__":
    main()
