"""Memory-bounded training-only hard-negative mining."""

from __future__ import annotations

import random
from collections import defaultdict

import numpy as np

from product_match.schema import Pair, Product


def mine_triplets(
    products: dict[str, Product],
    pairs: list[Pair],
    vectors: np.ndarray,
    ids: list[str],
    mode: str = "hard",
    seed: int = 42,
    negatives_per_positive: int = 1,
    chunk_size: int = 128,
) -> list[dict]:
    """Only known entity IDs define negatives; exclude every offer of the true entity."""
    if mode not in ("hard", "random") or negatives_per_positive < 1 or chunk_size < 1:
        raise ValueError("Invalid mining configuration")
    if len(ids) != len(set(ids)) or set(ids) != set(products):
        raise ValueError("Embedding IDs must cover the training products exactly")
    if vectors.ndim != 2 or len(vectors) != len(ids) or not np.isfinite(vectors).all():
        raise ValueError("Invalid mining embeddings")
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if np.any(norms < 1e-12):
        raise ValueError("Zero-length mining embedding")
    vectors = vectors / norms
    lookup = {key: index for index, key in enumerate(ids)}
    entities = np.array([products[key].entity_id for key in ids])
    positives = defaultdict(set)
    for pair in pairs:
        if pair.label:
            positives[pair.left_id].add(pair.right_id)
            positives[pair.right_id].add(pair.left_id)
    anchors = sorted(positives)
    rng, triplets = random.Random(seed), []
    for start in range(0, len(anchors), chunk_size):
        batch = anchors[start : start + chunk_size]
        scores = vectors[[lookup[key] for key in batch]] @ vectors.T if mode == "hard" else None
        for row, anchor in enumerate(batch):
            anchor_index = lookup[anchor]
            eligible = np.flatnonzero(entities != products[anchor].entity_id)
            if len(eligible) < negatives_per_positive:
                raise ValueError("Too few distinct-entity negative offers")
            if mode == "hard":
                order = np.argsort(-scores[row, eligible], kind="stable")
                negatives = eligible[order[:negatives_per_positive]].tolist()
            else:
                negatives = rng.sample(eligible.tolist(), negatives_per_positive)
            for positive in sorted(positives[anchor]):
                for negative_index in negatives:
                    triplets.append(
                        {
                            "anchor_id": anchor,
                            "positive_id": positive,
                            "negative_id": ids[negative_index],
                            "negative_similarity": float(
                                vectors[anchor_index] @ vectors[negative_index]
                            ),
                            "mining_mode": mode,
                        }
                    )
    if not triplets:
        raise ValueError("No positive training pairs available for triplet mining")
    return triplets
