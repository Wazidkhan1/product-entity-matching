"""Pair scoring and reusable embedding catalogue indexes."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from product_match.io import read_json, read_jsonl, sha256, write_json, write_jsonl
from product_match.models import EmbeddingMatcher, load_matcher
from product_match.schema import Pair, Product


def input_product(row: dict, offer_id: str) -> Product:
    return Product.from_dict({**row, "offer_id": offer_id, "entity_id": "inference-only"})


def match_pair(model, threshold: float, left: dict, right: dict) -> dict:
    products = {"left": input_product(left, "left"), "right": input_product(right, "right")}
    score = float(model.score_pairs(products, [Pair("left", "right", 0)])[0])
    if not np.isfinite(score):
        raise ValueError("Model returned a non-finite score")
    return {
        "match": bool(score >= threshold),
        "score": score,
        "threshold": threshold,
        "score_note": "Model score; not a calibrated probability",
    }


def build_index(
    run: str | Path, products_path: str | Path, output: str | Path, device: str = "cpu"
) -> dict:
    output, run = Path(output), Path(run)
    if output.exists() and any(output.iterdir()):
        raise ValueError("Index output must be a new or empty directory")
    model = load_matcher(run, device)
    if not isinstance(model, EmbeddingMatcher):
        raise ValueError("Catalogue indexing requires an embedding model run")
    products = [Product.from_dict(row) for row in read_jsonl(products_path)]
    if not products or len({p.offer_id for p in products}) != len(products):
        raise ValueError("Catalogue must have nonempty, unique offer IDs")
    vectors = model.encode(products).astype(np.float32)
    output.mkdir(parents=True, exist_ok=True)
    np.save(output / "embeddings.npy", vectors, allow_pickle=False)
    write_jsonl(output / "products.jsonl", (p.to_dict() for p in products))
    model_metadata = read_json(run / "metadata.json")
    metadata = {
        "offers": len(products),
        "dimensions": vectors.shape[1],
        "model_sha256": model_metadata["model_sha256"],
        "max_length": model_metadata["max_length"],
        "embeddings_sha256": sha256(output / "embeddings.npy"),
        "products_sha256": sha256(output / "products.jsonl"),
        "algorithm": "exact cosine; linear scan with memory-mapped vectors",
    }
    write_json(output / "index.json", metadata)
    return metadata


class CatalogueIndex:
    def __init__(self, path: str | Path, model_metadata: dict):
        path = Path(path)
        self.metadata = read_json(path / "index.json")
        if (
            self.metadata["model_sha256"] != model_metadata["model_sha256"]
            or self.metadata["max_length"] != model_metadata["max_length"]
        ):
            raise ValueError("Catalogue index was built with a different model or token length")
        for name, key in (
            ("embeddings.npy", "embeddings_sha256"),
            ("products.jsonl", "products_sha256"),
        ):
            if sha256(path / name) != self.metadata[key]:
                raise ValueError(f"Corrupt index artifact: {name}")
        self.products = [Product.from_dict(row) for row in read_jsonl(path / "products.jsonl")]
        self.vectors = np.load(path / "embeddings.npy", mmap_mode="r", allow_pickle=False)
        if (
            self.vectors.ndim != 2
            or len(self.vectors) != len(self.products)
            or self.vectors.shape[1] != self.metadata["dimensions"]
            or not np.isfinite(self.vectors).all()
        ):
            raise ValueError("Invalid catalogue embedding shape or values")

    def search(
        self, model: EmbeddingMatcher, query: dict, k: int = 5, exclude_offer_id: str | None = None
    ) -> list[dict]:
        if not 1 <= k <= 100:
            raise ValueError("k must be between 1 and 100")
        query_product = input_product(query, "query")
        vector = model.encode([query_product])[0]
        scores = self.vectors @ vector
        eligible = [
            i for i, product in enumerate(self.products) if product.offer_id != exclude_offer_id
        ]
        ranking = sorted(eligible, key=lambda i: (-float(scores[i]), self.products[i].offer_id))[:k]
        return [
            {
                "offer_id": self.products[i].offer_id,
                "title": self.products[i].title,
                "brand": self.products[i].brand,
                "score": float(scores[i]),
            }
            for i in ranking
        ]
