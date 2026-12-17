"""Comparable string, feature, TF-IDF, and transformer matching scorers."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
from rapidfuzz import fuzz
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from product_match.io import read_json
from product_match.schema import Pair, Product, normalize, numeric_tokens

FEATURE_NAMES = [
    "title_ratio",
    "title_token_sort",
    "title_token_set",
    "title_token_jaccard",
    "description_ratio",
    "brand_equal",
    "brand_both_present",
    "numeric_jaccard",
    "numeric_both_present",
    "numeric_conflict",
    "price_similarity",
    "price_comparable",
]


def _jaccard(left: set, right: set) -> float:
    return len(left & right) / len(left | right) if left | right else 0.0


def pair_features(left: Product, right: Product) -> list[float]:
    a, b = normalize(left.title), normalize(right.title)
    brand_a, brand_b = normalize(left.brand), normalize(right.brand)
    numbers_a = numeric_tokens(a)
    numbers_b = numeric_tokens(b)
    comparable = bool(
        left.price and right.price and left.currency and left.currency == right.currency
    )
    price_similarity = (
        min(left.price, right.price) / max(left.price, right.price) if comparable else 0
    )
    return [
        fuzz.ratio(a, b) / 100,
        fuzz.token_sort_ratio(a, b) / 100,
        fuzz.token_set_ratio(a, b) / 100,
        _jaccard(set(a.split()), set(b.split())),
        fuzz.ratio(normalize(left.description)[:600], normalize(right.description)[:600]) / 100
        if left.description and right.description
        else 0,
        float(bool(brand_a and brand_b and brand_a == brand_b)),
        float(bool(brand_a and brand_b)),
        _jaccard(numbers_a, numbers_b),
        float(bool(numbers_a and numbers_b)),
        float(bool(numbers_a and numbers_b and numbers_a != numbers_b)),
        float(price_similarity),
        float(comparable),
    ]


class FuzzyMatcher:
    def fit(self, products: dict[str, Product], pairs: list[Pair]):
        return self

    def score_pairs(self, products: dict[str, Product], pairs: list[Pair]) -> np.ndarray:
        return np.array(
            [
                fuzz.token_sort_ratio(
                    normalize(products[p.left_id].title), normalize(products[p.right_id].title)
                )
                / 100
                for p in pairs
            ]
        )


class FeatureMatcher:
    def __init__(self, seed: int = 42):
        self.model = make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=2000, class_weight="balanced", random_state=seed),
        )

    def fit(self, products: dict[str, Product], pairs: list[Pair]):
        x = [pair_features(products[p.left_id], products[p.right_id]) for p in pairs]
        self.model.fit(x, [p.label for p in pairs])
        return self

    def score_pairs(self, products: dict[str, Product], pairs: list[Pair]) -> np.ndarray:
        x = [pair_features(products[p.left_id], products[p.right_id]) for p in pairs]
        return self.model.predict_proba(x)[:, 1]


class TfidfMatcher:
    def __init__(self):
        self.vectorizer = TfidfVectorizer(
            analyzer="char_wb", ngram_range=(3, 5), max_features=100_000, sublinear_tf=True
        )

    def fit(self, products: dict[str, Product], pairs: list[Pair]):
        self.vectorizer.fit([p.text() for p in products.values()])
        return self

    def score_pairs(self, products: dict[str, Product], pairs: list[Pair]) -> np.ndarray:
        left = self.vectorizer.transform([products[p.left_id].text() for p in pairs])
        right = self.vectorizer.transform([products[p.right_id].text() for p in pairs])
        return np.asarray(left.multiply(right).sum(axis=1)).ravel()

    def encode(self, products: list[Product]):
        return self.vectorizer.transform([p.text() for p in products])


class EmbeddingMatcher:
    def __init__(
        self,
        model_name: str,
        revision: str | None = None,
        device: str = "cpu",
        batch_size: int = 32,
        max_length: int = 128,
        threads: int = 4,
    ):
        from product_match.io import configure_model_cache

        configure_model_cache()
        import torch
        from sentence_transformers import SentenceTransformer

        torch.set_num_threads(threads)
        self.model = SentenceTransformer(
            model_name,
            revision=revision,
            device=device,
            model_kwargs={"use_safetensors": True},
            local_files_only=Path(model_name).is_dir(),
        )
        self.model.max_seq_length = max_length
        self.batch_size = batch_size

    def encode(self, products: list[Product]) -> np.ndarray:
        if not products:
            raise ValueError("Cannot encode an empty product list")
        return self.model.encode(
            [p.text() for p in products],
            batch_size=self.batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )

    def score_pairs(self, products: dict[str, Product], pairs: list[Pair]) -> np.ndarray:
        ids = sorted({p.left_id for p in pairs} | {p.right_id for p in pairs})
        vectors = self.encode([products[key] for key in ids])
        lookup = {key: index for index, key in enumerate(ids)}
        left = vectors[[lookup[p.left_id] for p in pairs]]
        right = vectors[[lookup[p.right_id] for p in pairs]]
        return np.einsum("ij,ij->i", left, right).astype(float)


BASELINES = {"fuzzy": FuzzyMatcher, "features": FeatureMatcher, "tfidf": TfidfMatcher}


def load_matcher(run: str | Path, device: str = "cpu"):
    run = Path(run)
    metadata = read_json(run / "metadata.json")
    from product_match.io import sha256

    weights = (
        run / "model/model.safetensors"
        if metadata["model_kind"] == "embedding"
        else (run / "model.joblib")
    )
    if sha256(weights) != metadata["model_sha256"]:
        raise ValueError("Saved model checksum mismatch")
    if metadata["model_kind"] == "embedding":
        checkpoint = metadata.get("checkpoint", "model")
        model_path = (run / checkpoint).resolve()
        return EmbeddingMatcher(
            str(model_path),
            device=device,
            max_length=metadata["max_length"],
            threads=metadata.get("threads", 4),
        )
    # joblib is only for locally generated, trusted artifacts.
    return joblib.load(run / "model.joblib")
