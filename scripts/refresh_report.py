"""Regenerate diagnostic slices and plots from frozen predictions without model inference."""

import argparse
from pathlib import Path

import numpy as np

from product_match.data import load_split, verified_manifest
from product_match.evaluation import _slice_metrics, write_comparison
from product_match.io import read_json, read_jsonl, write_json
from product_match.schema import Pair


def refresh(data: Path, run: Path) -> dict:
    manifest = verified_manifest(data)
    products, _ = load_split(data, "test")
    config = read_json(run / "config.json")
    names = list(config.get("baselines", ["fuzzy", "features", "tfidf"]))
    if config.get("neural", True):
        names += ["pretrained"] + [
            f"finetuned_{mode}" for mode in config.get("negative_modes", ["random", "hard"])
        ]
    runs = [run / name for name in names]
    for directory in runs:
        metrics = read_json(directory / "test_metrics.json")
        if metrics["dataset_fingerprint"] != manifest["dataset_fingerprint"]:
            raise ValueError("Cannot refresh a report against different data")
        rows = read_jsonl(directory / "test_predictions.jsonl")
        pairs = [Pair.from_dict(row) for row in rows]
        metrics["slices"] = _slice_metrics(
            products, pairs, np.array([row["score"] for row in rows]), metrics["threshold"]
        )
        write_json(directory / "test_metrics.json", metrics)
    return write_comparison(runs, run)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    args = parser.parse_args()
    print(refresh(args.data, args.run))
