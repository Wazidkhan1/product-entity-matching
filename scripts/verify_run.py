"""Independently verify a completed experiment without retraining or selecting models.

Run from the project directory after installation:
python scripts/verify_run.py --run artifacts/wdc-small-seed42 --data data/prepared/wdc-small
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

from product_match.data import load_split, verified_manifest
from product_match.io import read_json, read_jsonl, sha256, write_json
from product_match.metrics import classification_metrics


def verify(data: Path, run: Path) -> dict:
    manifest = verified_manifest(data)
    products, pairs = load_split(data, "test")
    expected = {(p.left_id, p.right_id): p for p in pairs}
    result = {"dataset_fingerprint": manifest["dataset_fingerprint"], "models": {}}
    for directory in sorted(run.iterdir()):
        if not directory.is_dir() or not (directory / "metadata.json").is_file():
            continue
        metadata = read_json(directory / "metadata.json")
        if metadata["dataset_fingerprint"] != manifest["dataset_fingerprint"]:
            raise ValueError("Model/data fingerprint mismatch")
        operating_point = read_json(directory / "operating_point.json")
        if operating_point["selected_on"] != "validation":
            raise ValueError("Unverified threshold provenance")
        rows = read_jsonl(directory / "test_predictions.jsonl")
        if len(rows) != len(expected) or len({(r["left_id"], r["right_id"]) for r in rows}) != len(
            rows
        ):
            raise ValueError("Incomplete or duplicate predictions")
        for row in rows:
            pair = expected[(row["left_id"], row["right_id"])]
            if pair.label != row["label"] or row["prediction"] != int(
                row["score"] >= operating_point["threshold"]
            ):
                raise ValueError("Prediction disagrees with source label or frozen threshold")
        recomputed = classification_metrics(
            [r["label"] for r in rows], [r["score"] for r in rows], operating_point["threshold"]
        )
        recorded = read_json(directory / "test_metrics.json")
        for key in ("precision", "recall", "f1", "average_precision", "roc_auc"):
            if not math.isclose(recomputed[key], recorded[key], abs_tol=1e-12):
                raise ValueError(f"Metric mismatch: {directory.name}/{key}")
        weights = directory / (
            "model/model.safetensors" if metadata["model_kind"] == "embedding" else "model.joblib"
        )
        if sha256(weights) != metadata["model_sha256"]:
            raise ValueError("Checkpoint digest mismatch")
        details = {"predictions_checked": len(rows), "checkpoint_checksum_verified": True}
        if directory.name.startswith("finetuned_"):
            import torch
            from safetensors import safe_open

            torch.set_num_threads(4)
            base = Path(read_json(run / "config.json")["model_path"]) / "model.safetensors"
            changed = 0
            with (
                safe_open(str(base), framework="pt") as initial,
                safe_open(str(weights), framework="pt") as trained,
            ):
                initial_keys, trained_keys = set(initial.keys()), set(trained.keys())
                omitted_buffers = initial_keys - trained_keys
                allowed_buffers = {"embeddings.position_ids", "embeddings.token_type_ids"}
                if trained_keys - initial_keys or omitted_buffers - allowed_buffers:
                    raise ValueError("Initial/trained checkpoint parameter names differ")
                for key in sorted(trained_keys):
                    changed += not torch.equal(initial.get_tensor(key), trained.get_tensor(key))
            if changed == 0:
                raise ValueError("Fine-tuned checkpoint has no changed parameter tensors")
            triplets = read_jsonl(directory / "training_triplets.jsonl")
            training, _ = load_split(data, "train")
            for triplet in triplets:
                anchor, positive, negative = [
                    training[triplet[key]] for key in ("anchor_id", "positive_id", "negative_id")
                ]
                if anchor.entity_id != positive.entity_id or anchor.entity_id == negative.entity_id:
                    raise ValueError("Invalid identity relation in saved training triplets")
            details.update(
                {
                    "changed_parameter_tensors": changed,
                    "omitted_nontrainable_legacy_buffers": sorted(omitted_buffers),
                    "triplets_checked": len(triplets),
                    "mean_initial_negative_similarity": sum(
                        t["negative_similarity"] for t in triplets
                    )
                    / len(triplets),
                }
            )
        result["models"][directory.name] = details
    if not result["models"]:
        raise ValueError("No completed model runs found")
    write_json(run / "verification.json", result)
    return result


if __name__ == "__main__":
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(verify(args.data, args.run), indent=2))
