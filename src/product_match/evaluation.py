"""Frozen-threshold test evaluation, error slices, and catalogue retrieval."""

from __future__ import annotations

import csv
import os
import time
from pathlib import Path

import numpy as np
from scipy import sparse
from sklearn.metrics import precision_recall_curve
from sklearn.preprocessing import normalize as normalize_vectors

from product_match.data import load_split, verified_manifest
from product_match.io import read_json, read_jsonl, write_json, write_jsonl
from product_match.metrics import classification_metrics
from product_match.models import load_matcher
from product_match.schema import numeric_tokens


def retrieval_metrics(products, model, k_values=(1, 5, 10), chunk_size=128) -> dict:
    """Leave-one-offer-out retrieval within a split, excluding the query itself.

    This is a catalogue diagnostic, not the pairwise WDC benchmark protocol.
    Similarities are computed in chunks so no all-pairs NxN matrix is retained.
    """
    ids = sorted(products)
    vectors = model.encode([products[key] for key in ids])
    vectors = normalize_vectors(vectors)
    entities = np.array([products[key].entity_id for key in ids])
    counts = {entity: int(np.sum(entities == entity)) for entity in set(entities)}
    eligible = [i for i, entity in enumerate(entities) if counts[entity] > 1]
    if not eligible:
        return {"queries": 0}
    recalls = {k: [] for k in k_values}
    reciprocal_ranks = []
    for start in range(0, len(eligible), chunk_size):
        query_indices = eligible[start : start + chunk_size]
        similarities = vectors[query_indices] @ vectors.T
        if sparse.issparse(similarities):
            similarities = similarities.toarray()
        for row, query in enumerate(query_indices):
            similarities[row, query] = -np.inf
            ranking = np.argsort(-similarities[row], kind="stable")
            relevant = entities[ranking] == entities[query]
            # Self is excluded even if every other score is non-finite/zero.
            relevant[ranking == query] = False
            first = np.flatnonzero(relevant)[0]
            reciprocal_ranks.append(1 / (first + 1))
            for k in k_values:
                recalls[k].append(float(relevant[:k].sum() / (counts[entities[query]] - 1)))
    return {
        "protocol": "within-split leave-one-offer-out; self excluded",
        "queries": len(eligible),
        "catalogue_offers": len(ids),
        "mrr": float(np.mean(reciprocal_ranks)),
        **{f"recall@{k}": float(np.mean(value)) for k, value in recalls.items()},
    }


def _slice_metrics(products, pairs, scores, threshold) -> dict:
    masks = {
        "hard_negatives": np.array([p.is_hard_negative for p in pairs]),
        "missing_brand": np.array(
            [not products[p.left_id].brand or not products[p.right_id].brand for p in pairs]
        ),
        "numeric_token_difference": np.array(
            [
                bool(numeric_tokens(products[p.left_id].title))
                and bool(numeric_tokens(products[p.right_id].title))
                and numeric_tokens(products[p.left_id].title)
                != numeric_tokens(products[p.right_id].title)
                for p in pairs
            ]
        ),
    }
    labels = np.array([p.label for p in pairs])
    results = {}
    for name, mask in masks.items():
        if mask.any():
            result = classification_metrics(labels[mask], scores[mask], threshold)
            if name == "hard_negatives":
                result["false_positive_rate"] = result["confusion"]["fp"] / int(mask.sum())
            results[name] = result
    return results


def evaluate_run(
    data: str | Path, run: str | Path, device: str = "cpu", retrieval: bool = True
) -> dict:
    run = Path(run)
    manifest = verified_manifest(data)
    metadata = read_json(run / "metadata.json")
    if metadata["dataset_fingerprint"] != manifest["dataset_fingerprint"]:
        raise ValueError("Model and evaluation dataset fingerprints differ")
    operating_point = read_json(run / "operating_point.json")
    if operating_point.get("selected_on") != "validation":
        raise ValueError("Threshold must have been selected on validation data")
    products, pairs = load_split(data, "test")
    model = load_matcher(run, device)
    started = time.perf_counter()
    scores = model.score_pairs(products, pairs)
    elapsed = time.perf_counter() - started
    threshold = operating_point["threshold"]
    labels = [pair.label for pair in pairs]
    metrics = classification_metrics(labels, scores, threshold)
    metrics.update(
        {
            "model": metadata["name"],
            "synthetic": manifest["synthetic"],
            "dataset_fingerprint": manifest["dataset_fingerprint"],
            "split": "test",
            "threshold_selected_on": "validation",
            "score_seconds": elapsed,
            "pairs_per_second": len(pairs) / max(elapsed, 1e-9),
            "timing_note": "Includes split embedding, excludes model load; no warm-up",
            "slices": _slice_metrics(products, pairs, scores, threshold),
        }
    )
    if retrieval and hasattr(model, "encode"):
        metrics["retrieval"] = retrieval_metrics(products, model)
    rows = []
    for pair, score in zip(pairs, scores):
        predicted = int(score >= threshold)
        rows.append(
            {
                **pair.to_dict(),
                "score": float(score),
                "prediction": predicted,
                "left_title": products[pair.left_id].title,
                "right_title": products[pair.right_id].title,
            }
        )
    write_jsonl(run / "test_predictions.jsonl", rows)
    errors = [row for row in rows if row["prediction"] != row["label"]]
    errors.sort(key=lambda row: -abs(row["score"] - threshold))
    write_jsonl(run / "errors.jsonl", errors)
    precision, recall, _ = precision_recall_curve(labels, scores)
    # Bound report size while preserving the full prediction artifact.
    indices = np.unique(np.linspace(0, len(precision) - 1, min(200, len(precision))).astype(int))
    metrics["pr_curve"] = [
        {"precision": float(precision[i]), "recall": float(recall[i])} for i in indices
    ]
    write_json(run / "test_metrics.json", metrics)
    return metrics


def write_comparison(runs: list[str | Path], output: str | Path) -> dict:
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    results = [read_json(Path(run) / "test_metrics.json") for run in runs]
    if len({r["dataset_fingerprint"] for r in results}) != 1:
        raise ValueError("Cannot compare different datasets")
    fields = [
        "model",
        "precision",
        "recall",
        "f1",
        "average_precision",
        "roc_auc",
        "threshold",
        "pairs_per_second",
    ]
    with (output / "comparison.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        for result in results:
            writer.writerow({field: result[field] for field in fields})
    lines = [
        "# Product matching experiment",
        "",
        f"Dataset fingerprint: `{results[0]['dataset_fingerprint']}`",
        "",
        "All operating thresholds were frozen using validation data before test evaluation.",
        "Test products are entity-disjoint from training and validation.",
        "",
    ]
    if results[0]["synthetic"]:
        lines += ["**SYNTHETIC FIXTURE: these results do not establish real-world quality.**", ""]
    lines += [
        "| Model | Precision | Recall | F1 | Average precision |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for result in results:
        lines.append(
            f"| {result['model']} | {result['precision']:.4f} | "
            f"{result['recall']:.4f} | {result['f1']:.4f} | "
            f"{result['average_precision']:.4f} |"
        )
    lines += [
        "",
        "Average precision is a ranking metric; F1 uses the frozen validation threshold.",
        "Similarity and classifier scores are not calibrated match probabilities.",
        "Inspect each run's errors.jsonl and test_metrics.json for failure slices.",
        "Within-catalogue retrieval is a separate diagnostic from WDC pair classification.",
        "Timing is local CPU/GPU throughput, not an inference-service SLA.",
    ]
    markdown = "\n".join(lines) + "\n"
    (output / "REPORT.md").write_text(markdown, encoding="utf-8")
    os.environ.setdefault("MPLCONFIGDIR", str((Path.cwd() / ".cache/matplotlib").resolve()))
    from matplotlib.figure import Figure

    figure = Figure(figsize=(9, 5), layout="constrained")
    axes = figure.subplots()
    for result, run in zip(results, runs):
        prediction_file = Path(run) / "test_predictions.jsonl"
        if prediction_file.exists():
            predictions = read_jsonl(prediction_file)
            precision, recall, _ = precision_recall_curve(
                [p["label"] for p in predictions], [p["score"] for p in predictions]
            )
        else:
            precision = [p["precision"] for p in result["pr_curve"]]
            recall = [p["recall"] for p in result["pr_curve"]]
        axes.step(
            recall,
            precision,
            where="post",
            linewidth=1.5,
            label=f"{result['model']} (AP={result['average_precision']:.3f})",
        )
    prevalence = results[0]["positives"] / results[0]["n"]
    axes.axhline(
        prevalence,
        color="gray",
        linestyle="--",
        linewidth=1,
        label=f"Positive fraction ({prevalence:.3f})",
    )
    axes.set(
        xlabel="Recall",
        ylabel="Precision",
        xlim=(0, 1),
        ylim=(0, 1.02),
        title="Held-out product matching: precision–recall",
    )
    axes.grid(alpha=0.2)
    axes.legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=8)
    figure.savefig(output / "precision_recall.svg")
    figure.savefig(output / "precision_recall.png", dpi=160)
    write_json(output / "comparison.json", {"results": results})
    return {"report": str(output / "REPORT.md"), "models": len(results)}
