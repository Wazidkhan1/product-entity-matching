"""Training artifacts, transformer optimisation, and controlled experiment runs."""

from __future__ import annotations

import copy
import math
import random
import time
from pathlib import Path

import joblib
import numpy as np

from product_match.data import load_split, verified_manifest
from product_match.evaluation import evaluate_run, write_comparison
from product_match.io import (
    configure_model_cache,
    environment,
    read_json,
    seed_everything,
    sha256,
    write_json,
    write_jsonl,
)
from product_match.metrics import choose_threshold, classification_metrics
from product_match.mining import mine_triplets
from product_match.models import BASELINES, EmbeddingMatcher


def validate_config(config: dict) -> None:
    for key in ("data", "output", "seed"):
        if key not in config:
            raise ValueError(f"Config requires {key}")
    if type(config["seed"]) is not int or config["seed"] < 0:
        raise ValueError("seed must be a non-negative integer")
    baselines = config.get("baselines", ["fuzzy", "features", "tfidf"])
    if len(baselines) != len(set(baselines)) or any(kind not in BASELINES for kind in baselines):
        raise ValueError("baselines must contain distinct supported model names")
    precision = config.get("min_precision")
    if precision is not None and not 0 < precision <= 1:
        raise ValueError("min_precision must be in (0, 1]")
    if not config.get("neural", True):
        if not baselines:
            raise ValueError("Experiment must include at least one model")
        return
    for key in (
        "model",
        "device",
        "epochs",
        "batch_size",
        "max_length",
        "threads",
        "learning_rate",
        "weight_decay",
        "margin",
    ):
        if key not in config:
            raise ValueError(f"Neural config requires {key}")
    for key in ("epochs", "batch_size", "max_length", "threads"):
        if type(config[key]) is not int or config[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    for key in ("learning_rate", "margin"):
        if (
            not isinstance(config[key], (int, float))
            or not math.isfinite(config[key])
            or (config[key] <= 0)
        ):
            raise ValueError(f"{key} must be finite and positive")
    if not math.isfinite(config["weight_decay"]) or config["weight_decay"] < 0:
        raise ValueError("weight_decay must be finite and non-negative")
    if config.get("max_triplets") is not None and (
        type(config["max_triplets"]) is not int or config["max_triplets"] < 1
    ):
        raise ValueError("max_triplets must be null or a positive integer")
    modes = config.get("negative_modes", ["random", "hard"])
    if len(modes) != len(set(modes)) or any(mode not in ("random", "hard") for mode in modes):
        raise ValueError("negative_modes must contain distinct random/hard values")


def _verified_base_model(path: str | Path) -> dict:
    path = Path(path)
    provenance = read_json(path / "source.json")
    if sha256(path / "model.safetensors") != provenance["weights_sha256"]:
        raise ValueError("Base model checksum differs from recorded download")
    return provenance


def _new_run(output: str | Path) -> Path:
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"Run directory is not empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    return output


def _freeze_validation(data, output, model, min_precision=None) -> dict:
    products, pairs = load_split(data, "validation")
    scores = model.score_pairs(products, pairs)
    operating_point = {
        **choose_threshold([p.label for p in pairs], scores, min_precision),
        "selected_on": "validation",
    }
    write_json(output / "operating_point.json", operating_point)
    metrics = classification_metrics([p.label for p in pairs], scores, operating_point["threshold"])
    write_json(output / "validation_metrics.json", metrics)
    return metrics


def fit_baseline(data, output, kind: str, seed: int = 42, min_precision=None) -> dict:
    if kind not in BASELINES:
        raise ValueError(f"Unknown baseline: {kind}")
    manifest = verified_manifest(data)
    output = _new_run(output)
    products, pairs = load_split(data, "train")
    model = BASELINES[kind](seed) if kind == "features" else BASELINES[kind]()
    started = time.perf_counter()
    model.fit(products, pairs)
    joblib.dump(model, output / "model.joblib")
    metrics = _freeze_validation(data, output, model, min_precision)
    write_json(
        output / "metadata.json",
        {
            "name": kind,
            "model_kind": kind,
            "seed": seed,
            "dataset_fingerprint": manifest["dataset_fingerprint"],
            "fit_seconds": time.perf_counter() - started,
            "model_sha256": sha256(output / "model.joblib"),
            **environment(),
        },
    )
    return metrics


def download_model(model_name: str, output: str | Path, revision: str = "main") -> dict:
    configure_model_cache()
    from huggingface_hub import HfApi, snapshot_download

    # Resolve mutable refs once. Subsequent runs reuse a recorded immutable commit.
    commit = HfApi().model_info(model_name, revision=revision).sha
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        model_name,
        revision=commit,
        local_dir=output,
        allow_patterns=[
            "config.json",
            "modules.json",
            "sentence_bert_config.json",
            "config_sentence_transformers.json",
            "model.safetensors",
            "tokenizer.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
            "vocab.txt",
            "1_Pooling/config.json",
            "2_Normalize/config.json",
            "README.md",
        ],
    )
    provenance = {
        "model": model_name,
        "resolved_revision": commit,
        "weights_sha256": sha256(output / "model.safetensors"),
    }
    write_json(output / "source.json", provenance)
    return provenance


def pretrained_run(data, output, model_path, config) -> tuple[dict, EmbeddingMatcher]:
    manifest = verified_manifest(data)
    provenance = _verified_base_model(model_path)
    output = _new_run(output)
    model = EmbeddingMatcher(
        str(Path(model_path).resolve()),
        device=config["device"],
        batch_size=config["batch_size"],
        max_length=config["max_length"],
        threads=config["threads"],
    )
    model.model.save_pretrained(str(output / "model"), safe_serialization=True)
    metrics = _freeze_validation(data, output, model, config.get("min_precision"))
    write_json(
        output / "metadata.json",
        {
            "name": "pretrained",
            "model_kind": "embedding",
            "checkpoint": "model",
            "max_length": config["max_length"],
            "threads": config["threads"],
            "dataset_fingerprint": manifest["dataset_fingerprint"],
            "base_model": provenance,
            "model_sha256": sha256(output / "model/model.safetensors"),
            **environment(),
        },
    )
    return metrics, model


def train_embedding(
    data, output, model_path, config: dict, triplets: list[dict], mode: str
) -> dict:
    import torch
    import torch.nn.functional as functional

    validate_config(config)
    provenance = _verified_base_model(model_path)
    manifest = verified_manifest(data)
    output = _new_run(output)
    products, _ = load_split(data, "train")
    # Validate provenance even when called independently from the orchestrator.
    for item in triplets:
        if any(item[key] not in products for key in ("anchor_id", "positive_id", "negative_id")):
            raise ValueError("Mining artifact includes an offer outside training")
        a, p, n = (products[item[key]] for key in ("anchor_id", "positive_id", "negative_id"))
        if a.entity_id != p.entity_id or a.entity_id == n.entity_id:
            raise ValueError("Invalid training triplet identity labels")
    if not triplets:
        raise ValueError("Cannot train without triplets")
    seed = config["seed"]
    seed_everything(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    model = EmbeddingMatcher(
        str(Path(model_path).resolve()),
        device=config["device"],
        batch_size=config["batch_size"],
        max_length=config["max_length"],
        threads=config["threads"],
    )
    rng = random.Random(seed)
    triplets = list(triplets)
    rng.shuffle(triplets)
    if config.get("max_triplets"):
        triplets = triplets[: config["max_triplets"]]
    write_jsonl(output / "training_triplets.jsonl", triplets)
    write_json(output / "config.json", config)
    optimizer = torch.optim.AdamW(
        model.model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"]
    )
    steps_per_epoch = math.ceil(len(triplets) / config["batch_size"])
    total_steps = steps_per_epoch * config["epochs"]
    warmup = max(1, int(total_steps * 0.1))

    def schedule(step):
        if step < warmup:
            return (step + 1) / warmup
        return max(0.0, (total_steps - step) / max(1, total_steps - warmup))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
    history, best_key, best_epoch, steps = [], (-1.0, -1.0), 0, 0
    started = time.perf_counter()
    for epoch in range(config["epochs"]):
        model.model.train()
        rng.shuffle(triplets)
        losses = []
        for start in range(0, len(triplets), config["batch_size"]):
            batch = triplets[start : start + config["batch_size"]]
            # A single forward pass keeps dropout/gradient handling conventional.
            texts = [
                products[item[key]].text()
                for key in ("anchor_id", "positive_id", "negative_id")
                for item in batch
            ]
            tokenized = {
                key: value.to(model.model.device)
                for key, value in model.model.tokenize(texts).items()
            }
            vectors = functional.normalize(model.model(tokenized)["sentence_embedding"], dim=1)
            anchors, positives, negatives = vectors.chunk(3)
            positive_score = (anchors * positives).sum(dim=1)
            negative_score = (anchors * negatives).sum(dim=1)
            # Cosine triplet margin. No implicit in-batch negatives, so aliases of
            # the same product can never be falsely treated as negatives.
            loss = functional.relu(config["margin"] + negative_score - positive_score).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            losses.append(float(loss.detach().cpu()))
            steps += 1
        model.model.eval()
        metrics = _freeze_validation(data, output, model, config.get("min_precision"))
        entry = {
            "epoch": epoch + 1,
            "mean_triplet_loss": float(np.mean(losses)),
            "validation": metrics,
            "elapsed_seconds": time.perf_counter() - started,
        }
        history.append(entry)
        write_json(output / "history.json", history)
        print(
            f"{mode}: epoch {epoch + 1}/{config['epochs']} loss={np.mean(losses):.4f} "
            f"validation AP={metrics['average_precision']:.4f} F1={metrics['f1']:.4f}",
            flush=True,
        )
        key = (metrics["average_precision"], metrics["f1"])
        if key > best_key:
            best_key, best_epoch = key, epoch + 1
            model.model.save_pretrained(str(output / "model"), safe_serialization=True)
    # Restore the selected checkpoint and freeze its own validation operating point.
    del optimizer, scheduler, model
    best_model = EmbeddingMatcher(
        str((output / "model").resolve()),
        device=config["device"],
        batch_size=config["batch_size"],
        max_length=config["max_length"],
        threads=config["threads"],
    )
    metrics = _freeze_validation(data, output, best_model, config.get("min_precision"))
    initial_hash = sha256(Path(model_path) / "model.safetensors")
    trained_hash = sha256(output / "model/model.safetensors")
    if initial_hash == trained_hash:
        raise RuntimeError("Training did not change model weights")
    write_json(
        output / "metadata.json",
        {
            "name": f"finetuned_{mode}",
            "model_kind": "embedding",
            "checkpoint": "model",
            "dataset_fingerprint": manifest["dataset_fingerprint"],
            "seed": seed,
            "max_length": config["max_length"],
            "threads": config["threads"],
            "base_model": provenance,
            "initial_weights_sha256": initial_hash,
            "model_sha256": trained_hash,
            "selected_epoch": best_epoch,
            "selection_metric": "validation_average_precision",
            "training_triplets": len(triplets),
            "optimizer_steps": steps,
            "fit_seconds": time.perf_counter() - started,
            **environment(),
        },
    )
    return metrics


def run_experiment(config_path: str | Path) -> dict:
    config = read_json(config_path)
    validate_config(config)
    data = Path(config["data"])
    verified_manifest(data)
    output = _new_run(config["output"])
    seed_everything(config["seed"])
    write_json(output / "config.json", config)
    write_json(output / "environment.json", environment())
    runs = []
    for kind in config.get("baselines", ["fuzzy", "features", "tfidf"]):
        target = output / kind
        print(f"Fitting {kind} baseline", flush=True)
        fit_baseline(data, target, kind, config["seed"], config.get("min_precision"))
        runs.append(target)
    if config.get("neural", True):
        base = Path(config.get("model_path", "artifacts/base-model"))
        if not (base / "source.json").exists():
            download_model(config["model"], base, config.get("revision", "main"))
        source = _verified_base_model(base)
        if source["model"] != config["model"]:
            raise ValueError("Cached model identity does not match experiment config")
        revision = config.get("revision", "main")
        if len(revision) == 40 and revision != source["resolved_revision"]:
            raise ValueError("Cached model commit does not match requested revision")
        pretrained_target = output / "pretrained"
        print("Evaluating pretrained model on validation", flush=True)
        _, model = pretrained_run(data, pretrained_target, base, config)
        runs.append(pretrained_target)
        products, pairs = load_split(data, "train")
        ids = sorted(products)
        vectors = model.encode([products[key] for key in ids])
        del model
        for mode in config.get("negative_modes", ["random", "hard"]):
            print(f"Mining {mode} negatives from training only", flush=True)
            triplets = mine_triplets(
                products,
                pairs,
                vectors,
                ids,
                mode,
                config["seed"],
                config.get("negatives_per_positive", 1),
            )
            target = output / f"finetuned_{mode}"
            train_embedding(data, target, base, copy.deepcopy(config), triplets, mode)
            runs.append(target)
    # All checkpoints and operating points are frozen before any test scoring.
    for target in runs:
        print(f"Final test evaluation: {target.name}", flush=True)
        evaluate_run(
            data,
            target,
            config.get("device", "cpu"),
            retrieval=config.get("retrieval_evaluation", True),
        )
    return write_comparison(runs, output)
