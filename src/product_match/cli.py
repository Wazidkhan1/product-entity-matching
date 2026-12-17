"""Explicit commands for preparation, training, evaluation, and inference."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from product_match.data import (
    audit_dataset,
    load_split,
    prepare_demo,
    prepare_wdc,
    verified_manifest,
)
from product_match.evaluation import evaluate_run, write_comparison
from product_match.experiments import download_model, fit_baseline, run_experiment, train_embedding
from product_match.inference import CatalogueIndex, build_index, match_pair
from product_match.io import read_json, read_jsonl, write_jsonl
from product_match.mining import mine_triplets
from product_match.models import EmbeddingMatcher, load_matcher


def parser() -> argparse.ArgumentParser:
    main = argparse.ArgumentParser(description="Train and evaluate product entity matchers")
    commands = main.add_subparsers(dest="command", required=True)
    demo = commands.add_parser("prepare-demo", help="Create labelled synthetic wiring fixtures")
    demo.add_argument("--output", default="data/prepared/demo")
    demo.add_argument("--seed", type=int, default=42)
    wdc = commands.add_parser("prepare-wdc", help="Download and import official unseen WDC splits")
    wdc.add_argument("--raw", default="data/raw")
    wdc.add_argument("--output", default="data/prepared/wdc-small")
    wdc.add_argument("--size", choices=["small", "medium", "large"], default="small")
    wdc.add_argument("--hardness", type=int, choices=[20, 50, 80], default=80)
    audit = commands.add_parser("audit")
    audit.add_argument("--data", required=True)
    run = commands.add_parser("run", help="Controlled experiment; test only after all training")
    run.add_argument("--config", required=True)
    baseline = commands.add_parser("baseline")
    baseline.add_argument("--data", required=True)
    baseline.add_argument("--output", required=True)
    baseline.add_argument("--kind", choices=["fuzzy", "features", "tfidf"], required=True)
    baseline.add_argument("--seed", type=int, default=42)
    baseline.add_argument("--min-precision", type=float)
    download = commands.add_parser("download-model")
    download.add_argument("--model", default="sentence-transformers/paraphrase-MiniLM-L3-v2")
    download.add_argument("--revision", default="main")
    download.add_argument("--output", default="artifacts/base-model")
    mine = commands.add_parser("mine", help="Mine from training data only")
    mine.add_argument("--data", required=True)
    mine.add_argument("--model-path", required=True)
    mine.add_argument("--output", required=True)
    mine.add_argument("--mode", choices=["random", "hard"], default="hard")
    mine.add_argument("--seed", type=int, default=42)
    mine.add_argument("--max-length", type=int, default=128)
    mine.add_argument("--device", default="cpu")
    train = commands.add_parser("train")
    train.add_argument("--config", required=True)
    train.add_argument("--triplets", required=True)
    train.add_argument("--output", required=True)
    train.add_argument("--mode", choices=["random", "hard"], required=True)
    evaluate = commands.add_parser("evaluate")
    evaluate.add_argument("--data", required=True)
    evaluate.add_argument("--run", required=True)
    evaluate.add_argument("--device", default="cpu")
    evaluate.add_argument("--no-retrieval", action="store_true")
    compare = commands.add_parser("compare")
    compare.add_argument("--runs", nargs="+", required=True)
    compare.add_argument("--output", required=True)
    predict = commands.add_parser("predict")
    predict.add_argument("--run", required=True)
    predict.add_argument(
        "--input", required=True, help="JSON file containing left and right products"
    )
    predict.add_argument("--device", default="cpu")
    index = commands.add_parser("index")
    index.add_argument("--run", required=True)
    index.add_argument("--products", required=True)
    index.add_argument("--output", required=True)
    index.add_argument("--device", default="cpu")
    search = commands.add_parser("search")
    search.add_argument("--run", required=True)
    search.add_argument("--index", required=True)
    search.add_argument("--input", required=True, help="JSON product object")
    search.add_argument("--k", type=int, default=5)
    search.add_argument("--device", default="cpu")
    search.add_argument("--exclude-offer-id")
    serve = commands.add_parser("serve")
    serve.add_argument("--run", required=True)
    serve.add_argument("--index")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument("--device", default="cpu")
    return main


def main() -> None:
    args = parser().parse_args()
    command = args.command
    try:
        if command == "prepare-demo":
            result = prepare_demo(args.output, args.seed)
        elif command == "prepare-wdc":
            result = prepare_wdc(args.raw, args.output, args.size, args.hardness)
        elif command == "audit":
            result = audit_dataset(args.data)
        elif command == "run":
            result = run_experiment(args.config)
        elif command == "baseline":
            result = fit_baseline(args.data, args.output, args.kind, args.seed, args.min_precision)
        elif command == "download-model":
            result = download_model(args.model, args.output, args.revision)
        elif command == "mine":
            verified_manifest(args.data)
            products, pairs = load_split(args.data, "train")
            model = EmbeddingMatcher(
                str(Path(args.model_path).resolve()), device=args.device, max_length=args.max_length
            )
            ids = sorted(products)
            triplets = mine_triplets(
                products, pairs, model.encode([products[i] for i in ids]), ids, args.mode, args.seed
            )
            write_jsonl(args.output, triplets)
            result = {"triplets": len(triplets), "mode": args.mode, "split": "train"}
        elif command == "train":
            config = read_json(args.config)
            result = train_embedding(
                config["data"],
                args.output,
                config["model_path"],
                config,
                read_jsonl(args.triplets),
                args.mode,
            )
        elif command == "evaluate":
            result = evaluate_run(args.data, args.run, args.device, not args.no_retrieval)
            result.pop("pr_curve", None)
        elif command == "compare":
            result = write_comparison(args.runs, args.output)
        elif command == "predict":
            model = load_matcher(args.run, args.device)
            operating_point = read_json(Path(args.run) / "operating_point.json")
            row = read_json(args.input)
            result = match_pair(model, operating_point["threshold"], row["left"], row["right"])
        elif command == "index":
            result = build_index(args.run, args.products, args.output, args.device)
        elif command == "search":
            model = load_matcher(args.run, args.device)
            metadata = read_json(Path(args.run) / "metadata.json")
            index = CatalogueIndex(args.index, metadata)
            result = index.search(model, read_json(args.input), args.k, args.exclude_offer_id)
        elif command == "serve":
            import uvicorn

            from product_match.api import create_app

            uvicorn.run(
                create_app(args.run, args.index, args.device), host=args.host, port=args.port
            )
            return
        else:
            raise ValueError(f"Unknown command: {command}")
    except (ValueError, FileNotFoundError, KeyError) as exc:
        raise SystemExit(f"Error: {exc}") from exc
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
