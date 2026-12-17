"""Export small, portable evidence; exclude checkpoints and benchmark records."""

import argparse
import shutil
from pathlib import Path


def export(run: Path, data: Path, output: Path) -> None:
    if output.exists() and any(output.iterdir()):
        raise ValueError("Export destination must be new or empty")
    output.mkdir(parents=True, exist_ok=True)
    for name in (
        "REPORT.md",
        "comparison.csv",
        "comparison.json",
        "precision_recall.svg",
        "precision_recall.png",
        "config.json",
        "environment.json",
        "verification.json",
    ):
        source = run / name
        if source.exists():
            shutil.copy2(source, output / name)
    shutil.copy2(data / "manifest.json", output / "dataset_manifest.json")
    for directory in sorted(run.iterdir()):
        if not directory.is_dir() or not (directory / "metadata.json").exists():
            continue
        target = output / directory.name
        target.mkdir()
        for name in (
            "metadata.json",
            "operating_point.json",
            "validation_metrics.json",
            "test_metrics.json",
            "history.json",
        ):
            if (directory / name).exists():
                shutil.copy2(directory / name, target / name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    export(args.run, args.data, args.output)
    print(f"Exported evidence to {args.output}")
