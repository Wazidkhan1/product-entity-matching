"""Package standalone source and small reports, excluding environments, data and weights."""

import os
import zipfile
from pathlib import Path

EXCLUDED = {
    ".tools",
    ".venv",
    ".cache",
    ".git",
    ".pytest_cache",
    ".ruff_cache",
    "__pycache__",
    "artifacts",
    "data",
    "build",
    "dist",
}


def package() -> Path:
    root = Path(__file__).resolve().parents[1]
    target = root / "dist" / "product-entity-matching-source.zip"
    if target.exists():
        raise ValueError("Source package already exists; retain it or choose a new filename")
    target.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as archive:
        for directory, subdirectories, filenames in os.walk(root):
            subdirectories[:] = sorted(
                name
                for name in subdirectories
                if name not in EXCLUDED and not name.endswith(".egg-info")
            )
            for name in sorted(filenames):
                path = Path(directory) / name
                if path.suffix not in {".pyc", ".pyo"}:
                    archive.write(path, Path(root.name) / path.relative_to(root))
    return target


if __name__ == "__main__":
    print(package())
