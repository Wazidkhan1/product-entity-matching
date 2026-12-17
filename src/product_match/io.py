"""Small, deterministic JSON artifacts with content fingerprints."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import random
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, Iterable


def configure_model_cache() -> None:
    """Keep optional model-library caches local unless the caller selected a location."""
    os.environ.setdefault("HF_HOME", str((Path.cwd() / ".cache" / "huggingface").resolve()))
    # Requests uses its own CA bundle, whereas this Windows installation trusts
    # additional roots through the OS. Preserve certificate verification using
    # the same trusted roots as Python's default TLS context.
    if os.name == "nt" and not os.environ.get("REQUESTS_CA_BUNDLE"):
        import ssl

        bundle = Path(os.environ["HF_HOME"]) / "windows-trusted-roots.pem"
        if not bundle.exists():
            bundle.parent.mkdir(parents=True, exist_ok=True)
            contents = "".join(
                ssl.DER_cert_to_PEM_cert(cert)
                for cert in ssl.create_default_context().get_ca_certs(binary_form=True)
            )
            if contents:
                temporary = bundle.with_suffix(f".{os.getpid()}.tmp")
                temporary.write_text(contents, encoding="ascii")
                temporary.replace(bundle)
        if bundle.exists():
            os.environ["REQUESTS_CA_BUNDLE"] = str(bundle.resolve())


def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path: str | Path, value: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )


def read_jsonl(path: str | Path) -> list[dict]:
    rows = []
    with Path(path).open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if line.strip():
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON at {path}:{number}") from exc
                if not isinstance(row, dict):
                    raise ValueError(f"Expected object at {path}:{number}")
                rows.append(row)
    return rows


def write_jsonl(path: str | Path, rows: Iterable[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def dataset_fingerprint(root: str | Path) -> str:
    root = Path(root)
    digest = hashlib.sha256()
    for split in ("train", "validation", "test"):
        for name in ("products.jsonl", "pairs.jsonl"):
            path = root / split / name
            digest.update(f"{split}/{name}:{sha256(path)}".encode())
    return digest.hexdigest()


def environment() -> dict:
    packages = {}
    for name in (
        "numpy",
        "scikit-learn",
        "rapidfuzz",
        "torch",
        "sentence-transformers",
        "transformers",
        "huggingface-hub",
    ):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            pass
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": packages,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }


def seed_everything(seed: int) -> None:
    import numpy as np

    random.seed(seed)
    np.random.seed(seed)
