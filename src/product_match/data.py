"""Official WDC import, deterministic fixtures, and strict split audits."""

from __future__ import annotations

import gzip
import io
import itertools
import json
import random
import urllib.request
import zipfile
from pathlib import Path

from product_match.io import (
    dataset_fingerprint,
    read_json,
    read_jsonl,
    sha256,
    write_json,
    write_jsonl,
)
from product_match.schema import Pair, Product

WDC_BASE = "https://data.dws.informatik.uni-mannheim.de/largescaleproductcorpus/data/wdc-products/"
WDC_SOURCE = "https://webdatacommons.org/largescaleproductcorpus/wdc-products/"
SPLITS = ("train", "validation", "test")


def load_split(root: str | Path, split: str) -> tuple[dict[str, Product], list[Pair]]:
    if split not in SPLITS:
        raise ValueError(f"Unknown split: {split}")
    path = Path(root) / split
    rows = [Product.from_dict(row) for row in read_jsonl(path / "products.jsonl")]
    products = {product.offer_id: product for product in rows}
    if len(rows) != len(products):
        raise ValueError(f"Duplicate offer IDs in {split}")
    pairs = [Pair.from_dict(row) for row in read_jsonl(path / "pairs.jsonl")]
    return products, pairs


def audit_dataset(root: str | Path, strict_entities: bool = True) -> dict:
    """Reject leaks and contradictions rather than silently dropping them."""
    root = Path(root)
    audit = {"splits": {}, "overlaps": {}}
    offers_by_split, entities_by_split, texts_by_split = {}, {}, {}
    for split in SPLITS:
        products, pairs = load_split(root, split)
        if not products or not pairs:
            raise ValueError(f"Empty {split} split")
        if {pair.label for pair in pairs} != {0, 1}:
            raise ValueError(f"Both positive and negative pairs required in {split}")
        seen = set()
        for pair in pairs:
            if pair.left_id not in products or pair.right_id not in products:
                raise ValueError(f"Dangling pair reference in {split}")
            if pair.left_id == pair.right_id:
                raise ValueError(f"Self-pair in {split}")
            key = tuple(sorted((pair.left_id, pair.right_id)))
            if key in seen:
                raise ValueError(f"Duplicate unordered pair in {split}: {key}")
            seen.add(key)
            same = products[pair.left_id].entity_id == products[pair.right_id].entity_id
            if same != bool(pair.label):
                raise ValueError(f"Label/entity contradiction in {split}: {key}")
            if pair.label and pair.is_hard_negative:
                raise ValueError("A positive pair cannot be a hard negative")
        offers_by_split[split] = set(products)
        entities_by_split[split] = {p.entity_id for p in products.values()}
        texts_by_split[split] = {p.text() for p in products.values()}
        audit["splits"][split] = {
            "offers": len(products),
            "entities": len(entities_by_split[split]),
            "pairs": len(pairs),
            "positives": sum(p.label for p in pairs),
            "negatives": sum(not p.label for p in pairs),
            "hard_negatives": sum(p.is_hard_negative for p in pairs),
            "missing_brand_fraction": sum(not p.brand for p in products.values()) / len(products),
        }
    for left, right in itertools.combinations(SPLITS, 2):
        overlap = {
            "offer_ids": len(offers_by_split[left] & offers_by_split[right]),
            "entity_ids": len(entities_by_split[left] & entities_by_split[right]),
            "identical_model_inputs": len(texts_by_split[left] & texts_by_split[right]),
        }
        audit["overlaps"][f"{left}/{right}"] = overlap
        if overlap["offer_ids"]:
            raise ValueError(f"Offer leakage between {left} and {right}")
        if strict_entities and overlap["entity_ids"]:
            raise ValueError(f"Entity leakage between {left} and {right}")
        # Identical descriptions can occur for genuinely different products. Report separately.
    audit["strict_entity_disjoint"] = strict_entities
    audit["dataset_fingerprint"] = dataset_fingerprint(root)
    return audit


def verified_manifest(root: str | Path) -> dict:
    manifest = read_json(Path(root) / "manifest.json")
    actual = audit_dataset(root)
    if actual["dataset_fingerprint"] != manifest["dataset_fingerprint"]:
        raise ValueError("Prepared data changed after preparation; regenerate its manifest")
    return manifest


def _write_split(root: Path, split: str, products: dict[str, Product], pairs: list[Pair]):
    write_jsonl(
        root / split / "products.jsonl", (products[key].to_dict() for key in sorted(products))
    )
    write_jsonl(root / split / "pairs.jsonl", (pair.to_dict() for pair in pairs))


def _fresh_destination(root: Path) -> None:
    if root.exists() and any(root.iterdir()):
        raise ValueError(f"Output directory is not empty: {root}. Choose a new directory.")
    root.mkdir(parents=True, exist_ok=True)


def _download(url: str, target: Path) -> None:
    if target.exists():
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "product-match/0.1"})
    try:
        with urllib.request.urlopen(request, timeout=90) as response, temporary.open("wb") as out:
            while chunk := response.read(1024 * 1024):
                out.write(chunk)
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)


def _read_gz_member(archive: zipfile.ZipFile, name: str) -> list[dict]:
    # Read the named member directly: never extract untrusted archive paths.
    with archive.open(name) as compressed, gzip.GzipFile(fileobj=compressed) as stream:
        return [json.loads(line) for line in stream if line.strip()]


def _canonical_wdc(rows: list[dict]) -> tuple[dict[str, Product], list[Pair], int]:
    products, pairs, seen = {}, [], set()
    duplicate_count = 0
    for row in rows:
        for side in ("left", "right"):
            product = Product.from_dict(
                {
                    "offer_id": row[f"id_{side}"],
                    "entity_id": row[f"cluster_id_{side}"],
                    "title": row[f"title_{side}"],
                    "brand": row.get(f"brand_{side}"),
                    "description": row.get(f"description_{side}"),
                    "price": row.get(f"price_{side}"),
                    "currency": row.get(f"priceCurrency_{side}"),
                }
            )
            if product.offer_id in products and products[product.offer_id] != product:
                raise ValueError(f"Conflicting records for offer {product.offer_id}")
            products[product.offer_id] = product
        pair = Pair(
            str(row["id_left"]),
            str(row["id_right"]),
            int(row["label"]),
            bool(row.get("is_hard_negative", False)),
        )
        if bool(pair.label) != (
            products[pair.left_id].entity_id == products[pair.right_id].entity_id
        ):
            raise ValueError("Contradictory WDC source label")
        key = tuple(sorted((pair.left_id, pair.right_id)))
        if key in seen:
            duplicate_count += 1
            continue
        seen.add(key)
        pairs.append(pair)
    return products, pairs, duplicate_count


def prepare_wdc(
    raw: str | Path, output: str | Path, size: str = "small", hardness: int = 80
) -> dict:
    if size not in ("small", "medium", "large") or hardness not in (20, 50, 80):
        raise ValueError("Unsupported WDC size or hardness")
    raw, output = Path(raw), Path(output)
    # File names alone do not establish that a split is entity-disjoint.
    main = raw / f"{hardness}pair.zip"
    validation = raw / "val_pair.zip"
    _download(WDC_BASE + main.name, main)
    _download(WDC_BASE + validation.name, validation)
    _fresh_destination(output)
    prefix = f"wdcproducts{hardness}cc{100 - hardness}rnd"
    with zipfile.ZipFile(main) as archive:
        rows = {
            "train": _read_gz_member(archive, f"{prefix}000un_train_{size}.json.gz"),
            "test": _read_gz_member(archive, f"{prefix}100un_gs.json.gz"),
        }
    with zipfile.ZipFile(validation) as archive:
        nested_bytes = archive.read(f"{hardness}pair_addvalid.zip")
    with zipfile.ZipFile(io.BytesIO(nested_bytes)) as archive:
        rows["validation"] = _read_gz_member(archive, f"{prefix}100un_valid_{size}.json.gz")
    duplicates, prepared = {}, {}
    for split in SPLITS:
        products, pairs, duplicates[split] = _canonical_wdc(rows[split])
        prepared[split] = (products, pairs)
    training_entities = {p.entity_id for p in prepared["train"][0].values()}
    testing_entities = {p.entity_id for p in prepared["test"][0].values()}
    validation_products, validation_pairs = prepared["validation"]
    excluded = {
        key
        for key, product in validation_products.items()
        if product.entity_id in training_entities | testing_entities
    }
    validation_pairs = [
        pair
        for pair in validation_pairs
        if pair.left_id not in excluded and pair.right_id not in excluded
    ]
    referenced = {pair.left_id for pair in validation_pairs} | {
        pair.right_id for pair in validation_pairs
    }
    kept_validation = {
        key: product for key, product in validation_products.items() if key in referenced
    }
    validation_filter = {
        "reason": "Exclude validation entities appearing in training or test",
        "original_offers": len(validation_products),
        "original_pairs": len(prepared["validation"][1]),
        "overlapping_offers_removed": len(excluded),
        "overlapping_entities_removed": len(
            {validation_products[key].entity_id for key in excluded}
        ),
        "unreferenced_offers_removed": len(validation_products) - len(excluded) - len(referenced),
        "retained_offers": len(kept_validation),
        "retained_pairs": len(validation_pairs),
    }
    prepared["validation"] = kept_validation, validation_pairs
    for split in SPLITS:
        products, pairs = prepared[split]
        _write_split(output, split, products, pairs)
    audit = audit_dataset(output)
    manifest = {
        "name": "WDC Products",
        "synthetic": False,
        "source": WDC_SOURCE,
        "size": size,
        "corner_case_percent": hardness,
        "protocol": "official training; filtered entity-disjoint validation; official unseen test",
        "validation_filter": validation_filter,
        "raw_archives": {main.name: sha256(main), validation.name: sha256(validation)},
        "duplicate_unordered_pairs_removed": duplicates,
        **audit,
    }
    write_json(output / "manifest.json", manifest)
    return manifest


def prepare_demo(output: str | Path, seed: int = 42) -> dict:
    """Synthetic wiring fixture. Never a substitute for real benchmark results."""
    output = Path(output)
    _fresh_destination(output)
    rng = random.Random(seed)
    families = [
        ("Aster", "Nova", "smartphone", "phone", "GB"),
        ("Orion", "Flash", "solid state drive", "SSD", "GB"),
        ("Lumina", "Echo", "wireless headphones", "Bluetooth headset", "hr"),
        ("Cedar", "Pulse", "portable speaker", "wireless loudspeaker", "W"),
        ("Atlas", "Focus", "camera lens", "photography lens", "mm"),
        ("Vela", "Sprint", "running shoes", "road running trainers", "EU"),
    ]
    for split_index, split in enumerate(SPLITS):
        products, pairs = {}, []
        families_offers = []
        for family_index, (brand, family, long_name, short_name, unit) in enumerate(families):
            family_offers = []
            model = 100 + split_index * 17 + family_index
            for variant, capacity in enumerate((32, 64, 128, 256)):
                entity = f"{split}-family{family_index}-variant{variant}"
                titles = [
                    f"{brand} {family} {model} {capacity} {unit} {long_name}",
                    f"{short_name} {brand.upper()} {family}-{model}, {capacity}{unit}",
                    f"{brand} {capacity}{unit} {family} {model} {long_name} retail pack",
                ]
                offer_ids = []
                for index, title in enumerate(titles):
                    offer_id = f"{entity}-seller{index}"
                    offer_ids.append(offer_id)
                    products[offer_id] = Product(
                        offer_id,
                        entity,
                        title,
                        brand if index != 1 else "",
                        f"{long_name}; model {family} {model}; specification {capacity}{unit}.",
                        round(75 + capacity * 0.5 + rng.uniform(-5, 5), 2),
                        "USD",
                    )
                family_offers.append(offer_ids)
                for left, right in itertools.combinations(offer_ids, 2):
                    pairs.append(Pair(left, right, 1))
            families_offers.append(family_offers)
            for left_variant, right_variant in itertools.combinations(family_offers, 2):
                for index in range(3):
                    pairs.append(Pair(left_variant[index], right_variant[(index + 1) % 3], 0, True))
        for index, family in enumerate(families_offers):
            other = families_offers[(index + 1) % len(families_offers)]
            for variant in range(4):
                pairs.append(Pair(family[variant][0], other[variant][1], 0))
        rng.shuffle(pairs)
        _write_split(output, split, products, pairs)
    manifest = {
        "name": "Synthetic product fixture",
        "synthetic": True,
        "seed": seed,
        "warning": "Wiring demo only; templated data cannot establish real-world quality.",
        **audit_dataset(output),
    }
    write_json(output / "manifest.json", manifest)
    return manifest
