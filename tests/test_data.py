import json

import pytest

from product_match.data import audit_dataset, load_split, prepare_demo, verified_manifest
from product_match.io import read_jsonl, write_jsonl
from product_match.schema import Pair, Product, normalize, parse_price


def test_identity_labels_never_enter_model_text():
    product = Product("SECRET_OFFER_ID", "SECRET_ENTITY_ID", "Camera 128 GB", "Brand")
    assert "SECRET" not in product.text()
    assert "128gb" in product.text()


def test_normalization_preserves_variant_information():
    assert normalize("Phone 128 GB") == normalize("PHONE 128GB")
    assert normalize("Phone 128GB") != normalize("Phone 256GB")
    assert normalize("<b>Caf\u00e9</b> &amp; lens") == "caf\u00e9 lens"


@pytest.mark.parametrize("value", [None, "not a price", "nan", "inf", -2, 0])
def test_invalid_prices_are_missing(value):
    assert parse_price(value) is None


def test_pair_labels_must_be_binary():
    with pytest.raises(ValueError):
        Pair.from_dict({"left_id": "a", "right_id": "b", "label": "yes"})


def test_demo_is_reproducible_and_explicitly_synthetic(demo_data, tmp_path):
    second = prepare_demo(tmp_path / "second")
    first = verified_manifest(demo_data)
    assert first["synthetic"] is True
    assert first["dataset_fingerprint"] == second["dataset_fingerprint"]
    assert all(overlap["entity_ids"] == 0 for overlap in first["overlaps"].values())


def test_audit_rejects_entity_leakage(demo_data):
    train, _ = load_split(demo_data, "train")
    path = demo_data / "validation/products.jsonl"
    rows = read_jsonl(path)
    old_entity = rows[0]["entity_id"]
    train_entity = next(iter(train.values())).entity_id
    for row in rows:
        if row["entity_id"] == old_entity:
            row["entity_id"] = train_entity
    write_jsonl(path, rows)
    with pytest.raises(ValueError, match="Entity leakage"):
        audit_dataset(demo_data)


def test_audit_rejects_reversed_duplicate_pairs(demo_data):
    path = demo_data / "train/pairs.jsonl"
    pairs = read_jsonl(path)
    original = pairs[0]
    pairs.append({**original, "left_id": original["right_id"], "right_id": original["left_id"]})
    write_jsonl(path, pairs)
    with pytest.raises(ValueError, match="Duplicate unordered pair"):
        audit_dataset(demo_data)


def test_audit_rejects_label_contradictions(demo_data):
    path = demo_data / "train/pairs.jsonl"
    pairs = read_jsonl(path)
    pairs[0]["label"] = 1 - pairs[0]["label"]
    write_jsonl(path, pairs)
    with pytest.raises(ValueError, match="contradiction"):
        audit_dataset(demo_data)


def test_manifest_rejects_changed_inputs(demo_data):
    path = demo_data / "test/products.jsonl"
    rows = read_jsonl(path)
    rows[0]["title"] += " altered"
    write_jsonl(path, rows)
    with pytest.raises(ValueError, match="changed after preparation"):
        verified_manifest(demo_data)


def test_existing_dataset_is_not_overwritten(demo_data):
    before = (demo_data / "manifest.json").read_bytes()
    with pytest.raises(ValueError, match="not empty"):
        prepare_demo(demo_data)
    assert (demo_data / "manifest.json").read_bytes() == before


def test_jsonl_error_identifies_line(tmp_path):
    path = tmp_path / "broken.jsonl"
    path.write_text(json.dumps({"ok": 1}) + "\nnot json\n", encoding="utf-8")
    with pytest.raises(ValueError, match=":2"):
        read_jsonl(path)
