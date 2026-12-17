import gzip
import io
import json
import zipfile

import pytest

from product_match.data import prepare_wdc
from product_match.experiments import validate_config
from product_match.io import read_json


def _product(offer, entity):
    return {
        "id": offer,
        "cluster_id": entity,
        "title": f"Product {entity} listing {offer}",
        "brand": "Example",
        "description": None,
        "price": None,
        "priceCurrency": None,
    }


def _rows(entities):
    records = [_product(entity * 10 + offset, entity) for entity in entities for offset in (1, 2)]
    rows = []
    for index, left in enumerate(records):
        for right in records[index + 1 :]:
            rows.append(
                {
                    **{f"{key}_left": value for key, value in left.items()},
                    **{f"{key}_right": value for key, value in right.items()},
                    "label": int(left["cluster_id"] == right["cluster_id"]),
                    "is_hard_negative": False,
                }
            )
    return rows


def _gz(rows):
    return gzip.compress("\n".join(json.dumps(row) for row in rows).encode())


def test_wdc_import_filters_validation_overlap_before_auditing(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    prefix = "wdcproducts80cc20rnd"
    with zipfile.ZipFile(raw / "80pair.zip", "w") as archive:
        archive.writestr(f"{prefix}000un_train_small.json.gz", _gz(_rows([1, 2])))
        archive.writestr(f"{prefix}100un_gs.json.gz", _gz(_rows([5, 6])))
    nested = io.BytesIO()
    with zipfile.ZipFile(nested, "w") as archive:
        # Entity 1 overlaps training; entity 5 overlaps test. Both must be removed.
        archive.writestr(f"{prefix}100un_valid_small.json.gz", _gz(_rows([1, 3, 4, 5])))
    with zipfile.ZipFile(raw / "val_pair.zip", "w") as archive:
        archive.writestr("80pair_addvalid.zip", nested.getvalue())
    result = prepare_wdc(raw, tmp_path / "prepared")
    assert result["validation_filter"]["overlapping_entities_removed"] == 2
    assert result["splits"]["validation"]["entities"] == 2
    assert result["splits"]["test"]["pairs"] == len(_rows([5, 6]))
    assert all(overlap["entity_ids"] == 0 for overlap in result["overlaps"].values())


@pytest.mark.parametrize(
    "key,value",
    [
        ("epochs", 0),
        ("batch_size", -1),
        ("learning_rate", float("nan")),
        ("margin", 0),
        ("max_triplets", -10),
        ("negative_modes", ["hard", "hard"]),
        ("baselines", ["unknown"]),
        ("min_precision", 1.1),
    ],
)
def test_invalid_configs_fail_before_training(key, value):
    config = read_json("configs/wdc-small.json")
    config[key] = value
    with pytest.raises(ValueError):
        validate_config(config)
