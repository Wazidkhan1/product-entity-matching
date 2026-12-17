import numpy as np
import pytest
from fastapi.testclient import TestClient

from product_match.api import create_app
from product_match.evaluation import evaluate_run, write_comparison
from product_match.experiments import fit_baseline
from product_match.inference import CatalogueIndex
from product_match.io import read_json, sha256, write_json, write_jsonl
from product_match.models import load_matcher
from product_match.schema import Product


@pytest.mark.parametrize("kind", ["fuzzy", "features", "tfidf"])
def test_baseline_roundtrip_and_test_predictions(demo_data, tmp_path, kind):
    run = tmp_path / kind
    fit_baseline(demo_data, run, kind)
    threshold = read_json(run / "operating_point.json")["threshold"]
    metrics = evaluate_run(demo_data, run)
    assert metrics["threshold"] == threshold
    assert metrics["synthetic"] is True
    assert metrics["n"] > 0
    assert metrics["confusion"]["tp"] + metrics["confusion"]["fn"] == metrics["positives"]
    assert (run / "test_predictions.jsonl").is_file()
    report = tmp_path / f"report-{kind}"
    write_comparison([run], report)
    assert "SYNTHETIC" in (report / "REPORT.md").read_text()
    assert (report / "precision_recall.svg").is_file()


def test_test_evaluation_obeys_saved_threshold(demo_data, tmp_path):
    run = tmp_path / "run"
    fit_baseline(demo_data, run, "fuzzy")
    write_json(run / "operating_point.json", {"threshold": 2.0, "selected_on": "validation"})
    result = evaluate_run(demo_data, run, retrieval=False)
    assert result["recall"] == 0
    assert result["threshold"] == 2.0


def test_corrupt_checkpoint_is_rejected(demo_data, tmp_path):
    run = tmp_path / "run"
    fit_baseline(demo_data, run, "fuzzy")
    (run / "model.joblib").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="checksum"):
        load_matcher(run)


def test_local_api_matches_and_validates_requests(demo_data, tmp_path):
    run = tmp_path / "api"
    fit_baseline(demo_data, run, "features")
    with TestClient(create_app(run)) as client:
        assert client.get("/health").json()["status"] == "ok"
        response = client.post(
            "/match",
            json={
                "left": {"title": "Aster phone 128GB", "brand": "Aster"},
                "right": {"title": "Aster phone 256GB", "brand": "Aster"},
            },
        )
        assert response.status_code == 200
        assert isinstance(response.json()["match"], bool)
        invalid = client.post("/match", json={"left": {"title": " "}, "right": {"title": "x"}})
        assert invalid.status_code == 422
        html_only = client.post(
            "/match", json={"left": {"title": "<b></b>"}, "right": {"title": "x"}}
        )
        assert html_only.status_code == 422
        assert client.post("/search", json={"product": {"title": "phone"}}).status_code == 409
        assert (
            client.post("/search", json={"product": {"title": "phone"}, "k": 0}).status_code == 422
        )


def test_index_rejects_different_encoder_and_honours_exclusions(tmp_path):
    products = [Product("a", "one", "A"), Product("b", "two", "B")]
    write_jsonl(tmp_path / "products.jsonl", [p.to_dict() for p in products])
    np.save(tmp_path / "embeddings.npy", np.array([[1, 0], [0, 1]], dtype=np.float32))
    metadata = {"model_sha256": "one", "max_length": 128}
    write_json(
        tmp_path / "index.json",
        {
            **metadata,
            "dimensions": 2,
            "offers": 2,
            "embeddings_sha256": sha256(tmp_path / "embeddings.npy"),
            "products_sha256": sha256(tmp_path / "products.jsonl"),
        },
    )
    with pytest.raises(ValueError, match="different model"):
        CatalogueIndex(tmp_path, {**metadata, "model_sha256": "two"})

    class Encoder:
        def encode(self, products):
            return np.array([[1, 0]])

    index = CatalogueIndex(tmp_path, metadata)
    result = index.search(Encoder(), {"title": "query"}, exclude_offer_id="a")
    assert [item["offer_id"] for item in result] == ["b"]
