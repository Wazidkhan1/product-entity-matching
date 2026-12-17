"""Exercise the real local encoder, catalogue index, and HTTP request schemas."""

import argparse
import json
from pathlib import Path

from fastapi.testclient import TestClient

from product_match.api import create_app
from product_match.io import read_jsonl, write_json


def smoke(run: Path, index: Path) -> dict:
    product = read_jsonl(index / "products.jsonl")[0]
    fields = ("title", "brand", "description", "price", "currency")
    query = {key: product[key] for key in fields}
    with TestClient(create_app(run, index)) as client:
        health = client.get("/health")
        assert health.status_code == 200 and health.json()["index_loaded"]
        response = client.post("/match", json={"left": query, "right": query})
        assert response.status_code == 200
        match = response.json()
        assert match["match"] and match["score"] > 0.99
        response = client.post("/search", json={"product": query, "k": 3})
        assert response.status_code == 200
        matches = response.json()["results"]
        assert len(matches) == 3 and matches[0]["score"] > 0.99
        response = client.post(
            "/search", json={"product": query, "k": 3, "exclude_offer_id": product["offer_id"]}
        )
        assert response.status_code == 200
        assert all(row["offer_id"] != product["offer_id"] for row in response.json()["results"])
        assert (
            client.post("/match", json={"left": {"title": " "}, "right": query}).status_code == 422
        )
    result = {
        "model": str(run),
        "index": str(index),
        "health": "passed",
        "identical_pair": "passed",
        "catalogue_search": "passed",
        "self_exclusion": "passed",
        "invalid_input": "passed",
    }
    write_json(index / "api_smoke.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--index", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(smoke(args.run, args.index), indent=2))
