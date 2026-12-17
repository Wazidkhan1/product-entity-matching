"""Small local API; models and catalogue are selected by the server operator."""

from __future__ import annotations

from pathlib import Path
from threading import Lock

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field, field_validator

from product_match.inference import CatalogueIndex, match_pair
from product_match.io import read_json
from product_match.models import load_matcher
from product_match.schema import clean_text


class ProductInput(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    title: str = Field(min_length=1, max_length=2000)
    brand: str = Field(default="", max_length=256)
    description: str = Field(default="", max_length=10000)
    price: float | None = Field(default=None, gt=0)
    currency: str = Field(default="", max_length=3)

    @field_validator("title")
    @classmethod
    def title_not_blank(cls, value):
        value = clean_text(value)
        if not value:
            raise ValueError("Title cannot be blank")
        return value


class MatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    left: ProductInput
    right: ProductInput


class SearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    product: ProductInput
    k: int = Field(default=5, ge=1, le=100)
    exclude_offer_id: str | None = Field(default=None, max_length=256)


def create_app(run: str | Path, index: str | Path | None = None, device: str = "cpu") -> FastAPI:
    run = Path(run)
    metadata = read_json(run / "metadata.json")
    operating_point = read_json(run / "operating_point.json")
    model = load_matcher(run, device)
    catalogue = CatalogueIndex(index, metadata) if index is not None else None
    lock = Lock()
    app = FastAPI(
        title="Product Entity Matching",
        version="0.1.0",
        description="Pair matching and catalogue search. Scores are not probabilities.",
    )

    @app.get("/health")
    def health():
        return {"status": "ok", "model": metadata["name"], "index_loaded": catalogue is not None}

    @app.post("/match")
    def match(request: MatchRequest):
        with lock:
            return match_pair(
                model,
                operating_point["threshold"],
                request.left.model_dump(),
                request.right.model_dump(),
            )

    @app.post("/search")
    def search(request: SearchRequest):
        if catalogue is None:
            raise HTTPException(status_code=409, detail="Start the server with a catalogue index")
        with lock:
            matches = catalogue.search(
                model, request.product.model_dump(), request.k, request.exclude_offer_id
            )
        return {"results": matches, "score_note": "Cosine similarity; not a match probability"}

    return app
