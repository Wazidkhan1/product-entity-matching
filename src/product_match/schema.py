"""Canonical products. Identity labels never enter model input text."""

from __future__ import annotations

import html
import math
import re
import unicodedata
from dataclasses import asdict, dataclass
from typing import Any


def clean_text(value: Any) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    text = html.unescape(str(value))
    text = re.sub(r"<[^>]+>", " ", text)
    return " ".join(unicodedata.normalize("NFKC", text).split())


def normalize(value: Any) -> str:
    text = clean_text(value).casefold()
    text = re.sub(r"(\d)\s+(gb|tb|mb|mhz|ghz|mm|cm)\b", r"\1\2", text)
    return " ".join(re.sub(r"[^\w.]+", " ", text).split())


def numeric_tokens(value: Any) -> set[str]:
    return set(re.findall(r"\b\d+(?:\.\d+)?[a-z]*\b", normalize(value)))


def parse_price(value: Any) -> float | None:
    try:
        price = float(value)
    except (TypeError, ValueError):
        return None
    return price if math.isfinite(price) and price > 0 else None


@dataclass(frozen=True)
class Product:
    offer_id: str
    entity_id: str
    title: str
    brand: str = ""
    description: str = ""
    price: float | None = None
    currency: str = ""

    @classmethod
    def from_dict(cls, row: dict) -> Product:
        if row.get("offer_id") is None or row.get("entity_id") is None:
            raise ValueError("Product requires offer_id and entity_id")
        title = clean_text(row.get("title"))
        if not title:
            raise ValueError("Product title cannot be empty")
        return cls(
            str(row["offer_id"]),
            str(row["entity_id"]),
            title,
            clean_text(row.get("brand")),
            clean_text(row.get("description")),
            parse_price(row.get("price")),
            clean_text(row.get("currency")).upper(),
        )

    def to_dict(self) -> dict:
        return asdict(self)

    def text(self) -> str:
        # No offer ID, entity ID, source URL, pair label, or hardness flag.
        return (
            f"title: {normalize(self.title)} [SEP] brand: {normalize(self.brand)} "
            f"[SEP] description: {normalize(self.description)[:600]}"
        )


@dataclass(frozen=True)
class Pair:
    left_id: str
    right_id: str
    label: int
    is_hard_negative: bool = False

    @classmethod
    def from_dict(cls, row: dict) -> Pair:
        if type(row.get("label")) is not int or row["label"] not in (0, 1):
            raise ValueError("Pair label must be integer 0 or 1")
        if row.get("left_id") is None or row.get("right_id") is None:
            raise ValueError("Pair requires left_id and right_id")
        return cls(
            str(row["left_id"]),
            str(row["right_id"]),
            int(row["label"]),
            bool(row.get("is_hard_negative", False)),
        )

    def to_dict(self) -> dict:
        return asdict(self)
