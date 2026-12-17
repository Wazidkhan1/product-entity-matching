import numpy as np
import pytest
from sklearn.metrics import f1_score

from product_match.evaluation import retrieval_metrics
from product_match.metrics import choose_threshold, classification_metrics
from product_match.mining import mine_triplets
from product_match.schema import Pair, Product


def test_threshold_matches_brute_force_even_with_ties():
    y = [0, 1, 1, 0, 1, 0]
    scores = [0.1, 0.5, 0.5, 0.5, 0.9, 0.95]
    result = choose_threshold(y, scores)
    optimum = max(f1_score(y, np.array(scores) >= threshold) for threshold in set(scores))
    assert classification_metrics(y, scores, result["threshold"])["f1"] == pytest.approx(optimum)


def test_unachievable_precision_target_abstains():
    result = choose_threshold([1, 0], [0.2, 0.9], min_precision=1)
    assert result["target_met"] is False
    metrics = classification_metrics([1, 0], [0.2, 0.9], result["threshold"])
    assert metrics["confusion"]["tp"] == metrics["confusion"]["fp"] == 0


@pytest.mark.parametrize("scores", [[np.nan, 0.1], [np.inf, 0.1]])
def test_metrics_reject_nonfinite_scores(scores):
    with pytest.raises(ValueError, match="finite"):
        choose_threshold([0, 1], scores)


def test_mining_excludes_all_aliases_of_positive_entity():
    products = {
        key: Product(key, entity, key)
        for key, entity in [
            ("a", "same"),
            ("b", "same"),
            ("c", "same"),
            ("d", "other"),
            ("e", "third"),
        ]
    }
    ids = list(products)
    vectors = np.array([[1, 0], [1, 0.01], [1, 0.02], [0.8, 0.2], [0, 1]], dtype=float)
    triplets = mine_triplets(products, [Pair("a", "b", 1)], vectors, ids)
    assert len(triplets) == 2
    assert all(item["negative_id"] == "d" for item in triplets)
    assert all(
        products[item["anchor_id"]].entity_id != products[item["negative_id"]].entity_id
        for item in triplets
    )


def test_random_mining_is_reproducible():
    products = {
        key: Product(key, entity, key)
        for key, entity in [("a", "same"), ("b", "same"), ("c", "other"), ("d", "third")]
    }
    vectors = np.eye(4)
    args = (products, [Pair("a", "b", 1)], vectors, list(products))
    assert mine_triplets(*args, mode="random", seed=7) == mine_triplets(
        *args, mode="random", seed=7
    )


def test_retrieval_excludes_query_itself():
    class Encoder:
        def encode(self, products):
            return np.array([[1, 0], [0, 1], [0.9, 0.1]])

    products = {
        key: Product(key, entity, key)
        for key, entity in [("a", "same"), ("b", "same"), ("c", "other")]
    }
    result = retrieval_metrics(products, Encoder(), k_values=(1, 2))
    assert result["queries"] == 2
    assert result["recall@1"] == 0.0
    assert result["recall@2"] == 1
