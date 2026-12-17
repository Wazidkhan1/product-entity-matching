import pytest

from product_match.data import prepare_demo


@pytest.fixture
def demo_data(tmp_path):
    root = tmp_path / "data"
    prepare_demo(root)
    return root
