# test environment
import pytest

pytestmark = pytest.mark.integration


def test_environment():
    from deepforest.main import deepforest

    deepforest_class = deepforest()
