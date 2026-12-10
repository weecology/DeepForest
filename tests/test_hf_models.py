import pytest

from deepforest import main
from deepforest.model import CropModel

pytestmark = pytest.mark.integration

BOX_MODELS = [
    ("weecology/deepforest-bird", "retinanet"),
    ("weecology/deepforest-tree", "retinanet"),
    ("weecology/deepforest-tree-dinov3", "retinanet_dinov3"),
    ("weecology/deepforest-livestock", "retinanet"),
    ("weecology/everglades-bird-species-detector", "retinanet"),
    ("weecology/everglades-nest-detection", "retinanet"),
]

CROP_MODELS = [
    "weecology/cropmodel-tree-genus",
    "weecology/cropmodel-tree-species",
    "weecology/cropmodel-neon-resnet18-genus",
    "weecology/cropmodel-neon-resnet18-species",
    "weecology/cropmodel-deadtrees",
]

POINT_MODELS = [
    "weecology/deepforest-tree-point",
]

@pytest.mark.parametrize("repo_id", CROP_MODELS)
def test_load_crop_models(repo_id):
    """Load all public models in the weecology org from the HF Hub.
    """
    model = CropModel.load_model(repo_id=repo_id)
    assert model is not None
    # light sanity: has label_dict and num_classes after load
    assert getattr(model, "label_dict", None) is not None
    assert getattr(model, "num_classes", None) is not None

@pytest.mark.parametrize("repo_id,architecture", BOX_MODELS)
def test_load_box_models(repo_id, architecture):
    df = main.deepforest(
        config_args={"architecture": architecture, "model": {"name": repo_id}}
    )
    assert df.model is not None
    # detection models should have label_dict on the underlying model
    assert getattr(df.model, "label_dict", None) is not None

@pytest.mark.parametrize("repo_id", POINT_MODELS)
def test_load_point_models(repo_id):
    df = main.deepforest(config="point", config_args={"model": {"name": repo_id}})
    assert df.model is not None
    # detection models should have label_dict on the underlying model
    assert getattr(df.model, "label_dict", None) is not None
