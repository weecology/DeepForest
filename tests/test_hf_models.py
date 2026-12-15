import numpy as np
import pandas as pd
import pytest

from deepforest import get_data, main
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

# Models verified to produce zero predictions on a solid white image
WHITE_IMAGE_MODELS = {
    "weecology/deepforest-bird",
    "weecology/everglades-bird-species-detector",
    "weecology/deepforest-tree",
    "weecology/deepforest-livestock",
    "weecology/everglades-nest-detection",
}

# Tree detection models verified to detect trees on OSBS_029.png
TREE_INFERENCE_MODELS = {
    "weecology/deepforest-tree",
    "weecology/deepforest-tree-dinov3",
}

# Expected label_dict keys for regression test #1286
EXPECTED_LABEL_KEYS = {
    "weecology/everglades-bird-species-detector": {
        "Anhinga",
        "Great Blue Heron",
        "Great Egret",
        "Roseate Spoonbill",
        "Snowy Egret",
        "White Ibis",
        "Wood Stork",
    },
}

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
    """Load all public models in the weecology org from the HF Hub."""
    model = CropModel.load_model(repo_id=repo_id)
    assert model is not None
    # light sanity: has label_dict and num_classes after load
    assert getattr(model, "label_dict", None) is not None
    assert getattr(model, "num_classes", None) is not None


@pytest.mark.parametrize("repo_id,architecture", BOX_MODELS)
def test_load_box_models(repo_id, architecture, tmp_path):
    """Load each public box model once and verify labels, inference, and empty-tile behavior."""
    df = main.deepforest(
        config_args={
            "architecture": architecture,
            "model": {"name": repo_id},
            "log_root": str(tmp_path),
        }
    )
    assert df.model is not None
    # detection models should have label_dict on the underlying model
    assert getattr(df.model, "label_dict", None) is not None

    if repo_id in EXPECTED_LABEL_KEYS:
        actual = set(df.label_dict.keys())
        expected = EXPECTED_LABEL_KEYS[repo_id]
        assert actual == expected, f"Expected {expected}, got {actual}"

    if repo_id in TREE_INFERENCE_MODELS:
        results = df.predict_image(path=get_data("OSBS_029.png"))
        assert results is not None and len(results) > 0

    if repo_id in WHITE_IMAGE_MODELS:
        df.config.score_thresh = 0.3
        df.model.score_thresh = 0.3
        df.config.skip_empty = False
        white = np.full((400, 400, 3), 255, dtype=np.uint8)
        results = df.predict_tile(
            image=white,
            patch_size=400,
            patch_overlap=0.0,
            iou_threshold=0.0,
        )
        if isinstance(results, tuple):
            results = results[0]
        assert results is None or (isinstance(results, pd.DataFrame) and results.empty), (
            f"{repo_id} produced {len(results)} predictions on white image"
        )


@pytest.mark.parametrize("repo_id", POINT_MODELS)
def test_load_point_models(repo_id):
    df = main.deepforest(config="point", config_args={"model": {"name": repo_id}})
    assert df.model is not None
    # detection models should have label_dict on the underlying model
    assert getattr(df.model, "label_dict", None) is not None
