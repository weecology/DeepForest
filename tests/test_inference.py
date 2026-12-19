import numpy as np
import pytest
from PIL import Image

from deepforest import get_data, utilities
from deepforest.main import deepforest

pytestmark = pytest.mark.integration


@pytest.mark.parametrize(
    "overrides",
    [
        {
            "architecture": "automodel",
            "model": {"name": "joshvm/milliontrees-detr"},
        },
        {
            "architecture": "automodel",
            "model": {"name": "ConservationDrones/DroneMegaDetector"},
        },
    ],
)
def test_model_inference(overrides, tmp_path):
    overrides = {**overrides, "log_root": str(tmp_path)}
    config = utilities.load_config(overrides=overrides)
    model = deepforest(config=config)
    image_path = get_data("OSBS_029.png")

    results = model.predict_image(path=image_path)
    assert len(results) > 0

    # Check that calling the model directly works with a single image or a list of images
    if overrides["model"]["name"] == "joshvm/milliontrees-detr":
        model.model.eval()
        img = np.array(Image.open(image_path))
        for raw_input in (img, [img]):
            raw_result = model.model(raw_input)
            for r in raw_result:
                assert "boxes" in r
                assert "scores" in r
                assert "labels" in r


def test_score_threshold(pretrained_m):
    img_path = get_data("OSBS_029.png")
    pretrained_m.model.score_thresh = 0
    results_zero_conf = pretrained_m.predict_image(path=img_path)

    pretrained_m.model.score_thresh = 0.75
    results_high_conf = pretrained_m.predict_image(path=img_path)

    assert len(results_zero_conf) > 0

    # Expect a non-zero result to be smaller than allowing all preds
    if results_high_conf is not None:
        assert len(results_high_conf) > 0
        assert len(results_high_conf) < len(results_zero_conf)


def test_nms_threshold(pretrained_m):
    img_path = get_data("OSBS_029.png")
    pretrained_m.model.nms_thresh = 0
    results_zero_nms_thresh = pretrained_m.predict_image(path=img_path)

    pretrained_m.model.nms_thresh = 0.75
    results_high_nms_thresh = pretrained_m.predict_image(path=img_path)

    assert len(results_high_nms_thresh) > 0, (
        "Model failed to produce any results with high NMS threshold"
    )
    assert len(results_zero_nms_thresh) > 0, "Model should produce at least one result"
    assert len(results_high_nms_thresh) >= len(results_zero_nms_thresh), (
        "Higher NMS threshold should retain at least as many boxes as a lower threshold"
    )
