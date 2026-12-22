import pytest

from deepforest import get_data, utilities
from deepforest.main import deepforest


def run_inference(config):
    model = deepforest(config=config)
    results = model.predict_image(path=get_data("OSBS_029.png"))
    assert len(results) > 0

    return results


@pytest.mark.parametrize(
    "overrides",
    [
        {"architecture": "retinanet", "model": {"name": "weecology/deepforest-tree"}},
        {"architecture": "automodel", "model": {"name": "joshvm/milliontrees-detr"}},
        {
            "architecture": "automodel",
            "model": {"name": "ConservationDrones/DroneMegaDetector"},
        },
        {
            "architecture": "retinanet_dinov3",
            "model": {"name": "weecology/deepforest-tree-dinov3"},
        },
    ],
)
def test_model_inference(overrides):
    config = utilities.load_config(overrides=overrides)
    run_inference(config)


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
