# test retinanet
import os

import pytest
import torch
from torchvision.ops.misc import FrozenBatchNorm2d

from deepforest.models import retinanet

os.environ["KMP_DUPLICATE_LIB_OK"] = "True"


# Empty tester from https://github.com/datumbox/vision/blob/06ebee1a9f10c76d8ac5768fd578362dd5ace6e9/test/test_models_detection_negative_samples.py#L14
def _make_empty_sample():
    images = [torch.rand((3, 100, 100), dtype=torch.float32)]
    boxes = torch.zeros((0, 4), dtype=torch.float32)
    negative_target = {
        "boxes": boxes,
        "labels": torch.zeros(0, dtype=torch.int64),
        "image_id": 4,
        "area": (boxes[:, 3] - boxes[:, 1]) * (boxes[:, 2] - boxes[:, 0]),
        "iscrowd": torch.zeros((0,), dtype=torch.int64),
    }

    targets = [negative_target]
    return images, targets


def test_retinanet(config):
    r = retinanet.Model(config)
    assert r


@pytest.mark.parametrize("num_classes", [1, 2, 10])
def test_create_model(config, num_classes):
    config.num_classes = num_classes
    config.label_dict = {f"{i}": i for i in range(num_classes)}
    retinanet_model = retinanet.Model(config).create_model()
    retinanet_model.transform.min_size = (128,)
    retinanet_model.transform.max_size = 256
    retinanet_model.eval()
    x = [torch.rand(3, 128, 160), torch.rand(3, 160, 128)]
    _ = retinanet_model(x)


def test_forward_empty(config):
    config.num_classes = 1
    config.label_dict = {"Tree": 0}
    r = retinanet.Model(config)
    model = r.create_model()
    model.transform.min_size = (128,)
    model.transform.max_size = 256
    image, targets = _make_empty_sample()
    loss = model(image, targets)
    assert torch.equal(loss["bbox_regression"], torch.tensor(0.0))


# Can we update parameters after training
def test_maintain_parameters(config):
    config.num_classes = 1
    config.label_dict = {"Tree": 0}
    config.score_thresh = 0.4
    retinanet_model = retinanet.Model(config).create_model()
    retinanet_model.transform.min_size = (128,)
    retinanet_model.transform.max_size = 256
    assert retinanet_model.score_thresh == config.score_thresh
    retinanet_model.eval()
    x = [torch.rand(3, 128, 160), torch.rand(3, 160, 128)]
    _ = retinanet_model(x)
    assert retinanet_model.score_thresh == config.score_thresh

    retinanet_model.score_thresh = 0.9
    retinanet_model.eval()
    x = [torch.rand(3, 128, 160), torch.rand(3, 160, 128)]
    _ = retinanet_model(x)
    assert retinanet_model.score_thresh == 0.9


def test_retinanet_override_class(tiny_retinanet, tmpdir):
    # Check we correctly override num_classes and label_dict
    model = retinanet.RetinaNetHub.from_pretrained(
        tiny_retinanet, num_classes=2, label_dict={"Tree": 0, "Shrub": 1}
    )
    assert model.label_dict == {"Tree": 0, "Shrub": 1}
    assert model.head.classification_head.num_classes == 2

    # Confirm it persists when reloading
    model.save_pretrained(tmpdir)
    model2 = retinanet.RetinaNetHub.from_pretrained(tmpdir)
    assert model2.label_dict == {"Tree": 0, "Shrub": 1}
    assert model2.head.classification_head.num_classes == 2


def test_retinanet_override_class_error(tiny_retinanet):
    # Mismatch between label_dict and class count
    with pytest.raises(ValueError):
        retinanet.RetinaNetHub.from_pretrained(
            tiny_retinanet, num_classes=1, label_dict={"Tree": 0, "Shrub": 1}
        )


@pytest.mark.parametrize(
    "num_classes,label_dict,match",
    [
        (1, {"Tree": 0, "Shrub": 1}, "does not match"),
        (2, {"Tree": 0, "Shrub": 0}, "duplicate label IDs"),
    ],
)
def test_retinanet_invalid_labels(num_classes, label_dict, match):
    with pytest.raises(ValueError, match=match):
        retinanet.RetinaNetHub(num_classes=num_classes, label_dict=label_dict)


@pytest.mark.parametrize("freeze_backbone", [True, False])
def test_freeze_backbone(config, freeze_backbone):
    config.num_classes = 1
    config.label_dict = {"Tree": 0}
    config.train.freeze_backbone = freeze_backbone
    model = retinanet.Model(config).create_model()

    body_trainable = any(p.requires_grad for p in model.backbone.body.parameters())
    assert body_trainable != freeze_backbone
    assert all(p.requires_grad for p in model.backbone.fpn.parameters())
    assert all(p.requires_grad for p in model.head.parameters())


def test_retinanet_uninitialized_backbone(tmp_path):
    # Check uninitialized backbone matches COCO RetinaNet structure
    model = retinanet.RetinaNetHub(num_classes=1, label_dict={"Tree": 0})
    coco = retinanet.RetinaNetHub(
        backbone_weights="COCO_V1", num_classes=1, label_dict={"Tree": 0}
    )

    assert isinstance(model.backbone.body.bn1, FrozenBatchNorm2d)
    assert model.backbone.state_dict().keys() == coco.backbone.state_dict().keys()
    assert not model.backbone.body.layer1[0].conv1.weight.requires_grad
    assert model.backbone.body.layer2[0].conv1.weight.requires_grad

    model.save_pretrained(tmp_path)
    reloaded = retinanet.RetinaNetHub.from_pretrained(tmp_path, strict=True)
    assert torch.equal(
        model.backbone.body.conv1.weight, reloaded.backbone.body.conv1.weight
    )
