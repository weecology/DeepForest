# Shared test fixtures for DeepForest
import os

import matplotlib
import matplotlib.pyplot as plt
import pytest
import torch

# Configure matplotlib to use non-interactive backend for testing
matplotlib.use("Agg")  # Use non-interactive backend
plt.ioff()  # Turn off interactive mode

from deepforest import _ROOT, get_data, main, utilities

collect_ignore = ["setup.py"]


@pytest.fixture(autouse=True)
def cleanup_matplotlib():
    """Clean up matplotlib figures after each test to prevent memory leaks"""
    yield
    plt.close("all")  # Close all figures after each test


@pytest.fixture(scope="session")
def test_output_dir(tmp_path_factory):
    """Create a test output directory for saving plots and other test artifacts"""
    test_dir = tmp_path_factory.mktemp("test_outputs")
    return str(test_dir)


@pytest.fixture()
def config(tmp_path):
    cfg = utilities.load_config()
    cfg.train.fast_dev_run = True
    cfg.batch_size = 1
    cfg.log_root = str(tmp_path / "logs")
    return cfg


@pytest.fixture(scope="session")
def ROOT():
    return _ROOT


@pytest.fixture()
def two_class_m(tiny_detr, tmp_path):
    csv_file = get_data("testfile_multi.csv")
    root_dir = os.path.dirname(csv_file)
    return main.deepforest(
        config_args={
            "architecture": "automodel",
            "model": {"name": tiny_detr},
            "num_classes": 2,
            "label_dict": {"Alive": 0, "Dead": 1},
            "score_thresh": 1.0,
            "batch_size": 2,
            "log_root": str(tmp_path / "logs"),
            "train": {
                "csv_file": csv_file,
                "root_dir": root_dir,
                "fast_dev_run": True,
            },
            "validation": {
                "csv_file": csv_file,
                "root_dir": root_dir,
                "val_accuracy_interval": 1,
            },
        },
    )


@pytest.fixture(scope="session")
def pretrained_tree_model():
    """Load weecology/deepforest-tree weights once per test session."""
    return main.deepforest().model


@pytest.fixture()
def pretrained_m(pretrained_tree_model, tmp_path, monkeypatch):
    """Pretrained tree model with a fresh config per test (weights are shared across the session).

    Don't use this fixture in tests that modify weights (e.g. training or load_model);
    use a fresh or lightweight model such as tiny_retinanet instead.
    """
    csv_file = get_data("example.csv")
    root_dir = os.path.dirname(csv_file)
    pretrained_tree_model.eval()
    # Guard against unit tests which mutate thresholds, and reset here
    monkeypatch.setattr(
        pretrained_tree_model, "score_thresh", pretrained_tree_model.score_thresh
    )
    monkeypatch.setattr(
        pretrained_tree_model, "nms_thresh", pretrained_tree_model.nms_thresh
    )
    return main.deepforest(
        model=pretrained_tree_model,
        config_args={
            "batch_size": 2,
            "workers": 0,
            "log_root": str(tmp_path / "logs"),
            "train": {
                "csv_file": csv_file,
                "root_dir": root_dir,
                "fast_dev_run": True,
                "epochs": 2,
            },
            "validation": {
                "csv_file": csv_file,
                "root_dir": root_dir,
                "val_accuracy_interval": 1,
            },
        },
    )


@pytest.fixture(scope="session")
def pretrained_point_model():
    """Load the pretrained point model weights once per test session."""
    return main.deepforest(config="point").model


@pytest.fixture()
def m_point(pretrained_point_model, tmp_path):
    """Pretrained point model with a fresh config per test (weights are shared across the session).

    Don't use this fixture in tests that modify weights (e.g. training);
    deepcopy pretrained_point_model instead.
    """
    csv_file = get_data("example.csv")
    root_dir = os.path.dirname(csv_file)
    pretrained_point_model.eval()
    return main.deepforest(
        model=pretrained_point_model,
        config="point",
        config_args={
            "batch_size": 2,
            "workers": 0,
            "log_root": str(tmp_path / "logs"),
            "train": {
                "csv_file": csv_file,
                "root_dir": root_dir,
                "fast_dev_run": True,
                "epochs": 2,
            },
            "validation": {
                "csv_file": csv_file,
                "root_dir": root_dir,
                "val_accuracy_interval": 1,
            },
        },
    )


@pytest.fixture(scope="session")
def tiny_dinov3_encoder(tmp_path_factory):
    """A small, randomly initialized DINOv3 encoder saved to disk."""
    from transformers import DINOv3ViTConfig, DINOv3ViTImageProcessor, DINOv3ViTModel

    path = tmp_path_factory.mktemp("tiny-dinov3-encoder")
    config = DINOv3ViTConfig(
        hidden_size=32,
        intermediate_size=64,
        num_attention_heads=2,
        num_hidden_layers=1,
    )
    DINOv3ViTModel(config).save_pretrained(path)
    DINOv3ViTImageProcessor().save_pretrained(path)
    return str(path)


@pytest.fixture(scope="session")
def tiny_detr(tmp_path_factory):
    """A tiny, randomly initialized Deformable DETR model saved to disk."""
    from transformers import (
        DeformableDetrConfig,
        DeformableDetrForObjectDetection,
        DeformableDetrImageProcessor,
        ResNetConfig,
    )

    path = tmp_path_factory.mktemp("tiny-detr")
    backbone_config = ResNetConfig(
        num_channels=3,
        embedding_size=16,
        hidden_sizes=[16, 32, 64],
        depths=[1, 1, 1],
        layer_type="basic",
        out_features=["stage1", "stage2", "stage3"],
    )
    detr_config = DeformableDetrConfig(
        use_timm_backbone=False,
        backbone_config=backbone_config,
        d_model=32,
        encoder_layers=1,
        decoder_layers=2,
        encoder_attention_heads=2,
        decoder_attention_heads=2,
        encoder_ffn_dim=64,
        decoder_ffn_dim=64,
        num_queries=5,
        num_feature_levels=3,
        encoder_n_points=2,
        decoder_n_points=2,
        num_labels=1,
        id2label={0: "Tree"},
        label2id={"Tree": 0},
    )
    torch.manual_seed(0)
    DeformableDetrForObjectDetection(detr_config).save_pretrained(path)
    DeformableDetrImageProcessor(
        size={"shortest_edge": 64, "longest_edge": 128}
    ).save_pretrained(path)
    return str(path)


@pytest.fixture(scope="session")
def tiny_retinanet(tmp_path_factory):
    """A randomly initialized RetinaNet with small input size saved to disk."""
    from deepforest.models.retinanet import RetinaNetHub

    path = tmp_path_factory.mktemp("tiny-retinanet")
    model = RetinaNetHub(
        num_classes=1,
        label_dict={"Tree": 0},
        score_thresh=0.1,
        min_size=128,
        max_size=256,
    )
    model.save_pretrained(path)
    return str(path)


@pytest.fixture()
def m(tiny_detr, tmp_path):
    """DeepForest instance backed by tiny_detr for fast unit and plumbing tests."""
    csv_file = get_data("example.csv")
    root_dir = os.path.dirname(csv_file)
    return main.deepforest(
        config_args={
            "architecture": "automodel",
            "model": {"name": tiny_detr},
            "num_classes": 1,
            "label_dict": {"Tree": 0},
            "score_thresh": 0.0,  # Keep low-confidence boxes from randomly initialized weights
            "batch_size": 2,
            "workers": 0,
            "log_root": str(tmp_path / "logs"),
            "train": {
                "csv_file": csv_file,
                "root_dir": root_dir,
                "fast_dev_run": True,
                "epochs": 2,
            },
            "validation": {
                "csv_file": csv_file,
                "root_dir": root_dir,
                "val_accuracy_interval": 1,
            },
        },
    )
