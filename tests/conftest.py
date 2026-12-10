# Shared test fixtures for DeepForest
import copy
import os

import matplotlib
import matplotlib.pyplot as plt
import pytest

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


@pytest.fixture(scope="session")
def two_class_m(tmp_path_factory):
    csv_file = get_data("testfile_multi.csv")
    root_dir = os.path.dirname(csv_file)
    return main.deepforest(
        config_args={
            "num_classes": 2,
            "label_dict": {"Alive": 0, "Dead": 1},
            "batch_size": 2,
            "log_root": str(tmp_path_factory.mktemp("logs")),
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
        }
    )


@pytest.fixture(scope="session")
def pretrained_tree_model(tmp_path_factory):
    """Load weecology/deepforest-tree once per test session."""
    csv_file = get_data("example.csv")
    root_dir = os.path.dirname(csv_file)
    return main.deepforest(
        config_args={
            "batch_size": 2,
            "workers": 0,
            "log_root": str(tmp_path_factory.mktemp("logs")),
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
        }
    )


@pytest.fixture()
def m(pretrained_tree_model):
    """Shared pretrained tree model with config/trainer reset after each test.

    Tests that mutate model weights (training or load_model) should use a fresh
    or lightweight model (e.g. dinov3_encoder) instead of this fixture.
    """
    orig_config = copy.deepcopy(pretrained_tree_model.config)
    orig_labels = dict(pretrained_tree_model.label_dict)
    orig_score = pretrained_tree_model.model.score_thresh
    orig_nms = pretrained_tree_model.model.nms_thresh
    yield pretrained_tree_model
    pretrained_tree_model.config = orig_config
    pretrained_tree_model.set_labels(orig_labels)
    pretrained_tree_model.model.score_thresh = orig_score
    pretrained_tree_model.model.nms_thresh = orig_nms
    pretrained_tree_model.existing_train_dataloader = None
    pretrained_tree_model.existing_val_dataloader = None
    pretrained_tree_model.predictions = []
    pretrained_tree_model.targets = {}
    pretrained_tree_model.model.eval()
    pretrained_tree_model.create_trainer()


@pytest.fixture(scope="session")
def m_point(tmp_path_factory):
    csv_file = get_data("example.csv")
    root_dir = os.path.dirname(csv_file)
    return main.deepforest(
        config="point",
        config_args={
            "batch_size": 2,
            "workers": 0,
            "log_root": str(tmp_path_factory.mktemp("logs")),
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
def dinov3_encoder(tmp_path_factory):
    """A small, randomly initialized DINOv3 encoder saved to disk."""
    from transformers import DINOv3ViTConfig, DINOv3ViTImageProcessor, DINOv3ViTModel

    path = tmp_path_factory.mktemp("dinov3-encoder")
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
def micro_detr(tmp_path_factory):
    """A tiny, randomly initialized Deformable DETR model saved to disk."""
    from transformers import (
        DeformableDetrConfig,
        DeformableDetrForObjectDetection,
        DeformableDetrImageProcessor,
        ResNetConfig,
    )

    path = tmp_path_factory.mktemp("micro-detr")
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
    DeformableDetrForObjectDetection(detr_config).save_pretrained(path)
    DeformableDetrImageProcessor(
        size={"shortest_edge": 64, "longest_edge": 128}
    ).save_pretrained(path)
    return str(path)
