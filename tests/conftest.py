# Fixtures model to only download model once
# download latest release
import os
import urllib

import pytest
import matplotlib
import matplotlib.pyplot as plt

# Configure matplotlib to use non-interactive backend for testing
matplotlib.use('Agg')  # Use non-interactive backend
plt.ioff()  # Turn off interactive mode

from deepforest import _ROOT
from deepforest import get_data
from deepforest import main
from deepforest import utilities


collect_ignore = ['setup.py']


@pytest.fixture(autouse=True)
def cleanup_matplotlib():
    """Clean up matplotlib figures after each test to prevent memory leaks"""
    yield
    plt.close('all')  # Close all figures after each test


@pytest.fixture(scope="session")
def test_output_dir(tmp_path_factory):
    """Create a test output directory for saving plots and other test artifacts"""
    test_dir = tmp_path_factory.mktemp("test_outputs")
    return str(test_dir)


@pytest.fixture(scope="session")
def config(tmp_path_factory):
    config = utilities.load_config()
    config.train.fast_dev_run = True
    config.batch_size = 1
    config.log_root = str(tmp_path_factory.mktemp("logs"))
    return config


@pytest.fixture(scope="session")
def download_release():
    print("running fixtures")
    try:
        main.deepforest().load_model("weecology/deepforest-tree")
    except urllib.error.URLError:
        # Add a edge case in case no internet access.
        pass


@pytest.fixture(scope="session")
def ROOT():
    return _ROOT


@pytest.fixture(scope="session")
def two_class_m(tmp_path_factory):
    m = main.deepforest(config_args={"num_classes": 2, "label_dict": {"Alive": 0, "Dead": 1}})
    m.config.train.csv_file = get_data("testfile_multi.csv")
    m.config.train.root_dir = os.path.dirname(get_data("testfile_multi.csv"))
    m.config.train.fast_dev_run = True
    m.config.batch_size = 2
    m.config.validation.csv_file = get_data("testfile_multi.csv")
    m.config.validation.root_dir = os.path.dirname(get_data("testfile_multi.csv"))
    m.config.validation.val_accuracy_interval = 1
    m.config.log_root = str(tmp_path_factory.mktemp("logs"))

    m.create_trainer()

    return m


@pytest.fixture(scope="session")
def m(download_release, tmp_path_factory):
    m = main.deepforest()
    m.config.train.csv_file = get_data("example.csv")
    m.config.train.root_dir = os.path.dirname(get_data("example.csv"))
    m.config.train.fast_dev_run = True
    m.config.batch_size = 2
    m.config.validation.csv_file = get_data("example.csv")
    m.config.validation.root_dir = os.path.dirname(get_data("example.csv"))
    m.config.workers = 0
    m.config.validation.val_accuracy_interval = 1
    m.config.train.epochs = 2
    m.config.log_root = str(tmp_path_factory.mktemp("logs"))

    m.create_trainer()
    m.load_model("weecology/deepforest-tree")

    return m

@pytest.fixture(scope="session")
def m_point(download_release, tmp_path_factory):
    m = main.deepforest(config="point")
    m.config.train.csv_file = get_data("example.csv")
    m.config.train.root_dir = os.path.dirname(get_data("example.csv"))
    m.config.train.fast_dev_run = True
    m.config.batch_size = 2
    m.config.validation.csv_file = get_data("example.csv")
    m.config.validation.root_dir = os.path.dirname(get_data("example.csv"))
    m.config.workers = 0
    m.config.validation.val_accuracy_interval = 1
    m.config.train.epochs = 2
    m.config.log_root = str(tmp_path_factory.mktemp("logs"))

    m.create_trainer()

    return m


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
