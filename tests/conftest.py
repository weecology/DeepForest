# Fixtures model to only download model once
# download latest release
import os
import urllib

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
def m(download_release, tmp_path_factory):
    csv_file = get_data("example.csv")
    root_dir = os.path.dirname(csv_file)
    m = main.deepforest(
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
    m.load_model("weecology/deepforest-tree")
    return m


@pytest.fixture(scope="session")
def m_point(download_release, tmp_path_factory):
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
