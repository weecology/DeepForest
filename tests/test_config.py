import os
import shutil

import pytest
import torch
import yaml
from omegaconf import OmegaConf

from deepforest import get_data, main, utilities
from deepforest.conf import schema


@pytest.fixture(scope="module")
def tiny_detr_checkpoint(tiny_detr, tmp_path_factory):
    """Save one lightweight DETR checkpoint once for config/schema reload unit tests."""
    csv_file = get_data("OSBS_029.csv")
    root_dir = os.path.dirname(csv_file)
    log_root = str(tmp_path_factory.mktemp("ckpt_logs"))
    cfg = {
        "architecture": "automodel",
        "model": {"name": tiny_detr},
        "num_classes": 1,
        "label_dict": {"Tree": 0},
        "train": {
            "csv_file": csv_file,
            "root_dir": root_dir,
            "epochs": 1,
            "fast_dev_run": False,
        },
        "validation": {
            "csv_file": csv_file,
            "root_dir": root_dir,
        },
        "log_root": log_root,
    }
    m = main.deepforest(config=cfg)
    m.trainer.fit(m)
    ckpt_path = f"{log_root}/pretrain.ckpt"
    m.save_model(ckpt_path)
    return {
        "config": cfg,
        "ckpt_path": ckpt_path,
        "model_config": m.config,
        "label_dict": dict(m.label_dict),
        "numeric_to_label_dict": dict(m.numeric_to_label_dict),
        "score_thresh": m.config.score_thresh,
    }


# Test that the default configuration can be correctly loaded into the schema template.
def test_default_config_schema():

    # Schema + config
    base = OmegaConf.structured(schema.Config)
    config_path = get_data("config.yaml")

    default_config = OmegaConf.load(config_path)
    config = OmegaConf.merge(base, default_config)

    assert isinstance(config, type(base))


def test_config_main_dictconfig(m):
    base = OmegaConf.structured(schema.Config)
    df = main.deepforest(model=m.model, config=base)
    assert df.config.model.name == "weecology/deepforest-tree"


def test_config_main_empty_config(m):
    df = main.deepforest(model=m.model, config=None)
    assert df.config.model.name == "weecology/deepforest-tree"


def test_custom_config_file(tmp_path, tiny_detr):
    # Verify that we can use a custom config file which overrides the default
    config = {
        "architecture": "automodel",
        "model": {"name": tiny_detr},
        "num_classes": 1,
        "label_dict": {"foo": 0},
        "log_root": str(tmp_path),
    }

    config_path = tmp_path / "custom-config.yaml"
    with open(config_path, "w") as fp:
        yaml.dump(config, fp)

    m = main.deepforest(config=str(config_path))
    assert "foo" in m.config.label_dict
    assert "Tree" not in m.config.label_dict


def test_load_config_missing_field(tiny_detr_checkpoint, tmp_path):
    """Test that checkpoints load successfully when they're
    missing fields added to the schema
    """
    checkpoint_path = tmp_path / "checkpoint.pl"
    shutil.copy(tiny_detr_checkpoint["ckpt_path"], checkpoint_path)

    # Load the checkpoint and remove "batch size"
    checkpoint = torch.load(checkpoint_path)
    saved_config = checkpoint["hyper_parameters"]["config"]
    del saved_config["batch_size"]
    torch.save(checkpoint, checkpoint_path)

    # Load the checkpoint
    loaded = main.deepforest.load_from_checkpoint(checkpoint_path)
    assert isinstance(loaded.config.batch_size, int)


def test_config_additional_field(tiny_detr_checkpoint, tmp_path):
    """Test that checkpoints with extra fields not in schema still load successfully,
    such as added config items in newer versions of DeepForest.
    """
    checkpoint_path = tmp_path / "checkpoint.pl"
    shutil.copy(tiny_detr_checkpoint["ckpt_path"], checkpoint_path)

    # Load the checkpoint and add a field not in the current schema
    checkpoint = torch.load(checkpoint_path)
    saved_config = checkpoint["hyper_parameters"]["config"]
    saved_config["new_flag"] = "test_value"
    torch.save(checkpoint, checkpoint_path)

    # Load the checkpoint
    loaded = main.deepforest.load_from_checkpoint(checkpoint_path)
    assert loaded.config.new_flag == "test_value"


def test_strict_mode_rejects_unknown_fields():
    """Test that strict mode rejects configs with unknown fields."""
    from omegaconf import errors as omegaconf_errors

    # Try to load a config with an unknown field in strict mode
    config_with_unknown_field = {"unknown_field": "value"}

    with pytest.raises(omegaconf_errors.ConfigKeyError):
        utilities.load_config(overrides=config_with_unknown_field, strict=True)


def test_load_checkpoint_with_dictconfig(tiny_detr_checkpoint, tmp_path):
    """Test that we can load an older checkpoint with a DictConfig in it."""
    expected_config = tiny_detr_checkpoint["model_config"]
    checkpoint_path = tmp_path / "checkpoint.pl"
    shutil.copy(tiny_detr_checkpoint["ckpt_path"], checkpoint_path)

    # Load the checkpoint and replace the config dict with a DictConfig
    checkpoint = torch.load(checkpoint_path, weights_only=False)
    saved_config = checkpoint["hyper_parameters"]["config"]
    checkpoint["hyper_parameters"]["config"] = OmegaConf.create(saved_config)
    torch.save(checkpoint, checkpoint_path)

    # Load the checkpoint with "unsafe" weights_only
    loaded = main.deepforest.load_from_checkpoint(checkpoint_path, weights_only=False)
    assert loaded.config == expected_config

    # Check if we save + reload, this gets fixed.
    loaded.trainer.fit(loaded)
    loaded.save_model(checkpoint_path)
    fixed = main.deepforest.load_from_checkpoint(checkpoint_path)
    assert fixed.config == expected_config


@pytest.mark.parametrize(
    "optimizer_type,optimizer_class",
    [
        ("Adam", "Adam"),
        ("AdamW", "AdamW"),
        ("SGD", "SGD"),
    ],
)
def test_configure_optimizer_types(m, monkeypatch, optimizer_type, optimizer_class):
    monkeypatch.setattr(m.config.train.optimizer, "type", optimizer_type)
    result = m.configure_optimizers()
    optimizer = result if not isinstance(result, dict) else result["optimizer"]
    assert type(optimizer).__name__ == optimizer_class


def test_configure_optimizers_unknown_optimizer(m, monkeypatch):
    monkeypatch.setattr(m.config.train.optimizer, "type", "unknown_optimizer")
    with pytest.raises(ValueError, match="Unknown optimizer type"):
        m.configure_optimizers()


def test_configure_optimizers_unknown_scheduler(m, monkeypatch):
    monkeypatch.setattr(m.config.train.scheduler, "type", "unknown_scheduler")
    with pytest.raises(ValueError, match="Unknown scheduler type"):
        m.configure_optimizers()


def test_load_from_checkpoint_with_overrides(tiny_detr_checkpoint):
    """Test that config_args can override saved config when loading from checkpoint"""
    # Load with config_args overrides
    new_batch_size = 4
    new_epochs = 15
    loaded = main.deepforest.load_from_checkpoint(
        tiny_detr_checkpoint["ckpt_path"],
        weights_only=True,
        config_args={
            "batch_size": new_batch_size,
            "score_thresh": 0.9,
            "train": {"epochs": new_epochs},
        },
    )

    # Verify the overrides were applied
    assert loaded.config.batch_size == new_batch_size
    assert loaded.config.train.epochs == new_epochs
    assert loaded.config.score_thresh != tiny_detr_checkpoint["score_thresh"]
    assert loaded.config.score_thresh == 0.9
    # Verify other config values from checkpoint are preserved
    assert loaded.config.architecture == "automodel"


def test_load_from_checkpoint_with_config_dict(tiny_detr_checkpoint):
    """Test that a full config dict can be passed directly when loading from checkpoint"""
    cfg = tiny_detr_checkpoint["config"]

    # Create a modified config with different training parameters
    modified_config = utilities.load_config(
        overrides={
            "architecture": cfg["architecture"],
            "batch_size": 8,
            "train": {"epochs": 20},
            "model": {"name": cfg["model"]["name"]},
            "label_dict": cfg["label_dict"],
            "num_classes": cfg["num_classes"],
        }
    )

    # Load with full config dict (as done in CLI)
    loaded = main.deepforest.load_from_checkpoint(
        tiny_detr_checkpoint["ckpt_path"], weights_only=True, config=modified_config
    )

    # Verify the config overrides were applied
    assert loaded.config.batch_size == 8
    assert loaded.config.train.epochs == 20
    # Verify architecture is preserved
    assert loaded.config.architecture == "automodel"
    # Verify label_dict is preserved
    assert loaded.label_dict == tiny_detr_checkpoint["label_dict"]
    assert loaded.numeric_to_label_dict == tiny_detr_checkpoint["numeric_to_label_dict"]
