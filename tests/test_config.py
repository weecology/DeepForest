from omegaconf import OmegaConf
import os
import shutil
import pytest
import torch
import yaml

from deepforest import main, get_data, utilities
from deepforest.conf import schema


@pytest.fixture(scope="module")
def small_model(micro_detr, tmp_path_factory):
    """Lightweight real model for config and optimizer tests."""
    csv_file = get_data("OSBS_029.csv")
    return main.deepforest(
        config_args={
            "architecture": "automodel",
            "model": {"name": micro_detr},
            "train": {
                "csv_file": csv_file,
                "root_dir": os.path.dirname(csv_file),
                "fast_dev_run": True,
            },
            "log_root": str(tmp_path_factory.mktemp("logs")),
        },
    )


@pytest.fixture(scope="module")
def small_checkpoint(small_model, tmp_path_factory):
    """Save a lightweight checkpoint once for config schema compatibility tests."""
    small_model.trainer.fit(small_model)
    ckpt_path = tmp_path_factory.mktemp("ckpts") / "checkpoint.pl"
    small_model.save_model(ckpt_path)
    return ckpt_path, small_model.config


# Test that the default configuration can be correctly loaded into the schema template.
def test_default_config_schema():

    # Schema + config
    base = OmegaConf.structured(schema.Config)
    config_path = get_data("config.yaml")

    default_config = OmegaConf.load(config_path)
    config = OmegaConf.merge(base, default_config)

    assert isinstance(config, type(base))

def test_config_main_dictconfig():
    base = OmegaConf.structured(schema.Config)
    m = main.deepforest(config=base)
    assert m.config.model.name == "weecology/deepforest-tree"

def test_config_main_empty_config():
    m = main.deepforest(config=None)
    assert m.config.model.name == "weecology/deepforest-tree"

def test_custom_config_file(tmp_path, micro_detr):
    # Verify that we can use a custom config file which overrides the default
    config = {
        "architecture": "automodel",
        "model": {"name": micro_detr},
        "num_classes": 1,
        "label_dict": {
            "foo": 0
        },
        "log_root": str(tmp_path),
    }

    config_path = tmp_path / "custom-config.yaml"
    with open(config_path, 'w') as fp:
        yaml.dump(config, fp)

    m = main.deepforest(config = str(config_path))
    assert 'foo' in m.config.label_dict
    assert 'Tree' not in m.config.label_dict


def test_load_config_missing_field(small_checkpoint, tmp_path):
    """Test that checkpoints load successfully when they're
    missing fields added to the schema
    """
    base_ckpt, _ = small_checkpoint
    checkpoint_path = tmp_path / "checkpoint.pl"
    shutil.copy(base_ckpt, checkpoint_path)

    # Load the checkpoint and remove "batch size"
    checkpoint = torch.load(checkpoint_path)
    saved_config = checkpoint['hyper_parameters']['config']
    del saved_config['batch_size']
    torch.save(checkpoint, checkpoint_path)

    # Load the checkpoint
    loaded = main.deepforest.load_from_checkpoint(checkpoint_path)
    assert isinstance(loaded.config.batch_size, int)

def test_config_additional_field(small_checkpoint, tmp_path):
    """Test that checkpoints with extra fields not in schema still load successfully,
    such as added config items in newer versions of DeepForest.
    """
    base_ckpt, _ = small_checkpoint
    checkpoint_path = tmp_path / "checkpoint.pl"
    shutil.copy(base_ckpt, checkpoint_path)

    # Load the checkpoint and add a field not in the current schema
    checkpoint = torch.load(checkpoint_path)
    saved_config = checkpoint['hyper_parameters']['config']
    saved_config['new_flag'] = 'test_value'
    torch.save(checkpoint, checkpoint_path)

    # Load the checkpoint
    loaded = main.deepforest.load_from_checkpoint(checkpoint_path)
    assert loaded.config.new_flag == 'test_value'

def test_strict_mode_rejects_unknown_fields():
    """Test that strict mode rejects configs with unknown fields."""
    from omegaconf import errors as omegaconf_errors

    # Try to load a config with an unknown field in strict mode
    config_with_unknown_field = {"unknown_field": "value"}

    with pytest.raises(omegaconf_errors.ConfigKeyError):
        utilities.load_config(overrides=config_with_unknown_field, strict=True)

def test_load_checkpoint_with_dictconfig(small_checkpoint, tmp_path):
    """Test that we can load an older checkpoint with a DictConfig in it.
    """
    base_ckpt, expected_config = small_checkpoint
    checkpoint_path = tmp_path / "checkpoint.pl"
    shutil.copy(base_ckpt, checkpoint_path)

    # Load the checkpoint and replace the config dict with a DictConfig
    checkpoint = torch.load(checkpoint_path, weights_only=False)
    saved_config = checkpoint['hyper_parameters']['config']
    checkpoint['hyper_parameters']['config'] = OmegaConf.create(saved_config)
    torch.save(checkpoint, checkpoint_path)

    # Load the checkpoint with "unsafe" weights_only
    loaded = main.deepforest.load_from_checkpoint(checkpoint_path, weights_only=False)
    assert loaded.config == expected_config

    # Check if we save + reload, this gets fixed.
    loaded.trainer.fit(loaded)
    loaded.save_model(checkpoint_path)
    fixed = main.deepforest.load_from_checkpoint(checkpoint_path)
    assert fixed.config == expected_config


@pytest.mark.parametrize("optimizer_type,optimizer_class", [
    ("Adam", "Adam"),
    ("AdamW", "AdamW"),
    ("SGD", "SGD"),
])
def test_configure_optimizer_types(small_model, monkeypatch, optimizer_type, optimizer_class):
    monkeypatch.setattr(small_model.config.train.optimizer, "type", optimizer_type)
    result = small_model.configure_optimizers()
    optimizer = result if not isinstance(result, dict) else result["optimizer"]
    assert type(optimizer).__name__ == optimizer_class


def test_configure_optimizers_unknown_optimizer(small_model, monkeypatch):
    monkeypatch.setattr(small_model.config.train.optimizer, "type", "unknown_optimizer")
    with pytest.raises(ValueError, match="Unknown optimizer type"):
        small_model.configure_optimizers()


def test_configure_optimizers_unknown_scheduler(small_model, monkeypatch):
    monkeypatch.setattr(small_model.config.train.scheduler, "type", "unknown_scheduler")
    with pytest.raises(ValueError, match="Unknown scheduler type"):
        small_model.configure_optimizers()
