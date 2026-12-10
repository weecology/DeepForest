import os

import pytest
import yaml
from omegaconf import OmegaConf

from deepforest import get_data, main, utilities
from deepforest.conf import schema


@pytest.fixture()
def small_model(dummy_box_model, tmp_path):
    """Lightweight model for config and optimizer tests."""
    csv_file = get_data("OSBS_029.csv")
    return main.deepforest(
        model=dummy_box_model,
        config_args={
            "train": {
                "csv_file": csv_file,
                "root_dir": os.path.dirname(csv_file),
                "fast_dev_run": True,
            },
            "log_root": str(tmp_path / "logs"),
        },
    )


# Test that the default configuration can be correctly loaded into the schema template.
def test_default_config_schema():
    # Schema + config
    base = OmegaConf.structured(schema.Config)
    config_path = get_data("config.yaml")

    default_config = OmegaConf.load(config_path)
    config = OmegaConf.merge(base, default_config)

    assert isinstance(config, type(base))


def test_config_main_dictconfig(dummy_box_model):
    base = OmegaConf.structured(schema.Config)
    m = main.deepforest(model=dummy_box_model, config=base)
    assert m.config.model.name == "weecology/deepforest-tree"


def test_config_main_empty_config(dummy_box_model):
    m = main.deepforest(model=dummy_box_model, config=None)
    assert m.config.model.name == "weecology/deepforest-tree"


def test_custom_config_file(tmp_path, tiny_retinanet):
    # Verify that we can use a custom config file which overrides the default
    config = {
        "model": {"name": tiny_retinanet},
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


def test_strict_mode_rejects_unknown_fields():
    """Test that strict mode rejects configs with unknown fields."""
    from omegaconf import errors as omegaconf_errors

    # Try to load a config with an unknown field in strict mode
    config_with_unknown_field = {"unknown_field": "value"}

    with pytest.raises(omegaconf_errors.ConfigKeyError):
        utilities.load_config(overrides=config_with_unknown_field, strict=True)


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
