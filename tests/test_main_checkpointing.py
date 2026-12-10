import math
import os
import shutil

import pandas as pd
import pytest
import torch
from omegaconf import OmegaConf

from deepforest import get_data, main, utilities

pytestmark = pytest.mark.integration

ARCHITECTURES = ["retinanet", "automodel", "retinanet_dinov3"]


def _base_config(
    architecture, tmp_path_factory, tiny_retinanet, tiny_detr, dinov3_encoder
):
    # Use small local models for fast checkpointing tests.
    model_name = {
        "retinanet": tiny_retinanet,
        "automodel": tiny_detr,
        "retinanet_dinov3": dinov3_encoder,
    }[architecture]
    return {
        "architecture": architecture,
        "model": {"name": model_name},
        "num_classes": 1,
        "label_dict": {"Tree": 0},
        "train": {
            "csv_file": get_data("OSBS_029.csv"),
            "root_dir": os.path.dirname(get_data("OSBS_029.csv")),
            "epochs": 1,
            "fast_dev_run": False,  # Required for multi-epoch testing
        },
        "validation": {
            "csv_file": get_data("OSBS_029.csv"),
            "root_dir": os.path.dirname(get_data("OSBS_029.csv")),
        },
        "log_root": str(tmp_path_factory.mktemp("logs")),
    }


@pytest.fixture
def config(architecture, tmp_path_factory, tiny_retinanet, tiny_detr, dinov3_encoder):
    return _base_config(
        architecture, tmp_path_factory, tiny_retinanet, tiny_detr, dinov3_encoder
    )


@pytest.fixture(scope="module")
def trained_checkpoint_factory(
    tmp_path_factory, tiny_retinanet, tiny_detr, dinov3_encoder
):
    """Train one 1-epoch checkpoint per architecture and share it across read-only
    checkpoint-loading / resume / finetune tests."""
    cache = {}

    def _get(architecture):
        if architecture not in cache:
            cfg = _base_config(
                architecture,
                tmp_path_factory,
                tiny_retinanet,
                tiny_detr,
                dinov3_encoder,
            )
            m = main.deepforest(config=cfg)
            m.trainer.fit(m)
            assert m.trainer.current_epoch == 1
            ckpt_path = f"{m.config.log_root}/pretrain.ckpt"
            hf_path = f"{m.config.log_root}/hf_ckpt"
            m.save_model(ckpt_path)
            m.model.save_pretrained(hf_path)
            cache[architecture] = {
                "config": cfg,
                "ckpt_path": ckpt_path,
                "hf_path": hf_path,
                "model_config": m.config,
                "label_dict": dict(m.label_dict),
                "numeric_to_label_dict": dict(m.numeric_to_label_dict),
                "score_thresh": m.config.score_thresh,
            }
        return cache[architecture]

    return _get


def state_dicts_equal(model_a, model_b):
    """Helper function to compare model state dicts"""
    state_dict_a = model_a.state_dict()
    state_dict_b = model_b.state_dict()

    assert state_dict_a.keys() == state_dict_b.keys(), "State dict keys do not match"

    for key in state_dict_a:
        tensor_a = state_dict_a[key]
        tensor_b = state_dict_b[key]

        assert torch.equal(tensor_a, tensor_b), f"Mismatch found in key: {key}"

    return True


@pytest.mark.parametrize("architecture", ARCHITECTURES)
def test_train_reload_checkpoint(architecture, trained_checkpoint_factory):
    """Test train and reload checkpoint"""
    info = trained_checkpoint_factory(architecture)

    # Load checkpoint
    loaded = main.deepforest.load_from_checkpoint(info["ckpt_path"])

    assert loaded.config.architecture == architecture


@pytest.mark.parametrize("architecture", ARCHITECTURES)
def test_train_and_resume(architecture, trained_checkpoint_factory, tmp_path):
    """Test resume training from checkpoint with modified config (typically for continuing training)"""
    info = trained_checkpoint_factory(architecture)

    # Load checkpoint and resume for 1 additional epoch
    loaded = main.deepforest.load_from_checkpoint(
        info["ckpt_path"],
        config_args={"train": {"epochs": 2}, "log_root": str(tmp_path)},
    )
    assert loaded.config.train.epochs == 2
    assert loaded.trainer.max_epochs == 2
    loaded.trainer.fit(loaded)
    assert loaded.trainer.current_epoch == 2

@pytest.mark.parametrize("architecture", ARCHITECTURES)
def test_train_fit_ckpt(architecture, config, trained_checkpoint_factory):
    """Test resume directly via fit (typically for interrupted training)"""
    info = trained_checkpoint_factory(architecture)

    # Resume from 1-epoch checkpoint to epoch 2
    m_resume = main.deepforest(config=config, config_args={"train": {"epochs": 2}})

    m_resume.trainer.fit(m_resume, ckpt_path=info["ckpt_path"])
    assert m_resume.trainer.current_epoch == 2


@pytest.mark.parametrize("architecture", ARCHITECTURES)
def test_pretrain_finetune(architecture, trained_checkpoint_factory, tmp_path):
    info = trained_checkpoint_factory(architecture)

    # Fine-tune on "new" data (same data for test)
    log_dir = str(tmp_path / "finetune")
    finetune = main.deepforest.load_from_checkpoint(
        info["ckpt_path"],
        config_args={
            "train": {
                "epochs": 1,
            },
            "log_root": log_dir,
        },
    )
    finetune.trainer.fit(finetune)
    finetune.save_model(f"{log_dir}/finetune.ckpt")
    assert finetune.config.log_root == log_dir

    os.remove(f"{log_dir}/finetune.ckpt")


@pytest.mark.parametrize("architecture", ARCHITECTURES)
def test_local_hf_checkpoint(architecture, trained_checkpoint_factory):
    """Test loading model.name from local checkpoint path"""
    info = trained_checkpoint_factory(architecture)

    # Load via model.name
    config_load = info["model_config"].copy()
    config_load.model.name = info["hf_path"]

    loaded = main.deepforest(config=config_load)

    assert loaded.config.architecture == architecture
    assert loaded.config.model.name == info["hf_path"]

@pytest.mark.parametrize("architecture", ARCHITECTURES)
def test_checkpoint_label_dict(config, tmp_path, architecture):
    """Test that the label dict is saved and loaded correctly from a checkpoint"""
    # Modify config to use a custom label
    csv_file = get_data("example.csv")
    df = pd.read_csv(csv_file)
    df["label"] = "Object"
    df.to_csv(os.path.join(tmp_path, "example.csv"), index=False)

    config["train"]["csv_file"] = os.path.join(tmp_path, "example.csv")
    config["train"]["root_dir"] = os.path.dirname(csv_file)
    config["train"]["fast_dev_run"] = True
    config["validation"]["csv_file"] = os.path.join(tmp_path, "example.csv")
    config["validation"]["root_dir"] = os.path.dirname(csv_file)
    config["label_dict"] = {"Object": 0}

    m = main.deepforest(config=config)
    m.trainer.fit(m)

    checkpoint_path = f"{tmp_path}/checkpoint.ckpt"
    m.trainer.save_checkpoint(checkpoint_path)
    m.model.save_pretrained(os.path.join(tmp_path, "hf_weights"))

    # Load and verify label dicts are preserved
    loaded = main.deepforest.load_from_checkpoint(checkpoint_path)
    assert loaded.label_dict == {"Object": 0}
    del loaded

    loaded_hf = main.deepforest(
        config={"model": {"name": os.path.join(tmp_path, "hf_weights")},
                "architecture": architecture}
    )
    assert loaded_hf.label_dict == {"Object": 0}

    os.remove(checkpoint_path)
    shutil.rmtree(os.path.join(tmp_path, "hf_weights"))

# This test requires "good' weights for tree detection
@pytest.mark.parametrize("architecture", ["retinanet"])
def test_save_and_reload_checkpoint(config):
    """Test that predictions are identical after saving and reloading checkpoint"""
    img_path = get_data(path="2019_YELL_2_528000_4978000_image_crop2.png")

    # Train model
    config["train"]["fast_dev_run"] = True
    config["model"]["name"] = "weecology/deepforest-tree"
    m = main.deepforest(config=config)
    m.create_trainer()
    m.trainer.fit(m)
    pred_after_train = m.predict_image(path=img_path)

    # Save checkpoint
    checkpoint_path = f"{m.config.log_root}/checkpoint.ckpt"
    m.save_model(checkpoint_path)

    # Reload and predict
    loaded = main.deepforest.load_from_checkpoint(
        checkpoint_path,
        config_args={
            "train": {
                "csv_file": config["train"]["csv_file"],
                "root_dir": config["train"]["root_dir"],
            },
            "validation": {
                "csv_file": config["validation"]["csv_file"],
                "root_dir": config["validation"]["root_dir"],
            },
        },
    )
    pred_after_reload = loaded.predict_image(path=img_path)

    # Verify predictions match
    assert not pred_after_train.empty
    assert not pred_after_reload.empty
    assert m.config == loaded.config
    assert state_dicts_equal(m.model, loaded.model)
    pd.testing.assert_frame_equal(pred_after_train, pred_after_reload)

    os.remove(checkpoint_path)

@pytest.mark.parametrize("architecture", ARCHITECTURES)
def test_load_from_checkpoint_with_overrides(architecture, trained_checkpoint_factory):
    """Test that config_args can override saved config when loading from checkpoint"""
    info = trained_checkpoint_factory(architecture)

    # Load with config_args overrides
    new_batch_size = 4
    new_epochs = 15
    loaded = main.deepforest.load_from_checkpoint(
        info["ckpt_path"],
        weights_only=True,
        config_args={"batch_size": new_batch_size,
                     "score_thresh": 0.9,
                     "train": {"epochs": new_epochs}},
    )

    # Verify the overrides were applied
    assert loaded.config.batch_size == new_batch_size
    assert loaded.config.train.epochs == new_epochs
    assert loaded.config.score_thresh != info["score_thresh"]
    assert loaded.config.score_thresh == 0.9
    # Verify other config values from checkpoint are preserved
    assert loaded.config.architecture == architecture


@pytest.mark.parametrize("architecture", ARCHITECTURES)
def test_load_from_checkpoint_with_config_dict(architecture, trained_checkpoint_factory):
    """Test that a full config dict can be passed directly when loading from checkpoint"""
    info = trained_checkpoint_factory(architecture)
    cfg = info["config"]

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
        info["ckpt_path"], weights_only=True, config=modified_config
    )

    # Verify the config overrides were applied
    assert loaded.config.batch_size == 8
    assert loaded.config.train.epochs == 20
    # Verify architecture is preserved
    assert loaded.config.architecture == architecture
    # Verify label_dict is preserved
    assert loaded.label_dict == info["label_dict"]
    assert loaded.numeric_to_label_dict == info["numeric_to_label_dict"]

# This test requires "good' weights for tree detection
@pytest.mark.parametrize("architecture", ["retinanet"])
def test_save_and_reload_weights(config, tmp_path):
    """Test saving and loading raw PyTorch state dict"""
    img_path = get_data(path="2019_YELL_2_528000_4978000_image_crop2.png")

    # Train model
    config["train"]["fast_dev_run"] = True
    config["model"]["name"] = "weecology/deepforest-tree"
    m = main.deepforest(config=config)
    m.create_trainer()
    m.trainer.fit(m)
    pred_after_train = m.predict_image(path=img_path)

    # Save raw state dict
    weights_path = f"{tmp_path}/weights.pt"
    torch.save(m.model.state_dict(), weights_path)

    # Create new model and load state dict
    loaded = main.deepforest(config=config)
    loaded.model.load_state_dict(torch.load(weights_path, weights_only=True))
    pred_after_reload = loaded.predict_image(path=img_path)

    # Verify predictions match
    assert not pred_after_train.empty
    assert not pred_after_reload.empty
    pd.testing.assert_frame_equal(pred_after_train, pred_after_reload)

    os.remove(weights_path)



@pytest.mark.parametrize("architecture", ARCHITECTURES)
def test_reload_multi_class(config, tmp_path):
    """Test reloading a multi-class model checkpoint"""
    # Configure for 2 classes with matching data
    csv_file = get_data("testfile_multi.csv")
    config["num_classes"] = 2
    config["label_dict"] = {"Alive": 0, "Dead": 1}
    config["batch_size"] = 2
    config["train"]["csv_file"] = csv_file
    config["train"]["root_dir"] = os.path.dirname(csv_file)
    config["train"]["fast_dev_run"] = True
    config["validation"]["csv_file"] = csv_file
    config["validation"]["root_dir"] = os.path.dirname(csv_file)

    # Train and save
    m = main.deepforest(config=config)
    m.trainer.fit(m)
    checkpoint_path = f"{tmp_path}/checkpoint.ckpt"
    m.save_model(checkpoint_path)
    before = m.trainer.validate(m)

    # Reload and validate
    loaded = main.deepforest.load_from_checkpoint(
        checkpoint_path,
        weights_only=True,
    )
    assert loaded.config.num_classes == 2
    loaded.create_trainer()
    after = loaded.trainer.validate(loaded)

    assert math.isclose(after[0]["val_loss"], before[0]["val_loss"], rel_tol=5e-2, abs_tol=5e-2)

    os.remove(checkpoint_path)


def test_load_config_missing_field(trained_checkpoint_factory, tmp_path):
    """Test that checkpoints load successfully when they're missing fields added to the schema."""
    base_ckpt = trained_checkpoint_factory("retinanet")["ckpt_path"]
    checkpoint_path = tmp_path / "checkpoint.pl"
    shutil.copy(base_ckpt, checkpoint_path)

    checkpoint = torch.load(checkpoint_path)
    saved_config = checkpoint["hyper_parameters"]["config"]
    del saved_config["batch_size"]
    torch.save(checkpoint, checkpoint_path)

    loaded = main.deepforest.load_from_checkpoint(checkpoint_path)
    assert isinstance(loaded.config.batch_size, int)


def test_config_additional_field(trained_checkpoint_factory, tmp_path):
    """Test that checkpoints with extra fields not in schema still load successfully."""
    base_ckpt = trained_checkpoint_factory("retinanet")["ckpt_path"]
    checkpoint_path = tmp_path / "checkpoint.pl"
    shutil.copy(base_ckpt, checkpoint_path)

    checkpoint = torch.load(checkpoint_path)
    saved_config = checkpoint["hyper_parameters"]["config"]
    saved_config["new_flag"] = "test_value"
    torch.save(checkpoint, checkpoint_path)

    loaded = main.deepforest.load_from_checkpoint(checkpoint_path)
    assert loaded.config.new_flag == "test_value"


def test_load_checkpoint_with_dictconfig(trained_checkpoint_factory, tmp_path):
    """Test that we can load an older checkpoint with a DictConfig in it."""
    info = trained_checkpoint_factory("retinanet")
    base_ckpt = info["ckpt_path"]
    expected_config = info["model_config"]
    checkpoint_path = tmp_path / "checkpoint.pl"
    shutil.copy(base_ckpt, checkpoint_path)

    checkpoint = torch.load(checkpoint_path, weights_only=False)
    saved_config = checkpoint["hyper_parameters"]["config"]
    checkpoint["hyper_parameters"]["config"] = OmegaConf.create(saved_config)
    torch.save(checkpoint, checkpoint_path)

    loaded = main.deepforest.load_from_checkpoint(checkpoint_path, weights_only=False)
    assert loaded.config == expected_config

    loaded.trainer.fit(loaded)
    loaded.save_model(checkpoint_path)
    fixed = main.deepforest.load_from_checkpoint(checkpoint_path)
    assert fixed.config == expected_config
