import math
import os
import shutil

import pandas as pd
import pytest
import torch

from deepforest import get_data, main

pytestmark = pytest.mark.integration


def _base_config(
    architecture, tmp_path_factory, tiny_retinanet, tiny_detr, dinov3_encoder
):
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


class _ArchitectureCheckpointingBase:
    """Per-architecture save/reload/resume checkpointing mechanics.

    Subclassed per architecture so ``--dist loadscope`` schedules each
    architecture onto its own worker in parallel.
    """

    architecture: str

    @pytest.fixture
    def config(self, tmp_path_factory, tiny_retinanet, tiny_detr, dinov3_encoder):
        return _base_config(
            self.architecture,
            tmp_path_factory,
            tiny_retinanet,
            tiny_detr,
            dinov3_encoder,
        )

    @pytest.fixture(scope="class")
    @classmethod
    def trained_checkpoint(
        cls, tmp_path_factory, tiny_retinanet, tiny_detr, dinov3_encoder
    ):
        """Train one 1-epoch checkpoint once per architecture class."""
        cfg = _base_config(
            cls.architecture,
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
        return {
            "config": cfg,
            "ckpt_path": ckpt_path,
            "hf_path": hf_path,
            "model_config": m.config,
            "label_dict": dict(m.label_dict),
            "numeric_to_label_dict": dict(m.numeric_to_label_dict),
            "score_thresh": m.config.score_thresh,
        }

    def test_train_reload_checkpoint(self, trained_checkpoint):
        """Test train and reload checkpoint."""
        loaded = main.deepforest.load_from_checkpoint(trained_checkpoint["ckpt_path"])
        assert loaded.config.architecture == self.architecture

    def test_train_and_resume(self, trained_checkpoint, tmp_path):
        """Test resume training from checkpoint with modified config."""
        loaded = main.deepforest.load_from_checkpoint(
            trained_checkpoint["ckpt_path"],
            config_args={"train": {"epochs": 2}, "log_root": str(tmp_path)},
        )
        assert loaded.config.train.epochs == 2
        assert loaded.trainer.max_epochs == 2
        loaded.trainer.fit(loaded)
        assert loaded.trainer.current_epoch == 2

    def test_train_fit_ckpt(self, config, trained_checkpoint):
        """Test resume directly via fit (typically for interrupted training)."""
        m_resume = main.deepforest(config=config, config_args={"train": {"epochs": 2}})
        m_resume.trainer.fit(m_resume, ckpt_path=trained_checkpoint["ckpt_path"])
        assert m_resume.trainer.current_epoch == 2

    def test_pretrain_finetune(self, trained_checkpoint, tmp_path):
        log_dir = str(tmp_path / "finetune")
        finetune = main.deepforest.load_from_checkpoint(
            trained_checkpoint["ckpt_path"],
            config_args={
                "train": {"epochs": 1},
                "log_root": log_dir,
            },
        )
        finetune.trainer.fit(finetune)
        finetune.save_model(f"{log_dir}/finetune.ckpt")
        assert finetune.config.log_root == log_dir
        os.remove(f"{log_dir}/finetune.ckpt")

    def test_local_hf_checkpoint(self, trained_checkpoint):
        """Test loading model.name from local checkpoint path."""
        config_load = trained_checkpoint["model_config"].copy()
        config_load.model.name = trained_checkpoint["hf_path"]

        loaded = main.deepforest(config=config_load)

        assert loaded.config.architecture == self.architecture
        assert loaded.config.model.name == trained_checkpoint["hf_path"]

    def test_checkpoint_label_dict(self, config, tmp_path):
        """Test that the label dict is saved and loaded correctly from a checkpoint."""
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

        loaded = main.deepforest.load_from_checkpoint(checkpoint_path)
        assert loaded.label_dict == {"Object": 0}
        del loaded

        loaded_hf = main.deepforest(
            config={
                "model": {"name": os.path.join(tmp_path, "hf_weights")},
                "architecture": self.architecture,
            }
        )
        assert loaded_hf.label_dict == {"Object": 0}

        os.remove(checkpoint_path)
        shutil.rmtree(os.path.join(tmp_path, "hf_weights"))

    def test_reload_multi_class(self, config, tmp_path):
        """Test reloading a multi-class model checkpoint."""
        csv_file = get_data("testfile_multi.csv")
        config["num_classes"] = 2
        config["label_dict"] = {"Alive": 0, "Dead": 1}
        config["batch_size"] = 2
        config["train"]["csv_file"] = csv_file
        config["train"]["root_dir"] = os.path.dirname(csv_file)
        config["train"]["fast_dev_run"] = True
        config["validation"]["csv_file"] = csv_file
        config["validation"]["root_dir"] = os.path.dirname(csv_file)

        m = main.deepforest(config=config)
        m.trainer.fit(m)
        checkpoint_path = f"{tmp_path}/checkpoint.ckpt"
        m.save_model(checkpoint_path)
        before = m.trainer.validate(m)

        loaded = main.deepforest.load_from_checkpoint(
            checkpoint_path,
            weights_only=True,
        )
        assert loaded.config.num_classes == 2
        loaded.create_trainer()
        after = loaded.trainer.validate(loaded)

        assert math.isclose(
            after[0]["val_loss"], before[0]["val_loss"], rel_tol=5e-2, abs_tol=5e-2
        )

        os.remove(checkpoint_path)


class TestRetinaNetCheckpointing(_ArchitectureCheckpointingBase):
    architecture = "retinanet"

    def test_save_and_reload_weights(self, config, tmp_path):
        """Test saving and loading raw PyTorch state dict."""
        img_path = get_data(path="2019_YELL_2_528000_4978000_image_crop2.png")

        config["train"]["fast_dev_run"] = True
        config["score_thresh"] = 0.0
        config["detections_per_img"] = 5
        m = main.deepforest(config=config)
        m.create_trainer()
        m.trainer.fit(m)
        pred_after_train = m.predict_image(path=img_path)

        weights_path = f"{tmp_path}/weights.pt"
        torch.save(m.model.state_dict(), weights_path)

        loaded = main.deepforest(config=config)
        loaded.model.load_state_dict(torch.load(weights_path, weights_only=True))
        pred_after_reload = loaded.predict_image(path=img_path)

        assert not pred_after_train.empty
        assert not pred_after_reload.empty
        pd.testing.assert_frame_equal(pred_after_train, pred_after_reload)

        os.remove(weights_path)


class TestAutoModelCheckpointing(_ArchitectureCheckpointingBase):
    architecture = "automodel"


class TestDinov3Checkpointing(_ArchitectureCheckpointingBase):
    architecture = "retinanet_dinov3"
