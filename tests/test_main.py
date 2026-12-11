# Unit and plumbing tests for deepforest.main
import copy
import importlib.util
import math
import os
import shutil
import unittest.mock as mock

import cv2
import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import rasterio as rio
import shapely
import torch
from PIL import Image
from pytorch_lightning import Trainer
from pytorch_lightning.callbacks import Callback
from pytorch_lightning.loggers import TensorBoardLogger
from torch.utils.data import DataLoader

from deepforest import get_data, main, model
from deepforest.datasets import prediction
from deepforest.metrics import RecallPrecision
from deepforest.models.retinanet import RetinaNetHub
from deepforest.utilities import format_geometry
from deepforest.visualize import plot_results

ALL_ARCHITECTURES = ["retinanet", "automodel"]


@pytest.fixture()
def small_m(dummy_box_model, tmp_path):
    """Lightweight isolated nn.Module for training and plumbing tests."""
    csv_file = get_data("example.csv")
    root_dir = os.path.dirname(csv_file)
    return main.deepforest(
        model=dummy_box_model,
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


@pytest.fixture()
def m_without_release(small_m):
    return small_m


@pytest.fixture()
def path():
    return get_data(path="OSBS_029.tif")


def test_create_trainer_uses_runtime_config(dummy_box_model, monkeypatch):
    captured_kwargs = {}

    class FakeTrainer:
        def __init__(self, **kwargs):
            captured_kwargs.update(kwargs)

    monkeypatch.setattr(main.pl, "Trainer", FakeTrainer)

    m = main.deepforest(
        model=dummy_box_model,
        config_args={
            "num_classes": 1,
            "label_dict": {"Tree": 0},
        },
    )

    m.config.devices = 2
    m.config.accelerator = "gpu"
    m.config.num_nodes = 3
    m.config.strategy = "ddp"
    m.config.precision = "16-mixed"
    m.config.sync_batchnorm = True
    m.config.use_distributed_sampler = True

    m.create_trainer()

    assert captured_kwargs["devices"] == 2
    assert captured_kwargs["accelerator"] == "gpu"
    assert captured_kwargs["num_nodes"] == 3
    assert captured_kwargs["strategy"] == "ddp"
    assert captured_kwargs["precision"] == "16-mixed"
    assert captured_kwargs["sync_batchnorm"] is True
    assert captured_kwargs["use_distributed_sampler"] is True


def test_train_empty_train_csv(small_m, tmp_path):
    empty_csv = pd.DataFrame(
        {
            "image_path": ["OSBS_029.png", "OSBS_029.tif"],
            "xmin": [0, 10],
            "xmax": [0, 20],
            "ymin": [0, 20],
            "ymax": [0, 30],
            "label": ["Tree", "Tree"],
        }
    )
    empty_csv.to_csv(tmp_path / "empty.csv")
    small_m.config.train.csv_file = str(tmp_path / "empty.csv")
    small_m.config.batch_size = 2
    small_m.create_trainer(fast_dev_run=True)
    small_m.trainer.fit(small_m)


def test_train_with_empty_validation_csv(small_m, tmp_path):
    empty_csv = pd.DataFrame(
        {
            "image_path": ["OSBS_029.png", "OSBS_029.tif"],
            "xmin": [0, 10],
            "xmax": [0, 20],
            "ymin": [0, 20],
            "ymax": [0, 30],
            "label": ["Tree", "Tree"],
        }
    )
    empty_csv.to_csv(tmp_path / "empty.csv")
    small_m.config.train.csv_file = str(tmp_path / "empty.csv")
    small_m.config.validation.csv_file = str(tmp_path / "empty.csv")
    small_m.config.batch_size = 2
    small_m.create_trainer(fast_dev_run=True)
    small_m.trainer.fit(small_m)
    small_m.trainer.validate(small_m)


def test_validation_step(small_m):
    val_dataloader = small_m.val_dataloader()
    batch = next(iter(val_dataloader))
    small_m.predictions = []
    small_m.targets = {}
    with mock.patch.object(small_m, "log") as _:
        val_loss = small_m.validation_step(batch, 0)
    assert val_loss != 0


def test_validation_step_empty(m_without_release):
    """If the model returns an empty prediction, the metrics should not fail."""
    m = m_without_release
    m.config.validation["csv_file"] = get_data("example.csv")
    m.config.validation["root_dir"] = os.path.dirname(get_data("example.csv"))
    m.create_trainer()
    val_dataloader = m.val_dataloader()
    batch = next(iter(val_dataloader))
    m.predictions = []
    m.targets = {}
    with mock.patch.object(m, "log") as _:
        _ = m.validation_step(batch, 0)
    assert m.iou_metric.compute()["iou"] == 0


@pytest.mark.parametrize(
    "architecture, accelerator",
    [
        ("retinanet", "cpu"),
        ("retinanet", "auto"),
        ("automodel", "cpu"),
        ("automodel", "auto"),
    ],
)
def test_train_single(tmp_path, tiny_retinanet, tiny_detr, architecture, accelerator):
    csv_file = get_data("example.csv")
    root_dir = os.path.dirname(csv_file)
    model_name = tiny_detr if architecture == "automodel" else tiny_retinanet
    m = main.deepforest(
        config_args={
            "architecture": architecture,
            "accelerator": accelerator,
            "model": {"name": model_name},
            "num_classes": 1,
            "label_dict": {"Tree": 0},
            "batch_size": 2,
            "workers": 0,
            "log_root": str(tmp_path),
            "train": {
                "csv_file": csv_file,
                "root_dir": root_dir,
                "fast_dev_run": False,
                "epochs": 1,
            },
        }
    )
    m.create_trainer(
        limit_train_batches=1, limit_val_batches=0, num_sanity_val_steps=0
    )
    m.trainer.fit(m)


def test_train_preload_images(small_m):
    small_m.create_trainer(fast_dev_run=True)
    small_m.config.train.preload_images = True
    small_m.trainer.fit(small_m)


def test_train_geometry_column(small_m, tmp_path):
    """Test training with a shapefile that has a geometry column."""
    df = pd.read_csv(get_data("OSBS_029.csv"))
    df = gpd.GeoDataFrame(
        df,
        geometry=[
            shapely.geometry.box(xmin, ymin, xmax, ymax)
            for xmin, ymin, xmax, ymax in zip(df.xmin, df.ymin, df.xmax, df.ymax)
        ],
    )
    df.to_file(tmp_path / "OSBS_029.shp")

    small_m.config.train.csv_file = str(tmp_path / "OSBS_029.shp")
    small_m.config.train.root_dir = os.path.dirname(get_data("OSBS_029.tif"))
    small_m.create_trainer(fast_dev_run=True)
    small_m.trainer.fit(small_m)

    df = df.drop(columns=["xmin", "ymin", "xmax", "ymax"])
    df.to_csv(tmp_path / "OSBS_029.csv", index=False)

    small_m.config.train.csv_file = str(tmp_path / "OSBS_029.csv")
    small_m.config.train.root_dir = os.path.dirname(get_data("OSBS_029.tif"))
    small_m.create_trainer(fast_dev_run=True)
    small_m.trainer.fit(small_m)


def test_train_multi(two_class_m):
    two_class_m.create_trainer(fast_dev_run=True)
    two_class_m.trainer.fit(two_class_m)


def test_model_multi_from_single(tiny_retinanet, tmp_path):
    # Check we can go from a single-class model to multi
    labels = {"Alive": 0, "Dead": 1}
    m = main.deepforest(
        config_args={
            "architecture": "retinanet",
            "num_classes": 2,
            "model": {"name": tiny_retinanet},
            "label_dict": labels,
            "log_root": str(tmp_path),
        }
    )

    assert m.model.num_classes == 2
    assert m.label_dict == labels


def test_model_single_from_multi(tmp_path):
    # Check we can go from a multi-class model to a single-class.
    multi_dir = tmp_path / "multi-retinanet"
    RetinaNetHub(
        num_classes=2,
        label_dict={"Alive": 0, "Dead": 1},
        score_thresh=0.1,
        min_size=128,
        max_size=256,
    ).save_pretrained(multi_dir)

    labels = {"Test": 0}
    m = main.deepforest(
        config_args={
            "architecture": "retinanet",
            "num_classes": 1,
            "label_dict": labels,
            "model": {"name": str(multi_dir)},
            "log_root": str(tmp_path / "logs"),
        }
    )

    assert m.model.num_classes == 1
    assert m.label_dict == labels


def test_train_no_validation(small_m):
    small_m.config.train.fast_dev_run = False
    small_m.config.validation["csv_file"] = None
    small_m.config.validation["root_dir"] = None
    small_m.create_trainer(limit_train_batches=1)
    small_m.trainer.fit(small_m)


@pytest.mark.parametrize("batch_size", [1, 2])
def test_predict_dataloader(small_m, batch_size, path):
    small_m.config.batch_size = batch_size
    tile = np.array(Image.open(path))
    ds = prediction.SingleImage(
        image=tile, path=path, patch_overlap=0.1, patch_size=100
    )
    dl = small_m.predict_dataloader(ds)
    batch = next(iter(dl))
    assert len(batch) == batch_size


def test_predict_tile_empty(m_without_release, path):
    m = m_without_release
    predictions = m.predict_tile(path=path, patch_size=300, patch_overlap=0)
    assert predictions is None


def test_predict_tile_projected_requires_path(small_m):
    """project=True on an in-memory image array has no CRS to project into."""
    small_m.model.score_thresh = 0.0
    small_m.config.train.fast_dev_run = False
    small_m.create_trainer()

    image = np.array(Image.open(get_data("OSBS_029.png")))
    with pytest.raises(ValueError, match="project=True requires a file path"):
        small_m.predict_tile(image=image, patch_size=300, patch_overlap=0, project=True)


def test_predict_tile_projected_requires_georeferenced_raster(small_m):
    """project=True on a raster without a CRS should fail informatively."""
    small_m.model.score_thresh = 0.0
    small_m.config.train.fast_dev_run = False
    small_m.create_trainer()

    unprojected_path = get_data("OSBS_029.png")
    with pytest.raises(ValueError, match="no CRS"):
        small_m.predict_tile(
            path=unprojected_path, patch_size=300, patch_overlap=0, project=True
        )


@pytest.fixture()
def batch_with_empty_image():
    """A prediction batch with one real image and one empty (all-black) image."""
    return {
        "images": [torch.rand(3, 100, 100), torch.zeros(3, 100, 100)],
        "metadata": [
            {"image_path": "real.png", "window_bounds": (0, 0, 100, 100)},
            {"image_path": "empty.png", "window_bounds": (100, 0, 100, 100)},
        ],
    }


def test_predict_step_skips_empty_images(small_m, batch_with_empty_image):
    small_m.model.score_thresh = 0.0
    small_m.config.skip_empty = True
    results = small_m.predict_step(batch_with_empty_image, 0)

    # Expect one result dataframe for the real image.
    assert len(results) == 1


def test_predict_step_keeps_empty_images_when_disabled(small_m, batch_with_empty_image):
    small_m.model.score_thresh = 0.0
    small_m.config.skip_empty = False
    results = small_m.predict_step(batch_with_empty_image, 0)

    assert len(results) == len(batch_with_empty_image["images"])


def test_predict_step_all_empty_returns_empty(small_m):
    small_m.config.skip_empty = True
    batch = {
        "images": [torch.zeros(3, 100, 100), torch.ones(3, 100, 100)],
        "metadata": [
            {"image_path": "a.png", "window_bounds": (0, 0, 100, 100)},
            {"image_path": "b.png", "window_bounds": (0, 0, 100, 100)},
        ],
    }

    assert small_m.predict_step(batch, 0) == []


def test_predict_step_assigns_metadata_in_order(small_m, monkeypatch):
    """predict_step must zip each prediction to its own metadata so image_path
    and window offsets stay correctly associated across a multi-image batch."""
    metadata = [
        {"image_path": "a.png", "window_bounds": (0, 0, 100, 100)},
        {"image_path": "b.png", "window_bounds": (50, 0, 100, 100)},
        {"image_path": "b.png", "window_bounds": (0, 60, 100, 100)},
    ]
    batch = {
        "images": [torch.rand(3, 100, 100) for _ in metadata],
        "metadata": metadata,
    }

    def fake_forward(images):
        return [
            {
                "boxes": torch.tensor([[1.0, 2.0, 3.0, 4.0]]),
                "labels": torch.tensor([0]),
                "scores": torch.tensor([0.9]),
            }
            for _ in images
        ]

    monkeypatch.setattr(small_m.model, "forward", fake_forward)

    results = small_m.predict_step(batch, 0)
    assert len(results) == len(metadata)
    for frame, meta in zip(results, metadata):
        assert (frame["image_path"] == meta["image_path"]).all()
        assert (frame["window_xmin"] == meta["window_bounds"][0]).all()
        assert (frame["window_ymin"] == meta["window_bounds"][1]).all()


def test_train_callbacks(small_m):
    csv_file = get_data("example.csv")
    root_dir = os.path.dirname(csv_file)
    train_ds = small_m.load_dataset(csv_file, root_dir=root_dir)

    class MyPrintingCallback(Callback):
        def on_init_start(self, trainer):
            print("Starting to init trainer!")

        def on_init_end(self, trainer):
            print("trainer is init now")

        def on_train_end(self, trainer, pl_module):
            print("do something when training ends")

    trainer = Trainer(callbacks=[MyPrintingCallback()])
    trainer = Trainer(fast_dev_run=True)
    trainer.fit(small_m, train_ds)


def test_logged_metrics(small_m, tmp_path):
    """Test that all expected metrics are logged during training."""
    ground_df = pd.read_csv(get_data("example.csv"))
    empty_frame = ground_df.iloc[0:1].copy()
    empty_frame.loc[:, ["xmin", "ymin", "xmax", "ymax"]] = 0
    empty_frame.loc[:, "image_path"] = "OSBS_029.png"
    validation_df = pd.concat([empty_frame, ground_df])
    validation_df.to_csv(tmp_path / "validation.csv", index=False)

    small_m.config.validation.csv_file = tmp_path / "validation.csv"
    small_m.create_trainer()
    small_m.trainer.fit(small_m)

    logged = small_m.trainer.logged_metrics

    metrics = [
        "train_loss_step",
        "train_classification_step",
        "train_bbox_regression_step",
        "val_loss",
        "val_classification",
        "val_bbox_regression",
        "iou",
        "map",
        "map_50",
        "map_75",
        "box_precision",
        "box_recall",
        "empty_frame_accuracy",
    ]
    for metric in metrics:
        assert metric in logged, f"Expected metric '{metric}' not found in logged metrics."


def test_config_args(small_m, dummy_box_model, tmp_path):
    assert not small_m.config.num_classes == 2

    dummy_cls = type(dummy_box_model)
    m = main.deepforest(
        model=dummy_cls(num_classes=2, label_dict={"Alive": 0, "Dead": 1}),
        config_args={
            "num_classes": 2,
            "label_dict": {"Alive": 0, "Dead": 1},
            "log_root": str(tmp_path / "m"),
        },
    )
    assert m.config.num_classes == 2

    assert not m.config.train.epochs == 7

    m2 = main.deepforest(
        model=dummy_cls(),
        config_args={"train": {"epochs": 7}, "log_root": str(tmp_path / "m2")},
    )
    assert m2.config.train.epochs == 7


@pytest.fixture()
def existing_loader(small_m, tmp_path):
    train = pd.read_csv(small_m.config.train.csv_file)
    train2 = train.copy(deep=True)
    train3 = train.copy(deep=True)
    train2.image_path = train2.image_path + "2"
    train3.image_path = train3.image_path + "3"
    pd.concat([train, train2, train3]).to_csv(tmp_path / "train.csv")

    image_path = train.image_path.unique()[0]
    shutil.copyfile(
        f"{small_m.config.train.root_dir}/{image_path}",
        tmp_path / f"{image_path}",
    )
    shutil.copyfile(
        f"{small_m.config.train.root_dir}/{image_path}",
        tmp_path / f"{image_path}2",
    )
    shutil.copyfile(
        f"{small_m.config.train.root_dir}/{image_path}",
        tmp_path / f"{image_path}3",
    )
    return small_m.load_dataset(
        csv_file=str(tmp_path / "train.csv"),
        root_dir=str(tmp_path),
        batch_size=small_m.config.batch_size + 1,
    )


def test_load_existing_train_dataloader(small_m, tmp_path, existing_loader):
    small_m.existing_train_dataloader = existing_loader
    small_m.config.train.epochs = 1
    small_m.create_trainer()
    small_m.trainer.fit(small_m)
    batch = next(iter(small_m.train_dataloader()))
    assert len(batch[0]) == small_m.config.batch_size + 1


def test_existing_val_dataloader(small_m, tmp_path, existing_loader):
    small_m.existing_val_dataloader = existing_loader
    small_m.create_trainer()
    small_m.trainer.validate(small_m)
    batch = next(iter(small_m.val_dataloader()))
    assert len(batch[0]) == small_m.config.batch_size + 1


def test_existing_predict_dataloader(small_m):
    ds = prediction.TiledRaster(
        path=get_data("test_tiled.tif"), patch_overlap=0.1, patch_size=100
    )
    existing_loader = small_m.predict_dataloader(ds)
    batches = small_m.trainer.predict(small_m, existing_loader)
    assert len(batches) > 0


@pytest.mark.parametrize(
    "scheduler,expected",
    [
        ("cosine", "CosineAnnealingLR"),
        ("lambdaLR", "LambdaLR"),
        ("stepLR", "StepLR"),
        ("multistepLR", "MultiStepLR"),
        ("reduceLROnPlateau", "ReduceLROnPlateau"),
    ],
)
def test_configure_optimizers(scheduler, expected, dummy_box_model, tmp_path):
    scheduler_config = {
        "type": scheduler,
        "params": {
            "T_max": 10,
            "eta_min": 0.00001,
            "lr_lambda": "0.95**epoch",
            "step_size": 30,
            "gamma": 0.1,
            "milestones": [50, 100],
            "mode": "min",
            "factor": 0.1,
            "patience": 10,
            "threshold": 0.0001,
            "threshold_mode": "rel",
            "cooldown": 0,
            "min_lr": 0,
            "eps": 1e-08,
        },
    }

    annotations_file = get_data("testfile_deepforest.csv")
    root_dir = os.path.dirname(annotations_file)

    config_args = {
        "train": {
            "lr": 0.01,
            "scheduler": scheduler_config,
            "csv_file": annotations_file,
            "root_dir": root_dir,
            "fast_dev_run": False,
        },
        "validation": {"csv_file": annotations_file, "root_dir": root_dir},
        "log_root": str(tmp_path),
    }

    m = main.deepforest(model=dummy_box_model, config_args=config_args)

    opt_config = m.configure_optimizers()
    assert type(opt_config["lr_scheduler"]).__name__ == expected, (
        f"Scheduler type mismatch for {scheduler_config['type']}"
    )


def test_predict_tile_with_crop_model_empty(m_without_release):
    """If the model return is empty, the crop model should return an empty dataframe."""
    image_path = get_data("SOAP_061.png")
    m = m_without_release

    crop_model = model.CropModel(
        config_args={"architecture": "resnet18", "resize": [32, 32]}
    )
    crop_model.create_model(num_classes=2, pretrained=False)
    crop_model.label_dict = {"Dead": 0, "Alive": 1}
    crop_model.numeric_to_label_dict = {0: "Dead", 1: "Alive"}

    m.config.train.fast_dev_run = False
    m.create_trainer()
    result = m.predict_tile(
        path=image_path,
        patch_size=400,
        patch_overlap=0.05,
        iou_threshold=0.15,
        crop_model=crop_model,
    )

    assert result is None or result.empty


def test_predict_tile_with_multiple_crop_models_empty(m_without_release):
    """If no predictions are made, result should be empty."""
    image_path = get_data("SOAP_061.png")
    m = m_without_release

    crop_model_1 = model.CropModel(
        config_args={"architecture": "resnet18", "resize": [32, 32]}
    )
    crop_model_1.create_model(num_classes=2, pretrained=False)
    crop_model_1.label_dict = {"Dead": 0, "Alive": 1}
    crop_model_1.numeric_to_label_dict = {0: "Dead", 1: "Alive"}
    crop_model_2 = model.CropModel(
        config_args={"architecture": "resnet18", "resize": [32, 32]}
    )
    crop_model_2.create_model(num_classes=3, pretrained=False)
    crop_model_2.label_dict = {"Dead": 0, "Alive": 1, "Sapling": 2}
    crop_model_2.numeric_to_label_dict = {0: "Dead", 1: "Alive", 2: "Sapling"}

    m.config.train.fast_dev_run = False
    m.create_trainer()
    result = m.predict_tile(
        path=image_path,
        patch_size=400,
        patch_overlap=0.05,
        iou_threshold=0.15,
        crop_model=[crop_model_1, crop_model_2],
    )

    assert result is None or result.empty


def test_epoch_evaluation_end(small_m, tmp_path):
    """Test the epoch evaluation end method."""
    preds = [
        {
            "boxes": torch.tensor(
                [
                    [690.3572, 902.9113, 781.1031, 996.5151],
                    [998.1990, 655.7919, 172.4619, 321.8518],
                ]
            ),
            "scores": torch.tensor([1.0, 1.0]),
            "labels": torch.tensor([0, 0]),
        }
    ]
    targets = preds

    small_m.iou_metric.update(preds, targets)
    small_m.mAP_metric.update(preds, targets)

    boxes = format_geometry(preds[0])
    boxes["image_path"] = "test"

    predictions = boxes.copy()
    assert small_m.iou_metric.compute()["iou"] == 1.0

    boxes["label"] = "Tree"
    small_m.predictions = [predictions]
    boxes.to_csv(tmp_path / "predictions.csv", index=False)

    small_m.config.validation.csv_file = tmp_path / "predictions.csv"
    small_m.config.validation.root_dir = str(tmp_path)
    small_m.setup_metrics()
    small_m.precision_recall_metric.update(preds, targets)

    with mock.patch.object(small_m, "log_dict") as mock_log:
        small_m.on_validation_epoch_end()
        logged_metrics = mock_log.call_args[0][0]

    assert logged_metrics["box_precision"] == 1.0
    assert logged_metrics["box_recall"] == 1.0


def test_epoch_evaluation_end_empty(small_m):
    """If the model returns an empty prediction, the metrics should not fail."""
    preds = [
        {
            "boxes": torch.zeros((1, 4)),
            "scores": torch.zeros(1),
            "labels": torch.zeros(1, dtype=torch.int64),
        }
    ]
    targets = preds

    small_m.iou_metric.update(preds, targets)
    small_m.mAP_metric.update(preds, targets)

    boxes = format_geometry(preds[0])
    boxes["image_path"] = "test"
    small_m.predictions = [boxes]

    with mock.patch.object(small_m, "log_dict") as _:
        small_m.on_validation_epoch_end()


def test_empty_frame_accuracy_all_empty_with_predictions(small_m, tmp_path):
    """When all frames are empty but the model predicts objects, accuracy should be 0."""
    small_m.model.score_thresh = 0.0
    ground_df = pd.read_csv(get_data("testfile_deepforest.csv"))
    ground_df.loc[:, ["xmin", "ymin", "xmax", "ymax"]] = 0
    ground_df.drop_duplicates(subset=["image_path"], keep="first", inplace=True)

    ground_df.to_csv(tmp_path / "ground_truth.csv", index=False)
    small_m.config.validation["csv_file"] = str(tmp_path / "ground_truth.csv")
    small_m.config.validation["root_dir"] = os.path.dirname(
        get_data("testfile_deepforest.csv")
    )

    small_m.create_trainer()
    results = small_m.trainer.validate(small_m)

    assert results[0]["empty_frame_accuracy"] == 0.0
    assert results[0]["box_precision"] == 0.0


def test_empty_frame_accuracy_mixed_frames_with_predictions(small_m, tmp_path):
    """With mixed empty/non-empty frames and predictions on all frames, empty accuracy is 0."""
    small_m.model.score_thresh = 0.0
    tree_ground_df = pd.read_csv(get_data("testfile_deepforest.csv"))
    empty_ground_df = pd.DataFrame(
        {
            "image_path": ["AWPE Pigeon Lake 2020 DJI_0005.JPG"],
            "xmin": [0],
            "ymin": [0],
            "xmax": [0],
            "ymax": [0],
            "label": ["Tree"],
        }
    )

    ground_df = pd.concat([tree_ground_df, empty_ground_df])

    ground_df.to_csv(tmp_path / "ground_truth.csv", index=False)
    small_m.config.validation.csv_file = str(tmp_path / "ground_truth.csv")
    small_m.config.validation.root_dir = os.path.dirname(
        get_data("testfile_deepforest.csv")
    )
    small_m.config.validation.size = 400

    small_m.create_trainer()
    results = small_m.trainer.validate(small_m)
    assert results[0]["empty_frame_accuracy"] == 0


def test_empty_frame_accuracy_without_predictions(m_without_release, tmp_path):
    """With empty frames and no predictions, empty_frame_accuracy should be 1."""
    m = m_without_release
    ground_df = pd.read_csv(get_data("testfile_deepforest.csv"))
    ground_df.loc[:, ["xmin", "ymin", "xmax", "ymax"]] = 0
    ground_df.drop_duplicates(subset=["image_path"], keep="first", inplace=True)

    ground_df.to_csv(tmp_path / "ground_truth.csv", index=False)
    m.config.validation["csv_file"] = str(tmp_path / "ground_truth.csv")
    m.config.validation["root_dir"] = os.path.dirname(
        get_data("testfile_deepforest.csv")
    )

    m.create_trainer()
    results = m.trainer.validate(m)
    assert results[0]["empty_frame_accuracy"] == 1


def test_multi_class_with_empty_frame_accuracy_without_predictions(
    two_class_m, tmp_path
):
    """With multi-class empty frames and no predictions, empty_frame_accuracy should be 1."""
    ground_df = pd.read_csv(get_data("testfile_deepforest.csv"))
    ground_df.loc[:, ["xmin", "ymin", "xmax", "ymax"]] = 0
    ground_df.drop_duplicates(subset=["image_path"], keep="first", inplace=True)
    ground_df.loc[:, "label"] = "Alive"

    multi_class_df = pd.read_csv(get_data("testfile_multi.csv"))
    ground_df = pd.concat([ground_df, multi_class_df])

    ground_df.to_csv(tmp_path / "ground_truth.csv", index=False)
    two_class_m.config.validation["csv_file"] = str(tmp_path / "ground_truth.csv")
    two_class_m.config.validation["root_dir"] = os.path.dirname(
        get_data("testfile_deepforest.csv")
    )

    two_class_m.create_trainer()
    results = two_class_m.trainer.validate(two_class_m)
    assert results[0]["empty_frame_accuracy"] == 1


def test_set_labels_updates_mapping(small_m):
    new_mapping = {"Object": 0}
    small_m.set_labels(new_mapping)

    assert small_m.label_dict == new_mapping
    assert small_m.numeric_to_label_dict == {0: "Object"}


def test_set_labels_invalid_length(small_m):
    invalid_mapping = {"Object": 0, "Extra": 1}
    with pytest.raises(ValueError):
        small_m.set_labels(invalid_mapping)


def test_recall_not_lowered_by_unprocessed_images():
    """Recall is computed only for images passed to the metric."""
    label_dict = {"Tree": 0}
    metric = RecallPrecision(label_dict=label_dict)

    preds = [
        {
            "boxes": torch.tensor([[10, 10, 50, 50]], dtype=torch.float32),
            "labels": torch.tensor([0]),
            "scores": torch.tensor([0.9]),
        },
        {
            "boxes": torch.tensor([[60, 60, 100, 100]], dtype=torch.float32),
            "labels": torch.tensor([0]),
            "scores": torch.tensor([0.85]),
        },
    ]

    targets = [
        {
            "boxes": torch.tensor([[10, 10, 50, 50]], dtype=torch.float32),
            "labels": torch.tensor([0]),
        },
        {
            "boxes": torch.tensor([[60, 60, 100, 100]], dtype=torch.float32),
            "labels": torch.tensor([0]),
        },
    ]

    metric.update(preds, targets, ["img1.jpg", "img2.jpg"])
    results = metric.compute()

    assert metric.num_images == 2
    assert math.isclose(results["box_recall"], 1.0, rel_tol=1e-5), (
        f"box_recall={results['box_recall']:.2f}, expected 1.0"
    )


def test_predict_dataloader_small_dataset_rank_zero(monkeypatch, small_m):
    ds = prediction.FromCSVFile(
        csv_file=get_data("OSBS_029.csv"),
        root_dir=os.path.dirname(get_data("OSBS_029.csv")),
        return_metadata=True,
    )

    monkeypatch.setattr(main.distributed, "is_distributed", lambda: True)
    monkeypatch.setattr(main.distributed, "get_world_size", lambda: 2)
    monkeypatch.setattr(main.distributed, "get_rank", lambda: 0)

    loader = small_m.predict_dataloader(ds, batch_size=1)

    assert len(loader.sampler) == 1
    assert list(iter(loader.sampler)) == [0]


def test_predict_dataloader_small_dataset_extra_rank(monkeypatch, small_m):
    ds = prediction.FromCSVFile(
        csv_file=get_data("OSBS_029.csv"),
        root_dir=os.path.dirname(get_data("OSBS_029.csv")),
        return_metadata=True,
    )

    monkeypatch.setattr(main.distributed, "is_distributed", lambda: True)
    monkeypatch.setattr(main.distributed, "get_world_size", lambda: 2)
    monkeypatch.setattr(main.distributed, "get_rank", lambda: 1)

    loader = small_m.predict_dataloader(ds, batch_size=1)

    assert len(loader.sampler) == 0
    assert list(iter(loader.sampler)) == []


def test_custom_log_root(small_m, tmpdir):
    """Test that setting a custom log_root creates logs in the expected location."""
    custom_log_dir = tmpdir.join("custom_logs")
    small_m.config.log_root = str(custom_log_dir)

    small_m.config.train.fast_dev_run = False
    small_m.create_trainer(max_epochs=1, limit_train_batches=1, limit_val_batches=1)
    small_m.trainer.fit(small_m)

    assert os.path.exists(custom_log_dir), "Custom log_root directory was not created"

    version_dir = custom_log_dir.join("version_0")
    assert version_dir.exists(), "version_0 directory was not created in custom log_root"
    assert version_dir.join("metrics.csv").exists(), "metrics.csv not found"
    assert version_dir.join("hparams.yaml").exists(), "hparams.yaml not found"


def test_existing_dataloader_end_to_end(dummy_box_model, tmp_path):
    """Regression test for #1369 — verify training and validation
    complete one full pass when existing_train_dataloader and
    existing_val_dataloader are provided instead of csv_file."""
    m = main.deepforest(
        model=dummy_box_model,
        config_args={
            "batch_size": 2,
            "workers": 0,
            "log_root": str(tmp_path),
        },
    )

    assert m.config.train.csv_file is None
    assert m.config.validation.csv_file is None
    assert m.label_dict["Tree"] == 0

    train_loader = m.load_dataset(
        csv_file=get_data("example.csv"),
        root_dir=os.path.dirname(get_data("example.csv")),
        batch_size=2,
        shuffle=False,
    )
    val_loader = m.load_dataset(
        csv_file=get_data("example.csv"),
        root_dir=os.path.dirname(get_data("example.csv")),
        batch_size=2,
        shuffle=False,
    )

    m.existing_train_dataloader = train_loader
    m.existing_val_dataloader = val_loader

    m.create_trainer(
        limit_train_batches=1,
        limit_val_batches=1,
        max_epochs=1,
    )
    assert m.trainer.limit_val_batches == 1.0

    m.trainer.fit(m)
    m.trainer.validate(m)


def test_detections_per_img_and_topk_candidates_config(tiny_retinanet, tmp_path):
    """Test that detections_per_img and topk_candidates can be configured
    and are passed through to the underlying model."""
    m = main.deepforest(
        config_args={
            "model": {"name": tiny_retinanet},
            "log_root": str(tmp_path),
        }
    )

    assert m.config.detections_per_img == 300
    assert m.config.topk_candidates == 1000

    m.config.detections_per_img = 500
    m.config.topk_candidates = 2000

    assert m.config.detections_per_img == 500
    assert m.config.topk_candidates == 2000

    m.create_model()
    assert m.model.detections_per_img == 500
    assert m.model.topk_candidates == 2000


def test_validation_interval_greater_than_epochs(small_m):
    small_m.config["validation"]["val_accuracy_interval"] = 3
    small_m.config["train"]["epochs"] = 2
    small_m.create_trainer()
    small_m.trainer.fit(small_m)

    assert "box_precision" not in small_m.trainer.logged_metrics
    assert "box_recall" not in small_m.trainer.logged_metrics
    assert "empty_frame_accuracy" not in small_m.trainer.logged_metrics


@pytest.fixture()
def big_file(tmp_path):
    csv_file = get_data("OSBS_029.csv")
    df = pd.read_csv(csv_file)

    big_frame = []
    for x in range(3):
        img = Image.open(
            "{}/{}".format(os.path.dirname(csv_file), df.image_path.unique()[0])
        )
        cv2.imwrite(str(tmp_path.joinpath(f"{x}.png")), np.array(img))
        new_df = df.copy()
        new_df.image_path = f"{x}.png"
        big_frame.append(new_df)

    big_frame = pd.concat(big_frame)
    big_frame.to_csv(tmp_path / "annotations.csv")

    return str(tmp_path / "annotations.csv")


def test_tensorboard_logger(small_m, tmp_path):
    if importlib.util.find_spec("tensorboard"):
        annotations_file = get_data("testfile_deepforest.csv")
        logger = TensorBoardLogger(save_dir=tmp_path)
        small_m.config.train.csv_file = annotations_file
        small_m.config.train.root_dir = os.path.dirname(annotations_file)
        small_m.config.train.fast_dev_run = False
        small_m.config.validation.csv_file = annotations_file
        small_m.config.validation.root_dir = os.path.dirname(annotations_file)
        small_m.config.validation.val_accuracy_interval = 1
        small_m.config.train.epochs = 1
        small_m.config.log_root = str(tmp_path)

        small_m.create_trainer(
            logger=logger, limit_train_batches=1, limit_val_batches=1
        )
        small_m.trainer.fit(small_m)

        assert "box_precision" in small_m.trainer.logged_metrics
        assert "box_recall" in small_m.trainer.logged_metrics
        assert any(tmp_path.rglob("events.out.tfevents.*"))
    else:
        print("TensorBoard is not installed. Skipping test_tensorboard_logger.")


def test_evaluate_on_epoch_interval(small_m):
    small_m.config.validation.val_accuracy_interval = 1
    small_m.config.train.epochs = 1
    small_m.create_trainer()
    small_m.trainer.fit(small_m)
    assert "box_precision" in small_m.trainer.logged_metrics
    assert "box_recall" in small_m.trainer.logged_metrics


def test_validate(small_m):
    small_m.trainer = None
    before = copy.deepcopy(small_m)
    small_m.create_trainer()
    small_m.trainer.validate(small_m)
    for p1, p2 in zip(before.named_parameters(), small_m.named_parameters()):
        assert p1[1].ne(p2[1]).sum() == 0


def test_predict_image_fromarray(small_m):
    small_m.model.score_thresh = 0.0
    image_path = get_data(path="2019_YELL_2_528000_4978000_image_crop2.png")

    with pytest.raises(TypeError):
        image = Image.open(image_path)
        small_m.predict_image(image=image)

    image = np.array(Image.open(image_path).convert("RGB"))
    with pytest.warns(
        UserWarning, match="Image type is uint8, transforming to float32"
    ):
        prediction_df = small_m.predict_image(image=image)

    assert isinstance(prediction_df, pd.DataFrame)
    assert set(prediction_df.columns) == {
        "xmin",
        "ymin",
        "xmax",
        "ymax",
        "label",
        "score",
        "geometry",
    }
    assert not hasattr(prediction_df, "root_dir")


def test_predict_big_file(small_m, big_file):
    small_m.model.score_thresh = 0.0
    small_m.config.train.fast_dev_run = False
    small_m.create_trainer()
    df = small_m.predict_file(csv_file=big_file, root_dir=os.path.dirname(big_file))
    assert set(df.columns) == {
        "label",
        "score",
        "image_path",
        "geometry",
        "xmin",
        "ymin",
        "xmax",
        "ymax",
    }


def test_predict_small_file(small_m):
    small_m.model.score_thresh = 0.0
    csv_file = get_data("OSBS_029.csv")
    df = small_m.predict_file(csv_file, root_dir=os.path.dirname(csv_file))
    assert set(df.columns) == {
        "label",
        "score",
        "image_path",
        "geometry",
        "xmin",
        "ymin",
        "xmax",
        "ymax",
    }


def test_batch_prediction(small_m, path):
    small_m.model.score_thresh = 0.0
    ds = prediction.SingleImage(path=path, patch_overlap=0.1, patch_size=300)
    dl = DataLoader(ds, batch_size=3)

    predictions = []
    for batch in dl:
        batch_predictions = small_m.predict_batch(batch)
        predictions.extend(batch_predictions)

    assert len(predictions) == len(ds)
    for image_pred in predictions:
        assert isinstance(image_pred, pd.DataFrame)
        assert "label" in image_pred.columns
        assert "score" in image_pred.columns
        assert "geometry" in image_pred.columns


def test_predict_tile_projected(small_m, path):
    """project=True should return predictions projected into the raster's CRS."""
    small_m.model.score_thresh = 0.0
    small_m.config.train.fast_dev_run = False
    small_m.create_trainer()

    prediction_df = small_m.predict_tile(
        path=path, patch_size=300, patch_overlap=0, project=True
    )

    assert isinstance(prediction_df, gpd.GeoDataFrame)
    assert prediction_df.crs is not None

    with rio.open(path) as src:
        assert prediction_df.crs == src.crs
        raster_bounds = shapely.geometry.box(*src.bounds)

    assert prediction_df.geometry.intersects(raster_bounds).all()


def test_predict_tile_serial_single(small_m):
    small_m.model.score_thresh = 0.0
    path1 = get_data("OSBS_029.png")
    path2 = get_data("SOAP_031.png")
    small_m.config.train.fast_dev_run = False
    small_m.create_trainer()
    prediction_df = small_m.predict_tile(
        path=[path1, path2],
        patch_size=300,
        patch_overlap=0,
        dataloader_strategy="batch",
    )
    assert prediction_df.image_path.unique().tolist() == [
        os.path.basename(path1),
        os.path.basename(path2),
    ]

    prediction_1 = prediction_df[prediction_df.image_path == os.path.basename(path1)]
    prediction_1.root_dir = os.path.dirname(path1)
    prediction_2 = prediction_df[prediction_df.image_path == os.path.basename(path2)]
    prediction_2.root_dir = os.path.dirname(path2)

    plot_results(prediction_1, show=False)
    plot_results(prediction_2, show=False)


def test_predict_tile_batch_uses_global_image_indices(small_m, tmp_path):
    """Batch strategy must assign image_path using global dataset indices, not batch position."""
    small_m.model.score_thresh = 0.0
    source = get_data("OSBS_029.png")
    num_images = 3
    paths = []
    for i in range(num_images):
        dest = tmp_path / f"image_{i}.png"
        shutil.copy(source, dest)
        paths.append(str(dest))
    small_m.config.train.fast_dev_run = False
    small_m.create_trainer()
    prediction_df = small_m.predict_tile(
        path=paths,
        patch_size=400,
        patch_overlap=0,
        dataloader_strategy="batch",
    )
    unique_paths = prediction_df.image_path.unique().tolist()
    assert len(unique_paths) == num_images
    expected_basenames = sorted(os.path.basename(p) for p in paths)
    assert sorted(unique_paths) == expected_basenames


def test_predict_tile_equivalence(small_m):
    small_m.model.score_thresh = 0.0
    tile_path = get_data("test_tiled.tif")
    in_memory_prediction = small_m.predict_tile(
        path=tile_path, patch_size=300, patch_overlap=0, dataloader_strategy="single"
    )
    not_in_memory_prediction = small_m.predict_tile(
        path=tile_path, patch_size=300, patch_overlap=0, dataloader_strategy="window"
    )

    assert len(in_memory_prediction) == len(not_in_memory_prediction)


def test_predict_tile_from_array(small_m, path):
    small_m.model.score_thresh = 0.0
    image = np.array(Image.open(path))
    small_m.config.train.fast_dev_run = False
    small_m.create_trainer()
    prediction_df = small_m.predict_tile(image=image, patch_size=300)

    assert not prediction_df.empty


def test_predict_tile_with_crop_model(small_m):
    small_m.model.score_thresh = 0.0
    image_path = get_data("SOAP_061.png")
    crop_model = model.CropModel(
        config_args={"architecture": "resnet18", "resize": [32, 32]}
    )
    crop_model.create_model(num_classes=2, pretrained=False)
    crop_model.label_dict = {"Dead": 0, "Alive": 1}
    crop_model.numeric_to_label_dict = {0: "Dead", 1: "Alive"}

    small_m.config.train.fast_dev_run = False
    small_m.create_trainer()
    result = small_m.predict_tile(
        path=image_path,
        patch_size=400,
        patch_overlap=0.05,
        iou_threshold=0.15,
        crop_model=crop_model,
    )

    assert isinstance(result, pd.DataFrame)
    assert set(result.columns) == {
        "xmin",
        "ymin",
        "xmax",
        "ymax",
        "label",
        "score",
        "cropmodel_label",
        "geometry",
        "cropmodel_score",
        "image_path",
    }

    labels = list(crop_model.label_dict)
    assert result.cropmodel_label.isin(labels).all()


def test_predict_tile_with_multiple_crop_models(small_m):
    small_m.model.score_thresh = 0.0
    image_path = get_data("SOAP_061.png")
    cm1 = model.CropModel(config_args={"architecture": "resnet18", "resize": [32, 32]})
    cm1.create_model(num_classes=2, pretrained=False)
    cm1.label_dict = {"Dead": 0, "Alive": 1}
    cm1.numeric_to_label_dict = {0: "Dead", 1: "Alive"}
    cm2 = model.CropModel(config_args={"architecture": "resnet18", "resize": [32, 32]})
    cm2.create_model(num_classes=3, pretrained=False)
    cm2.label_dict = {"Dead": 0, "Alive": 1, "Sapling": 2}
    cm2.numeric_to_label_dict = {0: "Dead", 1: "Alive", 2: "Sapling"}
    crop_models = [cm1, cm2]

    small_m.config.train.fast_dev_run = False
    small_m.create_trainer()
    result = small_m.predict_tile(
        path=image_path,
        patch_size=400,
        patch_overlap=0.05,
        iou_threshold=0.15,
        crop_model=crop_models,
    )

    assert isinstance(result, pd.DataFrame)

    expected_cols = {
        "xmin",
        "ymin",
        "xmax",
        "ymax",
        "label",
        "score",
        "geometry",
        "image_path",
    }
    for i in range(len(crop_models)):
        expected_cols.add(f"cropmodel_label_{i}")
        expected_cols.add(f"cropmodel_score_{i}")

    assert set(result.columns) == expected_cols
    assert not result.empty
