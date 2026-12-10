# Ensure that multiprocessing is behaving as expected.
import os

import pytest

from deepforest import get_data, main
from deepforest.datasets import prediction


@pytest.fixture()
def mp_model(dummy_box_model, tmp_path):
    dummy_box_model.score_thresh = 0.0
    return main.deepforest(
        model=dummy_box_model,
        config_args={"score_thresh": 0.0, "log_root": str(tmp_path / "logs")},
    )


@pytest.mark.parametrize("num_workers", [2])
def test_predict_tile_workers(mp_model, monkeypatch, num_workers):
    # Default workers is 0
    original_workers = mp_model.config.workers
    assert original_workers == 0

    monkeypatch.setattr(mp_model.config, "workers", num_workers)
    csv_file = get_data("OSBS_029.csv")
    ds = prediction.FromCSVFile(csv_file=csv_file, root_dir=os.path.dirname(csv_file))
    dataloader = mp_model.predict_dataloader(ds)
    assert dataloader.num_workers == num_workers


@pytest.mark.parametrize("num_workers", [2])
@pytest.mark.parametrize(
    "dataset_class",
    [
        prediction.FromCSVFile,
        prediction.SingleImage,
        prediction.MultiImage,
        prediction.TiledRaster,
    ],
)
def test_dataset_tile_workers_config(mp_model, monkeypatch, num_workers, dataset_class):
    monkeypatch.setattr(mp_model.config, "workers", num_workers)
    csv_file = get_data("OSBS_029.csv")
    root_dir = os.path.dirname(csv_file)

    if dataset_class == prediction.FromCSVFile:
        ds = dataset_class(csv_file=csv_file, root_dir=root_dir)
    elif dataset_class == prediction.SingleImage:
        image_path = os.path.join(root_dir, "OSBS_029.png")
        ds = dataset_class(path=image_path)
    elif dataset_class == prediction.MultiImage:
        image_path = os.path.join(root_dir, "OSBS_029.png")
        ds = dataset_class(paths=[image_path], patch_size=400, patch_overlap=0.1)
    else:  # TiledRaster
        image_path = os.path.join(root_dir, "test_tiled.tif")
        ds = dataset_class(path=image_path, patch_size=400, patch_overlap=0.1)

    dataloader = mp_model.predict_dataloader(ds)
    assert dataloader.num_workers == num_workers


@pytest.mark.integration
def test_multi_process_dataloader_strategy_single(mp_model, monkeypatch):
    monkeypatch.setattr(mp_model.config, "workers", 2)
    root_dir = os.path.dirname(get_data("OSBS_029.csv"))
    image_path = os.path.join(root_dir, "OSBS_029.png")

    results = mp_model.predict_tile(
        path=image_path,
        dataloader_strategy="single",
        patch_size=400,
        patch_overlap=0,
    )
    assert len(results) > 0


@pytest.mark.integration
def test_multi_process_dataloader_strategy_batch(mp_model, monkeypatch):
    monkeypatch.setattr(mp_model.config, "workers", 2)
    root_dir = os.path.dirname(get_data("OSBS_029.csv"))
    image_path = os.path.join(root_dir, "OSBS_029.png")

    results = mp_model.predict_tile(
        path=[image_path],
        dataloader_strategy="batch",
        patch_size=400,
        patch_overlap=0,
    )
    assert len(results) > 0


def test_multi_process_dataloader_strategy_window(mp_model, monkeypatch):
    monkeypatch.setattr(mp_model.config, "workers", 2)
    root_dir = os.path.dirname(get_data("OSBS_029.csv"))
    image_path = os.path.join(root_dir, "test_tiled.tif")

    with pytest.raises(ValueError):
        mp_model.predict_tile(
            path=image_path,
            dataloader_strategy="window",
            patch_size=400,
            patch_overlap=0,
        )
