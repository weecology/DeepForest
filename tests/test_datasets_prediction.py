# test dataset model
import os

import numpy as np
from PIL import Image
import pytest

from deepforest import get_data
from deepforest import predict
from shapely import geometry
import pandas as pd
from deepforest.datasets.prediction import TiledRaster, SingleImage, MultiImage, FromCSVFile, PredictionDataset, _is_tiled


def test_TiledRaster():
    tile_path = get_data("test_tiled.tif")
    ds = TiledRaster(path=tile_path,
                             patch_size=300,
                             patch_overlap=0)
    assert len(ds) == 16

    # assert crop shape
    assert ds[1].shape == (3, 300, 300)

def _write_geotiff(path, tiled, width=512, height=512, count=3):
    import rasterio as rio
    from rasterio.transform import from_origin

    profile = dict(driver="GTiff", dtype="uint8", count=count, width=width,
                   height=height, crs="EPSG:32617",
                   transform=from_origin(0, height, 1, 1), tiled=tiled)
    if tiled:
        profile.update(blockxsize=256, blockysize=256)
    with rio.open(path, "w", **profile) as dst:
        dst.write(np.zeros((count, height, width), dtype="uint8"))


# The 100 px case is a tiled raster smaller than one 256 px tile
@pytest.mark.parametrize("tiled, size", [(True, 512), (False, 512), (True, 100)])
def test_is_tiled(tmp_path, tiled, size):
    import warnings
    import rasterio as rio

    path = tmp_path / "raster.tif"
    _write_geotiff(path, tiled=tiled, width=size, height=size)
    with rio.open(path) as src, warnings.catch_warnings():
        # The helper must not use rasterio's deprecated is_tiled
        warnings.simplefilter("error", PendingDeprecationWarning)
        warnings.simplefilter("error", DeprecationWarning)
        assert _is_tiled(src) is tiled


def test_TiledRaster_not_tiled(tmp_path):
    path = tmp_path / "striped.tif"
    _write_geotiff(path, tiled=False)
    with pytest.raises(ValueError, match="not tiled"):
        TiledRaster(path=str(path), patch_size=300, patch_overlap=0)


def test_SingleImage_path():
    ds = SingleImage(
        path=get_data("OSBS_029.png"),
        patch_size=300,
        patch_overlap=0)

    assert len(ds) == 4
    assert ds[0].shape == (3, 300, 300)

    for i in range(len(ds)):
        assert ds.get_crop(i).shape == (3, 300, 300)

def test_invalid_image_shape():
    # Not 3 channels
    test_data = (np.random.rand(300, 300, 4) * 255).astype(np.uint8)
    with pytest.raises(ValueError):
        SingleImage(image=Image.fromarray(test_data))

def test_valid_image():
    # 8-bit, HWC
    test_data = np.random.randint(0, 256, (300,300,3)).astype(np.uint8)
    SingleImage(image=Image.fromarray(test_data))

def test_valid_array():
    # 8-bit, HWC
    test_data = np.random.randint(0, 256, (300,300,3)).astype(np.uint8)
    SingleImage(image=test_data)

def test_MultiImage():
    ds = MultiImage(paths=[get_data("OSBS_029.png"), get_data("OSBS_029.png")],
                    patch_size=300,
                    patch_overlap=0)
    # 2 windows each image 2 * 2 = 4
    assert len(ds) == 2
    assert ds[0][0].shape == (3, 300, 300)

def test_FromCSVFile():
    ds = FromCSVFile(csv_file=get_data("example.csv"),
                     root_dir=os.path.dirname(get_data("example.csv")))
    assert len(ds) == 1


def test_FromCSVFile_keeps_subdirectories(tmp_path):
    """image_path keeps the subdirectory from the csv, so two images with the
    same file name in different folders stay distinct (#1530)."""
    image_paths = ["site1/plot.png", "site2/plot.png"]
    for image_path in image_paths:
        (tmp_path / image_path).parent.mkdir()
        Image.open(get_data("OSBS_029.png")).save(tmp_path / image_path)
    csv_file = tmp_path / "images.csv"
    pd.DataFrame({"image_path": image_paths, "xmin": 0, "ymin": 0, "xmax": 10,
                  "ymax": 10, "label": "Tree"}).to_csv(csv_file, index=False)

    ds = FromCSVFile(csv_file=str(csv_file), root_dir=str(tmp_path))

    assert [ds.get_metadata(i)["image_path"] for i in range(len(ds))] == image_paths


def test_translate_predictions_boxes():
    predictions = pd.DataFrame(
        {
            "xmin": [1, 5],
            "ymin": [2, 6],
            "xmax": [3, 9],
            "ymax": [4, 10],
            "label": [0, 1],
            "score": [0.9, 0.8],
            "window_xmin": [10, 100],
            "window_ymin": [20, 200],
            "geometry": [
                geometry.box(1, 2, 3, 4),
                geometry.box(5, 6, 9, 10),
            ],
        }
    )

    translated = predict.translate_predictions(predictions)

    assert "window_xmin" not in translated.columns
    assert "window_ymin" not in translated.columns
    assert translated[["xmin", "ymin", "xmax", "ymax"]].values.tolist() == [
        [11, 22, 13, 24],
        [105, 206, 109, 210],
    ]
    assert translated.geometry.iloc[0].bounds == (11.0, 22.0, 13.0, 24.0)
    assert translated.geometry.iloc[1].bounds == (105.0, 206.0, 109.0, 210.0)


def test_translate_predictions_points():
    predictions = pd.DataFrame(
        {
            "x": [5.0, 10.0],
            "y": [6.0, 12.0],
            "label": [0, 0],
            "score": [0.9, 0.8],
            "patch_id": ["a", "b"],
            "window_xmin": [100, 200],
            "window_ymin": [300, 400],
            "geometry": [geometry.Point(5.0, 6.0), geometry.Point(10.0, 12.0)],
        }
    )

    translated = predict.translate_predictions(predictions)

    assert translated[["x", "y"]].values.tolist() == [[105.0, 306.0], [210.0, 412.0]]
    assert translated["patch_id"].tolist() == ["a", "b"]
    assert translated.geometry.iloc[0].x == pytest.approx(105.0)
    assert translated.geometry.iloc[0].y == pytest.approx(306.0)
    assert translated.geometry.iloc[1].x == pytest.approx(210.0)
    assert translated.geometry.iloc[1].y == pytest.approx(412.0)


def test_SingleImage_metadata_batch():
    path = get_data("OSBS_029.png")
    ds = SingleImage(path=path, patch_size=300, patch_overlap=0, return_metadata=True)

    sample = ds[0]
    assert sample["image"].shape == (3, 300, 300)
    assert sample["metadata"]["image_path"] == os.path.basename(path)
    assert sample["metadata"]["window_bounds"] == ds.get_crop_bounds(0)

    batch = ds.collate_fn([ds[0], ds[1]])
    assert len(batch["images"]) == 2
    assert len(batch["metadata"]) == 2


def test_MultiImage_metadata_batch():
    path = get_data("OSBS_029.png")
    ds = MultiImage(
        paths=[path, path],
        patch_size=300,
        patch_overlap=0,
        return_metadata=True,
    )

    batch = ds.collate_fn([ds[0]])
    assert len(batch["images"]) == 4
    assert len(batch["metadata"]) == 4
    assert all(item["image_path"] == os.path.basename(path) for item in batch["metadata"])


def test_MultiImage_collate_preserves_window_indexing():
    """collate_fn must keep each crop tied to its source image and window when a
    batch spans multiple images (both images are 400x400 so MultiImage accepts
    them)."""
    path_a = get_data("OSBS_029.png")
    path_b = get_data("SOAP_031.png")
    ds = MultiImage(
        paths=[path_a, path_b],
        patch_size=300,
        patch_overlap=0,
        return_metadata=True,
    )

    batch = ds.collate_fn([ds[0], ds[1]])  # a batch spanning both images
    windows = ds.window_list()
    n = len(windows)

    assert len(batch["images"]) == len(batch["metadata"]) == 2 * n
    expected = [(os.path.basename(path_a), w) for w in windows] + [
        (os.path.basename(path_b), w) for w in windows
    ]
    actual = [(m["image_path"], m["window_bounds"]) for m in batch["metadata"]]
    assert actual == expected
