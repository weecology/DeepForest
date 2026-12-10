"""Model acceptance tests using real pretrained HuggingFace Hub checkpoints."""

import copy
import importlib.util
import os
import shutil

import cv2
import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import rasterio as rio
import shapely
import torch
from PIL import Image
from pytorch_lightning.loggers import TensorBoardLogger
from shapely.geometry import Point
from torch.utils.data import DataLoader

from deepforest import IoU, evaluate, get_data, main, model, utilities, visualize
from deepforest.datasets import prediction
from deepforest.models import automodel
from deepforest.utilities import read_file
from deepforest.visualize import plot_results

pytestmark = pytest.mark.integration

ALL_ARCHITECTURES = ["retinanet", "automodel"]


@pytest.fixture()
def detr_config(tmp_path_factory):
    config = utilities.load_config()
    config.model.name = "joshvm/milliontrees-detr"
    config.architecture = "automodel"
    config.train.fast_dev_run = True
    config.batch_size = 1
    config.score_thresh = 0.5
    config.log_root = str(tmp_path_factory.mktemp("logs"))
    return config

@pytest.fixture()
def point_model(m_point, tmp_path):
    csv_file = get_data("2019_BLAN_3_751000_4330000_image_crop_keypoints.csv")
    root_dir = os.path.dirname(csv_file)
    m_point.config.train.csv_file = csv_file
    m_point.config.train.root_dir = root_dir
    m_point.config.train.fast_dev_run = False
    m_point.config.train.epochs = 1
    m_point.config.validation.csv_file = csv_file
    m_point.config.validation.root_dir = root_dir
    m_point.config.log_root = str(tmp_path)
    m_point.create_trainer()
    return m_point

@pytest.fixture(scope="class")
def sample_point_prediction(pretrained_point_model, tmp_path_factory):
    pretrained_point_model.eval()
    m = main.deepforest(
        model=pretrained_point_model,
        config="point",
        config_args={"log_root": str(tmp_path_factory.mktemp("logs"))},
    )
    path = get_data("2019_BLAN_3_751000_4330000_image_crop.jpg")
    return m.predict_image(path=path)

@pytest.fixture()
def trainable_m(pretrained_tree_model, tmp_path):
    """Fresh in-memory copy of the pretrained tree weights for tests that fit it."""
    csv_file = get_data("example.csv")
    root_dir = os.path.dirname(csv_file)
    return main.deepforest(
        model=copy.deepcopy(pretrained_tree_model),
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
def path():
    return get_data(path="OSBS_029.tif")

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


class TestAutoModelAcceptance:
    def test_automodel_check_model(self, detr_config):
        model = automodel.Model(detr_config)
        model.check_model()

    def test_automodel_boxes_in_output(self, detr_config):
        """Test that a reference input image yields predictions with boxes, scores, and labels."""
        detr_model = automodel.Model(detr_config).create_model(
            detr_config.model.name, revision=detr_config.model.revision
        )
        detr_model.eval()

        image_path = get_data("OSBS_029.png")

        result = detr_model(np.array(Image.open(image_path)))
        for r in result:
            assert "boxes" in r
            assert "scores" in r
            assert "labels" in r

        result = detr_model([np.array(Image.open(image_path))])
        for r in result:
            assert "boxes" in r
            assert "scores" in r
            assert "labels" in r


class TestPointAcceptance:
    def test_point_prediction(self, sample_point_prediction):
        prediction = sample_point_prediction

        assert isinstance(prediction, pd.DataFrame)
        assert not prediction.empty
        assert set(prediction.columns) == {
            "x",
            "y",
            "label",
            "score",
            "image_path",
            "geometry",
        }
        assert (prediction["score"] >= 0).all() and (prediction["score"] <= 1).all()
        assert (prediction["label"] == "Tree").all()

    def test_point_evaluation(self, sample_point_prediction):
        """Predict the sample image and check precision/recall against bundled ground truth."""
        prediction = sample_point_prediction
        assert prediction is not None, "Model returned no predictions for the sample image"

        ground_df = pd.read_csv(
            get_data("2019_BLAN_3_751000_4330000_image_crop_keypoints.csv")
        )

        results = evaluate.evaluate_geometry(
            predictions=prediction,
            ground_df=ground_df,
            geometry_type="point",
            distance_threshold=40,
        )

        assert results["point_recall"] >= 0.7, (
            f"point_recall {results['point_recall']:.2f} is below 0.7"
        )
        assert results["point_precision"] >= 0.5, (
            f"point_precision {results['point_precision']:.2f} is below 0.5"
        )

    def test_point_train_single(self, pretrained_point_model, tmp_path):
        csv_file = get_data("2019_BLAN_3_751000_4330000_image_crop_keypoints.csv")
        root_dir = os.path.dirname(csv_file)
        pm = main.deepforest(
            model=copy.deepcopy(pretrained_point_model),
            config="point",
            config_args={
                "train": {
                    "csv_file": csv_file,
                    "root_dir": root_dir,
                    "fast_dev_run": False,
                    "epochs": 1,
                },
                "validation": {
                    "csv_file": csv_file,
                    "root_dir": root_dir,
                },
                "log_root": str(tmp_path),
            },
        )
        pm.create_trainer(limit_train_batches=1)
        pm.trainer.fit(pm)

    def test_point_eval_single(self, point_model):
        point_model.config.validation.val_accuracy_interval = 1
        point_model.create_trainer(limit_train_batches=1)
        results = point_model.trainer.validate(point_model)

        assert len(results) == 1
        metrics = results[0]
        assert "val_mae" in metrics
        assert "point_precision" in metrics
        assert "point_recall" in metrics
        assert metrics["val_mae"] <= 5.0, (
            f"Expected val_mae to be <= 5.0, got {metrics['val_mae']:.2f}"
        )
        assert 0.3 <= metrics["point_precision"] <= 1.0, (
            f"Expected point_precision to be in [0.3, 1.0], got {metrics['point_precision']:.2f}"
        )
        assert 0.3 <= metrics["point_recall"] <= 1.0, (
            f"Expected point_recall to be in [0.3, 1.0], got {metrics['point_recall']:.2f}"
        )

    def test_predict_points_and_plot(self, m_point, tmp_path):
        sample_image_path = get_data("OSBS_029.png")
        results = m_point.predict_image(path=sample_image_path)
        visualize.plot_results(results, savedir=tmp_path)

        assert os.path.exists(os.path.join(tmp_path, "OSBS_029.png"))


class TestEvaluationAcceptance:
    def test_compute_IoU(self, m):
        csv_file = get_data("OSBS_029.csv")
        predictions = m.predict_file(csv_file=csv_file, root_dir=os.path.dirname(csv_file))
        ground_truth = pd.read_csv(csv_file)

        predictions["geometry"] = predictions.apply(
            lambda x: shapely.geometry.box(x.xmin, x.ymin, x.xmax, x.ymax), axis=1
        )
        predictions = gpd.GeoDataFrame(predictions, geometry="geometry")

        ground_truth["geometry"] = ground_truth.apply(
            lambda x: shapely.geometry.box(x.xmin, x.ymin, x.xmax, x.ymax), axis=1
        )
        ground_truth = gpd.GeoDataFrame(ground_truth, geometry="geometry")

        ground_truth.label = 0
        predictions.label = 0

        result = IoU.match_polygons(ground_truth, predictions)
        assert result.shape[0] == ground_truth.shape[0]
        assert sum(result.IoU) > 10

    def test_evaluate_image(self, m):
        csv_file = get_data("OSBS_029.csv")
        predictions = m.predict_file(csv_file=csv_file, root_dir=os.path.dirname(csv_file))
        ground_truth = read_file(csv_file)
        predictions.label = 0
        result = evaluate.__evaluate_wrapper__(
            predictions=predictions,
            ground_df=ground_truth,
            numeric_to_label_dict={0: "Tree"},
            iou_threshold=0.4,
            geometry_type="box",
        )

        assert result["results"].shape[0] == ground_truth.shape[0]
        assert sum(result["results"].IoU) > 10
        assert result["class_recall"] is not None
        assert result["class_recall"].shape[0] == 1
        assert result["class_recall"]["label"].iloc[0] == "Tree"
        assert result["class_recall"]["recall"].iloc[0] > 0.5
        assert result["class_recall"]["precision"].iloc[0] > 0.5

    def test_evaluate_boxes(self, m):
        csv_file = get_data("OSBS_029.csv")
        predictions = m.predict_file(csv_file=csv_file, root_dir=os.path.dirname(csv_file))
        predictions.label = "Tree"
        ground_truth = read_file(csv_file)
        predictions = predictions.loc[range(10)]
        results = evaluate.evaluate_geometry(
            predictions=predictions, ground_df=ground_truth
        )

        assert results["results"].shape[0] == ground_truth.shape[0]
        assert results["box_recall"] > 0.1
        assert results["class_recall"].shape == (1, 4)
        assert results["class_recall"].recall.values == 1
        assert results["class_recall"].precision.values == 1
        assert "score" in results["results"].columns
        assert results["results"].true_label.unique() == "Tree"

    @pytest.mark.parametrize(
        "geometry_type,ground_truth_file,thresholds",
        [
            (
                "point",
                "2019_BLAN_3_751000_4330000_image_crop_keypoints.csv",
                {"distance_threshold": 10.0, "min_recall": 0.9, "min_precision": 0.7},
            ),
            (
                "polygon",
                "2019_BLAN_3_751000_4330000_image_crop_polygon.csv",
                {"iou_threshold": 0.2, "min_recall": 0.9, "min_precision": 0.7},
            ),
            (
                "box",
                "2019_BLAN_3_751000_4330000_image_crop_bbox.csv",
                {"iou_threshold": 0.7, "min_recall": 0.9, "min_precision": 0.7},
            ),
        ],
    )
    def test_evaluate_boxes_as_geometry(self, m, geometry_type, ground_truth_file, thresholds):
        """Predict boxes then convert to different geometry types and evaluate."""
        image_path = get_data("2019_BLAN_3_751000_4330000_image_crop.jpg")
        predictions = m.predict_image(path=image_path)

        if geometry_type == "point":
            predictions["x"] = (predictions["xmin"] + predictions["xmax"]) / 2
            predictions["y"] = (predictions["ymin"] + predictions["ymax"]) / 2
            predictions = predictions[["image_path", "x", "y", "label", "score"]]
        elif geometry_type == "polygon":
            predictions["geometry"] = predictions.apply(
                lambda row: Point(
                    (row["xmin"] + row["xmax"]) / 2,
                    (row["ymin"] + row["ymax"]) / 2,
                ).buffer(
                    min(row["xmax"] - row["xmin"], row["ymax"] - row["ymin"]) / 2
                ),
                axis=1,
            )

        ground_df = read_file(get_data(ground_truth_file))

        results = evaluate.evaluate_geometry(
            predictions=predictions,
            ground_df=ground_df,
            geometry_type=geometry_type,
            iou_threshold=thresholds.get("iou_threshold", 0.4),
            distance_threshold=thresholds.get("distance_threshold", 10.0),
        )

        assert results[f"{geometry_type}_recall"] > thresholds["min_recall"]
        assert results[f"{geometry_type}_precision"] > thresholds["min_precision"]
        assert isinstance(results["results"], gpd.GeoDataFrame)
        assert "predicted_label" in results["results"].columns
        assert "true_label" in results["results"].columns
        assert results["class_recall"] is not None

    def test_validate_predictions_match_predict_file(self, m):
        """trainer.validate should populate predictions equivalent to main.predict_file."""
        csv_file = get_data("example.csv")
        root_dir = os.path.dirname(csv_file)

        m.create_trainer()
        m.trainer.validate(m)

        if len(m.predictions) > 0:
            val_preds = pd.concat(m.predictions, ignore_index=True)
        else:
            val_preds = pd.DataFrame(
                columns=["image_path", "xmin", "ymin", "xmax", "ymax", "label"]
            )

        infer_preds = m.predict_file(csv_file=csv_file, root_dir=root_dir)

        assert infer_preds.empty == val_preds.empty
        assert infer_preds.shape == val_preds.shape
        assert infer_preds.iloc[0].xmin == val_preds.iloc[0].xmin
        assert infer_preds.iloc[0].ymin == val_preds.iloc[0].ymin
        assert infer_preds.iloc[0].xmax == val_preds.iloc[0].xmax
        assert infer_preds.iloc[0].ymax == val_preds.iloc[0].ymax
        assert infer_preds.iloc[0].label == val_preds.iloc[0].label

    def test_validate_predictions_match_predict_file_mixed_sizes(self, m, tmp_path):
        """trainer.validate should match main.predict_file for mixed-size images."""
        src_path = get_data("OSBS_029.tif")
        img = Image.open(src_path).convert("RGB")

        w, h = img.size
        small = img.resize((max(64, w // 2), max(64, h // 2)))
        large = img.resize((min(w * 2, 2 * w), min(h * 2, 2 * h)))

        small_name = "mixed_small.png"
        large_name = "mixed_large.png"
        small.save(os.path.join(tmp_path, small_name))
        large.save(os.path.join(tmp_path, large_name))

        csv_path = os.path.join(tmp_path, "mixed_images.csv")
        df = pd.DataFrame(
            {
                "image_path": [small_name, large_name],
                "xmin": [0, 0],
                "ymin": [0, 0],
                "xmax": [0, 0],
                "ymax": [0, 0],
                "label": ["Tree", "Tree"],
            }
        )
        df.to_csv(csv_path, index=False)

        m.config.validation.csv_file = csv_path
        m.config.validation.root_dir = str(tmp_path)
        m.config.batch_size = 1

        m.create_trainer()
        m.trainer.validate(m)

        if len(m.predictions) > 0:
            val_preds = pd.concat(m.predictions, ignore_index=True)
        else:
            val_preds = pd.DataFrame(
                columns=["image_path", "xmin", "ymin", "xmax", "ymax", "label"]
            )

        infer_preds = m.predict_file(csv_file=csv_path, root_dir=str(tmp_path))

        assert infer_preds.empty == val_preds.empty
        assert infer_preds.shape == val_preds.shape

        val_preds_sorted = val_preds.sort_values(
            by=["image_path", "xmin", "ymin"]
        ).reset_index(drop=True)
        infer_preds_sorted = infer_preds.sort_values(
            by=["image_path", "xmin", "ymin"]
        ).reset_index(drop=True)

        if not val_preds_sorted.empty and not infer_preds_sorted.empty:
            assert infer_preds_sorted.iloc[0].xmin == val_preds_sorted.iloc[0].xmin
            assert infer_preds_sorted.iloc[0].ymin == val_preds_sorted.iloc[0].ymin
            assert infer_preds_sorted.iloc[0].xmax == val_preds_sorted.iloc[0].xmax
            assert infer_preds_sorted.iloc[0].ymax == val_preds_sorted.iloc[0].ymax
            assert infer_preds_sorted.iloc[0].label == val_preds_sorted.iloc[0].label

    def test_evaluate(self, m):
        csv_file = get_data("OSBS_029.csv")
        df = pd.read_csv(csv_file)
        results = m.evaluate(csv_file)

        assert np.round(results["box_precision"], 2) > 0.5
        assert np.round(results["box_recall"], 2) > 0.5

        assert len(results["results"].predicted_label.dropna().unique()) == 1
        assert results["results"].predicted_label.dropna().unique()[0] == "Tree"
        assert results["predictions"].shape[0] > 0
        assert results["predictions"].label.dropna().unique()[0] == "Tree"

        assert "image_path" in results["results"].columns
        assert results["results"]["image_path"].notna().all()
        expected_images = df["image_path"].unique()
        assert all(
            im in expected_images for im in results["results"]["image_path"].unique()
        )
        assert results["results"].shape[0] == df.shape[0]


class TestTreePredictAcceptance:
    def test_predict_boxes_and_plot(self, m, tmp_path):
        sample_image_path = get_data("OSBS_029.png")
        results = m.predict_image(path=sample_image_path)
        visualize.plot_results(results, savedir=tmp_path)

        assert os.path.exists(os.path.join(tmp_path, "OSBS_029.png"))

    def test_m_has_tree_model_loaded(self, m):
        boxes = m.predict_image(path=get_data("OSBS_029.tif"))
        assert not boxes.empty

    def test_predict_image_empty(self, m):
        image = np.random.random((400, 400, 3)).astype("float32")
        prediction_df = m.predict_image(image=image)

        assert prediction_df is None

    def test_predict_image_fromfile(self, m):
        image_path = get_data(path="2019_YELL_2_528000_4978000_image_crop2.png")
        prediction_df = m.predict_image(path=image_path)

        assert isinstance(prediction_df, pd.DataFrame)
        assert set(prediction_df.columns) == {
            "xmin",
            "ymin",
            "xmax",
            "ymax",
            "label",
            "score",
            "image_path",
            "geometry",
        }
        assert not prediction_df.empty

    def test_predict_image_fromarray(self, m):
        image_path = get_data(path="2019_YELL_2_528000_4978000_image_crop2.png")

        with pytest.raises(TypeError):
            image = Image.open(image_path)
            m.predict_image(image=image)

        image = np.array(Image.open(image_path).convert("RGB"))
        with pytest.warns(
            UserWarning, match="Image type is uint8, transforming to float32"
        ):
            prediction_df = m.predict_image(image=image)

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

    def test_predict_big_file(self, m, big_file):
        m.config.train.fast_dev_run = False
        m.create_trainer()
        df = m.predict_file(csv_file=big_file, root_dir=os.path.dirname(big_file))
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

    def test_predict_small_file(self, m):
        csv_file = get_data("OSBS_029.csv")
        df = m.predict_file(csv_file, root_dir=os.path.dirname(csv_file))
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

    def test_over_score_thresh(self, m):
        """A user might want to change the config after model training and update the score thresh."""
        img = get_data("OSBS_029.png")
        original_score_thresh = m.model.score_thresh
        high_thresh = 0.6
        m.model.score_thresh = high_thresh

        boxes = m.predict_image(path=img)

        assert all(boxes.score > high_thresh)
        assert m.model.score_thresh == high_thresh
        assert not m.model.score_thresh == original_score_thresh

    def test_batch_prediction(self, m, path):
        ds = prediction.SingleImage(path=path, patch_overlap=0.1, patch_size=300)
        dl = DataLoader(ds, batch_size=3)

        predictions = []
        for batch in dl:
            batch_predictions = m.predict_batch(batch)
            predictions.extend(batch_predictions)

        assert len(predictions) == len(ds)
        for image_pred in predictions:
            assert isinstance(image_pred, pd.DataFrame)
            assert "label" in image_pred.columns
            assert "score" in image_pred.columns
            assert "geometry" in image_pred.columns

    def test_batch_inference_consistency(self, m, path):
        ds = prediction.SingleImage(path=path, patch_overlap=0.1, patch_size=300)
        dl = DataLoader(ds, batch_size=4)

        batch_predictions = []
        for batch in dl:
            batch_prediction = m.predict_batch(batch)
            batch_predictions.extend(batch_prediction)

        single_predictions = []
        for image in ds:
            image = np.rollaxis(image.numpy(), 0, 3) * 255.0
            single_prediction = m.predict_image(image=image)
            single_predictions.append(single_prediction)

        batch_df = pd.concat(batch_predictions, ignore_index=True)
        single_df = pd.concat(single_predictions, ignore_index=True)

        for col in ["xmin", "ymin", "xmax", "ymax"]:
            batch_df[col] = batch_df[col].astype(int)
            single_df[col] = single_df[col].astype(int)
        pd.testing.assert_frame_equal(
            batch_df[["xmin", "ymin", "xmax", "ymax"]],
            single_df[["xmin", "ymin", "xmax", "ymax"]],
            check_dtype=False,
        )

    def test_predict_file_mixed_sizes(self, m, tmp_path):
        """Mixed-size images should yield predictions in original image coordinates."""
        src_path = get_data("OSBS_029.tif")
        img = Image.open(src_path).convert("RGB")

        w, h = img.size
        small = img.resize((max(64, w // 2), max(64, h // 2)))
        large = img.resize((min(w * 2, 2 * w), min(h * 2, 2 * h)))

        small_name = "mixed_small.png"
        large_name = "mixed_large.png"
        small.save(os.path.join(tmp_path, small_name))
        large.save(os.path.join(tmp_path, large_name))

        csv_path = os.path.join(tmp_path, "mixed_images.csv")
        df = pd.DataFrame({"image_path": [small_name, large_name]})
        df["label"] = "Tree"
        geometry = read_file(get_data("OSBS_029.csv"))["geometry"]
        df["geometry"] = [geometry.iloc[0] for _ in range(len(df))]
        df.to_csv(csv_path, index=False)

        m.config.validation.size = 200
        preds = m.predict_file(csv_file=csv_path, root_dir=str(tmp_path))

        assert preds.ymax.max() > 200


class TestTreeTileAcceptance:
    def test_predict_tile_and_plot(self, m, tmp_path):
        sample_image_path = get_data("OSBS_029.png")
        results = m.predict_tile(path=sample_image_path)
        visualize.plot_results(results, savedir=tmp_path)

        assert os.path.exists(os.path.join(tmp_path, "OSBS_029.png"))

    @pytest.mark.parametrize("dataloader_strategy", ["single", "window", "batch"])
    def test_predict_tile(self, m, path, dataloader_strategy):
        m.config.train.fast_dev_run = False
        m.create_trainer()

        if dataloader_strategy == "single":
            image_path = path
        elif dataloader_strategy == "window":
            image_path = get_data("test_tiled.tif")
        else:
            image_path = [path]

        prediction_df = m.predict_tile(
            path=image_path,
            patch_size=300,
            dataloader_strategy=dataloader_strategy,
            patch_overlap=0,
        )

        assert isinstance(prediction_df, pd.DataFrame)
        assert set(prediction_df.columns) == {
            "xmin",
            "ymin",
            "xmax",
            "ymax",
            "label",
            "score",
            "image_path",
            "geometry",
        }
        assert not prediction_df.empty

        # Assert there are predictions in each corner of the image
        assert prediction_df.xmin.min() < 50
        assert prediction_df.xmin.max() > 350
        assert prediction_df.ymin.min() < 50
        assert prediction_df.ymin.max() > 350

        plot_results(prediction_df, show=False)

    def test_predict_tile_projected(self, m, path):
        """project=True should return predictions projected into the raster's CRS."""
        m.config.train.fast_dev_run = False
        m.create_trainer()

        prediction_df = m.predict_tile(
            path=path, patch_size=300, patch_overlap=0, project=True
        )

        assert isinstance(prediction_df, gpd.GeoDataFrame)
        assert prediction_df.crs is not None

        with rio.open(path) as src:
            assert prediction_df.crs == src.crs
            raster_bounds = shapely.geometry.box(*src.bounds)

        assert prediction_df.geometry.intersects(raster_bounds).all()

    def test_predict_tile_serial_single(self, m):
        path1 = get_data("OSBS_029.png")
        path2 = get_data("SOAP_031.png")
        m.config.train.fast_dev_run = False
        m.create_trainer()
        prediction_df = m.predict_tile(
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

    def test_predict_tile_batch_uses_global_image_indices(self, m, tmp_path):
        """Batch strategy must assign image_path using global dataset indices, not batch position."""
        source = get_data("OSBS_029.png")
        num_images = 3
        paths = []
        for i in range(num_images):
            dest = tmp_path / f"image_{i}.png"
            shutil.copy(source, dest)
            paths.append(str(dest))
        m.config.train.fast_dev_run = False
        m.create_trainer()
        prediction_df = m.predict_tile(
            path=paths,
            patch_size=400,
            patch_overlap=0,
            dataloader_strategy="batch",
        )
        unique_paths = prediction_df.image_path.unique().tolist()
        assert len(unique_paths) == num_images
        expected_basenames = sorted(os.path.basename(p) for p in paths)
        assert sorted(unique_paths) == expected_basenames

    def test_predict_tile_equivalence(self, m):
        tile_path = get_data("test_tiled.tif")
        in_memory_prediction = m.predict_tile(
            path=tile_path, patch_size=300, patch_overlap=0, dataloader_strategy="single"
        )
        not_in_memory_prediction = m.predict_tile(
            path=tile_path, patch_size=300, patch_overlap=0, dataloader_strategy="window"
        )

        assert len(in_memory_prediction) == len(not_in_memory_prediction)

    def test_predict_tile_from_array(self, m, path):
        image = np.array(Image.open(path))
        m.config.train.fast_dev_run = False
        m.create_trainer()
        prediction_df = m.predict_tile(image=image, patch_size=300)

        assert not prediction_df.empty

    def test_predict_tile_with_crop_model(self, m, config):
        image_path = get_data("SOAP_061.png")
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

    def test_predict_tile_with_multiple_crop_models(self, m, config):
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

        m.config.train.fast_dev_run = False
        m.create_trainer()
        result = m.predict_tile(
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


class TestTreeTrainAndHubAcceptance:
    def test_tensorboard_logger(self, trainable_m, tmp_path):
        if importlib.util.find_spec("tensorboard"):
            annotations_file = get_data("testfile_deepforest.csv")
            logger = TensorBoardLogger(save_dir=tmp_path)
            trainable_m.config.train.csv_file = annotations_file
            trainable_m.config.train.root_dir = os.path.dirname(annotations_file)
            trainable_m.config.train.fast_dev_run = False
            trainable_m.config.validation.csv_file = annotations_file
            trainable_m.config.validation.root_dir = os.path.dirname(annotations_file)
            trainable_m.config.validation.val_accuracy_interval = 1
            trainable_m.config.train.epochs = 1
            trainable_m.config.log_root = str(tmp_path)

            trainable_m.create_trainer(
                logger=logger, limit_train_batches=1, limit_val_batches=1
            )
            trainable_m.trainer.fit(trainable_m)

            assert trainable_m.trainer.logged_metrics["box_precision"]
            assert trainable_m.trainer.logged_metrics["box_recall"]
        else:
            print("TensorBoard is not installed. Skipping test_tensorboard_logger.")

    def test_load_model(self, dummy_box_model, tmp_path):
        m = main.deepforest(model=dummy_box_model, config_args={"log_root": str(tmp_path)})
        imgpath = get_data("OSBS_029.png")
        m.load_model("ethanwhite/df-test")
        boxes = m.predict_image(path=imgpath)
        assert not boxes.empty

    def test_validate(self, m):
        m.trainer = None
        # Turn off trainer to test copying on some linux devices.
        before = copy.deepcopy(m)
        m.create_trainer()
        m.trainer.validate(m)
        # assert no weights have changed
        for p1, p2 in zip(before.named_parameters(), m.named_parameters()):
            assert p1[1].ne(p2[1]).sum() == 0

    @pytest.mark.parametrize("architecture", ALL_ARCHITECTURES)
    def test_empty_model_labels_single(self, architecture, tmp_path):
        """Verify that we can set up a single class model from scratch with custom labels."""
        labels = {"Test": 0}
        m = main.deepforest(
            config_args={
                "architecture": architecture,
                "num_classes": 1,
                "label_dict": labels,
                "model": {"name": None},
                "log_root": str(tmp_path),
            }
        )

        assert m.model.num_classes == 1
        assert m.label_dict == labels

    @pytest.mark.parametrize("architecture", ALL_ARCHITECTURES)
    def test_empty_model_labels_multi(self, architecture, tmp_path):
        """Verify that we can set up a multi-class model from scratch with custom labels."""
        labels = {"Test": 0, "Test_2": 1}
        m = main.deepforest(
            config_args={
                "architecture": architecture,
                "num_classes": 2,
                "label_dict": labels,
                "model": {"name": None},
                "log_root": str(tmp_path),
            }
        )

        assert m.model.num_classes == 2
        assert m.label_dict == labels

    def test_evaluate_on_epoch_interval(self, trainable_m):
        trainable_m.config.validation.val_accuracy_interval = 1
        trainable_m.config.train.epochs = 1
        trainable_m.create_trainer()
        trainable_m.trainer.fit(trainable_m)
        assert trainable_m.trainer.logged_metrics["box_precision"]
        assert trainable_m.trainer.logged_metrics["box_recall"]

    def test_huggingface_model_loads_correct_label_dict(self):
        """Regression test for #1286: HuggingFace models load label_dict from config.json."""
        m = main.deepforest()
        m.load_model(model_name="weecology/everglades-bird-species-detector")

        expected = {
            "Anhinga",
            "Great Blue Heron",
            "Great Egret",
            "Roseate Spoonbill",
            "Snowy Egret",
            "White Ibis",
            "Wood Stork",
        }

        actual = set(m.label_dict.keys())
        assert actual == expected, f"Expected {expected}, got {actual}"

    def test_save_and_reload_checkpoint(self, trainable_m, tmp_path):
        """Test that predictions are identical after saving and reloading a released model checkpoint."""
        img_path = get_data(path="2019_YELL_2_528000_4978000_image_crop2.png")
        csv_file = get_data("OSBS_029.csv")
        root_dir = os.path.dirname(csv_file)

        trainable_m.config.train.csv_file = csv_file
        trainable_m.config.train.root_dir = root_dir
        trainable_m.config.train.fast_dev_run = True
        trainable_m.config.validation.csv_file = csv_file
        trainable_m.config.validation.root_dir = root_dir
        trainable_m.create_trainer()
        trainable_m.trainer.fit(trainable_m)
        pred_after_train = trainable_m.predict_image(path=img_path)

        checkpoint_path = str(tmp_path / "checkpoint.ckpt")
        trainable_m.save_model(checkpoint_path)

        loaded = main.deepforest.load_from_checkpoint(
            checkpoint_path,
            config_args={
                "train": {"csv_file": csv_file, "root_dir": root_dir},
                "validation": {"csv_file": csv_file, "root_dir": root_dir},
            },
        )
        pred_after_reload = loaded.predict_image(path=img_path)

        assert not pred_after_train.empty
        assert not pred_after_reload.empty
        assert trainable_m.config == loaded.config
        sd_a, sd_b = trainable_m.model.state_dict(), loaded.model.state_dict()
        assert sd_a.keys() == sd_b.keys()
        for key in sd_a:
            assert torch.equal(sd_a[key], sd_b[key]), f"Mismatch found in key: {key}"
        pd.testing.assert_frame_equal(pred_after_train, pred_after_reload)
