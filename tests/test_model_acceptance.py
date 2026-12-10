"""Model acceptance tests using real pretrained HuggingFace Hub checkpoints."""

import copy
import os

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import shapely
import torch
from PIL import Image
from shapely.geometry import Point
from torch.utils.data import DataLoader

from deepforest import IoU, evaluate, get_data, main
from deepforest.datasets import prediction
from deepforest.utilities import read_file
from deepforest.visualize import plot_results

pytestmark = pytest.mark.integration

ALL_ARCHITECTURES = ["retinanet", "retinanet_dinov3", "automodel"]


@pytest.fixture()
def trainable_m(pretrained_tree_model, tmp_path):
    """Copy of pretrained tree weights for tests that involve fitting."""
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


class TestEvaluationAcceptance:
    @pytest.fixture(scope="class")
    def osbs_predictions(self, pretrained_tree_model, tmp_path_factory):
        """Predict OSBS_029.csv once for evaluation acceptance tests."""
        pretrained_tree_model.eval()
        m = main.deepforest(
            model=pretrained_tree_model,
            config_args={"log_root": str(tmp_path_factory.mktemp("logs"))},
        )
        csv_file = get_data("OSBS_029.csv")
        return m.predict_file(csv_file=csv_file, root_dir=os.path.dirname(csv_file))

    @pytest.fixture(scope="class")
    def blan_predictions(self, pretrained_tree_model, tmp_path_factory):
        """Predict the BLAN crop once for multi-geometry evaluation tests."""
        pretrained_tree_model.eval()
        m = main.deepforest(
            model=pretrained_tree_model,
            config_args={"log_root": str(tmp_path_factory.mktemp("logs"))},
        )
        image_path = get_data("2019_BLAN_3_751000_4330000_image_crop.jpg")
        return m.predict_image(path=image_path)

    def test_compute_IoU(self, osbs_predictions):
        csv_file = get_data("OSBS_029.csv")
        predictions = osbs_predictions.copy()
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

    def test_evaluate_image(self, osbs_predictions):
        csv_file = get_data("OSBS_029.csv")
        predictions = osbs_predictions.copy()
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

    def test_evaluate_boxes(self, osbs_predictions):
        csv_file = get_data("OSBS_029.csv")
        predictions = osbs_predictions.copy()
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
    def test_evaluate_boxes_as_geometry(
        self, blan_predictions, geometry_type, ground_truth_file, thresholds
    ):
        """Predict boxes then convert to different geometry types and evaluate."""
        predictions = blan_predictions.copy()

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


class TestTreeTrainAndHubAcceptance:
    def test_load_model(self, dummy_box_model, tmp_path):
        m = main.deepforest(model=dummy_box_model, config_args={"log_root": str(tmp_path)})
        imgpath = get_data("OSBS_029.png")
        m.load_model("ethanwhite/df-test")
        boxes = m.predict_image(path=imgpath)
        assert not boxes.empty

    @pytest.mark.parametrize("architecture", ALL_ARCHITECTURES)
    def test_empty_model_labels_single(self, architecture, dinov3_encoder, tmp_path):
        """Verify that we can set up a single class model from scratch with custom labels."""
        labels = {"Test": 0}
        model_name = dinov3_encoder if architecture == "retinanet_dinov3" else None
        m = main.deepforest(
            config_args={
                "architecture": architecture,
                "num_classes": 1,
                "label_dict": labels,
                "model": {"name": model_name},
                "log_root": str(tmp_path),
            }
        )

        assert m.model.num_classes == 1
        assert m.label_dict == labels

    @pytest.mark.parametrize("architecture", ALL_ARCHITECTURES)
    def test_empty_model_labels_multi(self, architecture, dinov3_encoder, tmp_path):
        """Verify that we can set up a multi-class model from scratch with custom labels."""
        labels = {"Test": 0, "Test_2": 1}
        model_name = dinov3_encoder if architecture == "retinanet_dinov3" else None
        m = main.deepforest(
            config_args={
                "architecture": architecture,
                "num_classes": 2,
                "label_dict": labels,
                "model": {"name": model_name},
                "log_root": str(tmp_path),
            }
        )

        assert m.model.num_classes == 2
        assert m.label_dict == labels

    def test_save_and_reload_checkpoint(self, trainable_m, tmp_path):
        """Test that predictions are identical after saving and reloading a released model checkpoint."""
        img_path = get_data(path="OSBS_029.png")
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
