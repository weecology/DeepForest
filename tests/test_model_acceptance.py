"""Model acceptance tests using real pretrained HuggingFace Hub checkpoints."""

import copy
import os

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import shapely
from omegaconf import OmegaConf
from PIL import Image
from shapely.geometry import Point

from deepforest import IoU, evaluate, get_data, main, utilities, visualize
from deepforest.conf import schema
from deepforest.models import automodel
from deepforest.utilities import read_file

pytestmark = pytest.mark.integration


# ---------------------------------------------------------------------------
# Default configuration / pretrained model loading
# ---------------------------------------------------------------------------


def test_config_main_dictconfig():
    base = OmegaConf.structured(schema.Config)
    m = main.deepforest(config=base)
    assert m.config.model.name == "weecology/deepforest-tree"


def test_config_main_empty_config():
    m = main.deepforest(config=None)
    assert m.config.model.name == "weecology/deepforest-tree"


# ---------------------------------------------------------------------------
# AutoModel (DETR) acceptance tests
# ---------------------------------------------------------------------------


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


def test_automodel_check_model(detr_config):
    model = automodel.Model(detr_config)
    model.check_model()


def test_automodel_boxes_in_output(detr_config):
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


# ---------------------------------------------------------------------------
# Point model (TreeFormer) acceptance tests
# ---------------------------------------------------------------------------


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


@pytest.fixture(scope="module")
def sample_point_prediction(pretrained_point_model, tmp_path_factory):
    pretrained_point_model.eval()
    m = main.deepforest(
        model=pretrained_point_model,
        config="point",
        config_args={"log_root": str(tmp_path_factory.mktemp("logs"))},
    )
    path = get_data("2019_BLAN_3_751000_4330000_image_crop.jpg")
    return m.predict_image(path=path)


def test_point_prediction(sample_point_prediction):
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


def test_point_evaluation(sample_point_prediction):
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


def test_point_train_single(pretrained_point_model, tmp_path):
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


def test_point_eval_single(point_model):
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


# ---------------------------------------------------------------------------
# IoU & evaluation acceptance tests with pretrained tree detector
# ---------------------------------------------------------------------------


def test_compute_IoU(m):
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


def test_evaluate_image(m):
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


def test_evaluate_boxes(m):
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
def test_evaluate_boxes_as_geometry(m, geometry_type, ground_truth_file, thresholds):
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


def test_validate_predictions_match_predict_file(m):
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


def test_validate_predictions_match_predict_file_mixed_sizes(m, tmp_path):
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


# ---------------------------------------------------------------------------
# Visualization acceptance tests with pretrained models
# ---------------------------------------------------------------------------


def test_predict_boxes_and_plot(m, tmp_path):
    sample_image_path = get_data("OSBS_029.png")
    results = m.predict_image(path=sample_image_path)
    visualize.plot_results(results, savedir=tmp_path)

    assert os.path.exists(os.path.join(tmp_path, "OSBS_029.png"))


def test_predict_points_and_plot(m_point, tmp_path):
    sample_image_path = get_data("OSBS_029.png")
    results = m_point.predict_image(path=sample_image_path)
    visualize.plot_results(results, savedir=tmp_path)

    assert os.path.exists(os.path.join(tmp_path, "OSBS_029.png"))


def test_predict_tile_and_plot(m, tmp_path):
    sample_image_path = get_data("OSBS_029.png")
    results = m.predict_tile(path=sample_image_path)
    visualize.plot_results(results, savedir=tmp_path)

    assert os.path.exists(os.path.join(tmp_path, "OSBS_029.png"))
