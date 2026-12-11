"""Point model acceptance tests using the released HuggingFace Hub checkpoint."""

import copy
import os

import pandas as pd
import pytest

from deepforest import evaluate, get_data, main, visualize

pytestmark = pytest.mark.integration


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
            "log_root": str(tmp_path),
        },
    )
    pm.create_trainer(
        limit_train_batches=1,
        limit_val_batches=0,
        num_sanity_val_steps=0,
    )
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


def test_predict_points_and_plot(m_point, tmp_path):
    sample_image_path = get_data("OSBS_029.png")
    results = m_point.predict_image(path=sample_image_path)
    visualize.plot_results(results, savedir=tmp_path)

    assert os.path.exists(os.path.join(tmp_path, "OSBS_029.png"))
