# Test evaluate
# Test IoU
import os

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest

from deepforest import IoU
from deepforest import evaluate
from deepforest import get_data
from deepforest import main
from deepforest.utilities import read_file

from PIL import Image
from shapely import maximum_inscribed_circle
from shapely.geometry import Point, box



def test_evaluate_boxes_multiclass():
    csv_file = get_data("testfile_multi.csv")
    ground_truth = read_file(csv_file)
    ground_truth["label"] = ground_truth.label.astype("category").cat.codes

    # Manipulate the data to create some false positives
    predictions = ground_truth.copy()
    predictions["score"] = 1
    predictions.iloc[[36, 35, 34], predictions.columns.get_indexer(['label'])]
    results = evaluate.evaluate_geometry(predictions=predictions,
                                      ground_df=ground_truth)

    assert results["results"].shape[0] == ground_truth.shape[0]
    assert results["class_recall"].shape == (2, 4)


def test_evaluate_boxes_save_images():
    csv_file = get_data("testfile_multi.csv")
    ground_truth = read_file(csv_file)
    ground_truth["label"] = ground_truth.label.astype("category").cat.codes

    # Manipulate the data to create some false positives
    predictions = ground_truth.copy()
    predictions["score"] = 1
    predictions.iloc[[36, 35, 34], predictions.columns.get_indexer(['label'])]
    results = evaluate.evaluate_geometry(predictions=predictions,
                                      ground_df=ground_truth)


def test_evaluate_empty(dummy_box_model, tmp_path):
    # Evaluate with an empty model which should return no predictions.
    m = main.deepforest(
        model=dummy_box_model,
        config_args={"log_root": str(tmp_path)},
    )
    csv_file = get_data("OSBS_029.csv")
    results = m.evaluate(csv_file, root_dir=os.path.dirname(csv_file))

    # Does this make reasonable predictions, we know the model works.
    assert np.isnan(results["box_precision"])
    assert results["box_recall"] == 0


@pytest.fixture
def sample_results():
    # Create a sample DataFrame for testing
    data = {'true_label': [1, 1, 2], 'predicted_label': [1, 2, 1]}
    return pd.DataFrame(data)


def test_compute_class_recall(sample_results):
    # Test case with sample data
    expected_recall = pd.DataFrame({
        'label': [1, 2],
        'recall': [0.5, 0],
        'precision': [0.5, 0],
        'size': [2, 1]
    }).reset_index(drop=True)

    assert evaluate.compute_class_recall(sample_results).equals(expected_recall)


def test_point_recall():
    # Sample dataframe with one correct prediction
    predictions = pd.DataFrame({
        "image_path": ["OSBS_029.png"],
        "x": [1],
        "y": [25],
        "label": ["A"],
    })
    ground_df = pd.DataFrame({
        "image_path": ["OSBS_029.png", "OSBS_029.png"],
        "x": [1.5, 20],
        "y": [30, 300],
        "label": ["A", "B"],
    })

    results = evaluate.evaluate_geometry(ground_df=ground_df,
                                            predictions=predictions,
                                            geometry_type="point")

    # We predicted one of the two points correctly
    assert results["point_recall"] == 0.5
    # The single prediction is correct
    assert results["point_precision"] == 1

    assert isinstance(results["results"], gpd.GeoDataFrame)
    assert "predicted_label" in results["results"].columns
    assert "true_label" in results["results"].columns
    assert "geometry" in results["results"].columns


def test_evaluate_boxes_no_predictions_for_image():
    """Test evaluate_boxes when ground truth exists but no predictions for that image."""

    # Create ground truth with non-default index
    ground_truth = gpd.GeoDataFrame(
        {
            "image_path": ["image1.jpg", "image1.jpg"],
            "label": ["Tree", "Tree"],
            "xmin": [10, 50],
            "ymin": [10, 50],
            "xmax": [30, 70],
            "ymax": [30, 70],
        },
        index=[100, 200]  # Non-default index to trigger the issue
    )
    ground_truth["geometry"] = ground_truth.apply(
        lambda row: box(row["xmin"], row["ymin"], row["xmax"], row["ymax"]), axis=1
    )

    # Create predictions for a different image
    predictions = gpd.GeoDataFrame(
        {
            "image_path": ["image2.jpg"],
            "label": ["Tree"],
            "xmin": [10],
            "ymin": [10],
            "xmax": [30],
            "ymax": [30],
            "score": [0.9],
        }
    )
    predictions["geometry"] = predictions.apply(
        lambda row: box(row["xmin"], row["ymin"], row["xmax"], row["ymax"]), axis=1
    )

    # Should not raise TypeError
    results = evaluate.evaluate_geometry(
        predictions=predictions,
        ground_df=ground_truth,
        iou_threshold=0.4
    )

    # Verify results structure
    assert results["results"].shape[0] == 2  # Two ground truth boxes
    assert results["box_recall"] == 0  # No predictions for image1.jpg
    assert all(results["results"].match == False)  # No matches
    assert all(results["results"].prediction_id.isna())  # No prediction IDs


def test_match_points_box():
    # Check point matching against box ground truth
    # First point falls inside the first box; second point is outside all boxes.
    predictions = gpd.GeoDataFrame(
        {
            "image_path": ["OSBS_029.png", "OSBS_029.png"],
            "label": ["A", "B"],
            "geometry": [box(1, 1, 100, 50), box(150, 75, 200, 100)],
        },
        geometry="geometry",
    )
    ground_df = gpd.GeoDataFrame(
        {
            "image_path": ["OSBS_029.png", "OSBS_029.png"],
            "label": ["A", "B"],
            "geometry": [Point(5, 30), Point(20, 300)],
        },
        geometry="geometry",
    )

    results = IoU.match_points_box(ground_truth=ground_df, submission=predictions)

    assert results.shape[0] == ground_df.shape[0]
    assert results.loc[results.truth_id == 0, "prediction_id"].notna().all()
    assert results.loc[results.truth_id == 1, "prediction_id"].isna().all()
    assert (results.loc[results.truth_id == 0, "predicted_label"] == "A").all()
    assert (results.loc[results.truth_id == 0, "true_label"] == "A").all()
    assert "predicted_label" in results.columns
    assert "true_label" in results.columns
