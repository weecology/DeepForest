# Test visualize
import os

import cv2
import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from PIL import Image
from shapely import geometry

from deepforest import get_data
from deepforest import main
from deepforest import utilities
from deepforest import visualize


@pytest.fixture
def gdf_poly():
    data = {
        'geometry': [geometry.Polygon([(10, 10), (20, 10), (20, 20), (10, 20), (15, 25)]),
                        geometry.Polygon([(30, 30), (40, 30), (40, 40), (30, 40), (35, 35)])],
        'label': ['Tree', 'Tree'],
        'image_path': [get_data("OSBS_029.tif"), get_data("OSBS_029.tif")],
        'score': [0.9, 0.8]
    }
    gdf = gpd.GeoDataFrame(data)
    gdf.root_dir = os.path.dirname(get_data("OSBS_029.tif"))
    return gdf

@pytest.fixture
def gdf_point():
    # Create a mock DataFrame with point annotations
    data = {
        'x': [15, 25],
        'y': [15, 25],
        'label': ['Tree', 'Tree'],
        'image_path': [get_data("OSBS_029.tif"), get_data("OSBS_029.tif")],
    }
    df = pd.DataFrame(data)
    gdf = utilities.read_file(df, root_dir=os.path.dirname(get_data("OSBS_029.tif")))
    gdf.root_dir = os.path.dirname(get_data("OSBS_029.tif"))
    return gdf


@pytest.fixture
def gdf_box():
    # Create a mock DataFrame with box annotations
    data = {
        'xmin': [10, 20],
        'ymin': [10, 20],
        'xmax': [30, 40],
        'ymax': [30, 40],
        'label': ['Tree', 'Tree'],
        'image_path': [get_data("OSBS_029.tif"), get_data("OSBS_029.tif")],
        "score": [0.9, 0.8]
    }
    df = pd.DataFrame(data)
    gdf = utilities.read_file(df, root_dir=os.path.dirname(get_data("OSBS_029.tif")))
    gdf.root_dir = os.path.dirname(get_data("OSBS_029.tif"))
    return gdf


def test_multi_class_plot(tmp_path):
    results = pd.read_csv(get_data("testfile_multi.csv"))
    results = utilities.read_file(results, root_dir=os.path.dirname(get_data("SOAP_061.png")))
    visualize.plot_results(results, savedir=tmp_path)

    assert os.path.exists(os.path.join(tmp_path, "SOAP_061.png"))


def test_convert_to_sv_format(gdf_box):

    # Call the function
    detections = visualize.convert_to_sv_format(gdf_box)

    # Expected values
    expected_boxes = np.array([[10, 10, 30, 30], [20, 20, 40, 40]], dtype=np.float32)
    expected_labels = np.array([0, 0])
    expected_scores = np.array([0.9, 0.8])

    # Assertions
    np.testing.assert_array_equal(detections.xyxy, expected_boxes)
    np.testing.assert_array_equal(detections.class_id, expected_labels)
    np.testing.assert_array_equal(detections.confidence, expected_scores)
    assert detections['class_name'] == ['Tree', 'Tree']




def test_plot_annotations(gdf_box, tmp_path):

    # Call the function
    visualize.plot_annotations(gdf_box, savedir=tmp_path)

    # Assertions
    assert (tmp_path / "OSBS_029.png").exists()


def test_plot_results_box(gdf_box, tmp_path):

    # Call the function
    visualize.plot_results(gdf_box, savedir=tmp_path)

    # Assertions
    assert (tmp_path / "OSBS_029.png").exists()


def test_plot_results_point(gdf_point, tmp_path):

    # Call the function
    visualize.plot_results(gdf_point, savedir=tmp_path)

    # Assertions
    assert (tmp_path / "OSBS_029.png").exists()

def test_plot_results_polygon(gdf_poly, tmp_path):
    # Call the function without height/width
    visualize.plot_results(gdf_poly, savedir=tmp_path)

    # Assertions
    assert (tmp_path / "OSBS_029.png").exists()


def test_plot_results_color_is_rgb(gdf_box, tmp_path):
    # supervision treats numpy images as BGR, so a red box used to come out blue
    visualize.plot_results(gdf_box, savedir=tmp_path, results_color=[255, 0, 0], show=False)

    plotted = np.array(Image.open(tmp_path / "OSBS_029.png"))
    assert (plotted == [255, 0, 0]).all(axis=-1).any()
    assert not (plotted == [0, 0, 255]).all(axis=-1).any()


def test_plot_annotations_color_is_rgb(gdf_box, tmp_path):
    visualize.plot_annotations(gdf_box, savedir=tmp_path, color=[255, 0, 0], show=False)

    plotted = np.array(Image.open(tmp_path / "OSBS_029.png"))
    assert (plotted == [255, 0, 0]).all(axis=-1).any()
    assert not (plotted == [0, 0, 255]).all(axis=-1).any()


def test_plot_with_relative_paths(tmp_path):
    # Test that plot_results and plot_annotations work with relative paths and root_dir
    full_path = get_data("OSBS_029.png")
    relative_name = os.path.basename(full_path)
    root_dir = os.path.dirname(full_path)

    data = {
        'geometry': [geometry.Polygon([(10, 10), (20, 10), (20, 20), (10, 20), (15, 25)])],
        'label': ['Tree'],
        'image_path': [relative_name],
        'score': [0.9]
    }
    gdf = gpd.GeoDataFrame(data)
    gdf.root_dir = root_dir

    visualize.plot_results(gdf, savedir=tmp_path, show=False)
    visualize.plot_annotations(gdf, savedir=tmp_path, show=False)
    assert (tmp_path / "OSBS_029.png").exists()




def test_image_from_path_or_array():
    image_path = visualize._load_image(np.array(Image.open(get_data("OSBS_029.tif"))))
    image_array = visualize._load_image(get_data("OSBS_029.tif"))
    assert np.allclose(image_path, image_array)


def test_image_from_pil():
    image = visualize._load_image(Image.open(get_data("OSBS_029.tif")))
    assert image is not None


def test_load_chw_to_hwc():
    image = np.random.randint(0, 255, size=(3, 100, 100), dtype=np.uint8)
    image = visualize._load_image(image)
    assert image.shape == (100, 100, 3)


def test_load_chw_to_hwc_tiny_image():
    image = np.random.randint(0, 255, size=(3, 3, 100), dtype=np.uint8)
    image = visualize._load_image(image)
    assert image.shape == (3, 100, 3)


def test_load_drop_alpha():
    image = np.random.randint(0, 255, size=(100, 100, 4), dtype=np.uint8)
    image = visualize._load_image(image)
    assert image.shape == (100, 100, 3)


def test_image_from_gdf(gdf_poly):
    image = visualize._load_image(df=gdf_poly)
    assert image is not None


def test_check_dtype_rescale():
    image = np.random.random((100, 100, 3))
    assert image.dtype != np.uint8
    image = visualize._load_image(image)
    assert image.dtype == np.uint8
    assert image.max() >=0 and image.max() <= 255


def test_check_float_image_non_unitary():
    # Shift distribution to [-1,1]
    image = 2*np.random.random((100, 100, 3)) - 1
    image = visualize._load_image(image)
    assert image.max() >=0 and image.max() <= 255


@pytest.mark.xfail
def test_image_empty():
    image = visualize._load_image()
    assert image is not None


def test_convert_to_sv_format_empty_dataframe():
    """Test that convert_to_sv_format handles empty DataFrame gracefully.

    Regression test for https://github.com/weecology/DeepForest/issues/1346
    """
    import supervision as sv

    # Create empty GeoDataFrame
    empty_df = gpd.GeoDataFrame({
        'geometry': [],
        'label': [],
        'score': []
    })

    # Should return empty Detections, not crash
    result = visualize.convert_to_sv_format(empty_df)

    assert isinstance(result, sv.Detections)
    assert len(result) == 0


@pytest.fixture
def gdf_multipolygon():
    # A MultiPolygon alongside a plain polygon
    data = {
        'geometry': [geometry.MultiPolygon([geometry.box(30, 30, 40, 40),
                                            geometry.box(50, 50, 55, 55)]),
                     geometry.Polygon([(10, 10), (20, 10), (15, 25)])],
        'label': ['Tree', 'Tree'],
        'image_path': [get_data("OSBS_029.tif"), get_data("OSBS_029.tif")],
        'score': [0.9, 0.8]
    }
    gdf = gpd.GeoDataFrame(data)
    gdf.root_dir = os.path.dirname(get_data("OSBS_029.tif"))
    return gdf


def test_convert_to_sv_format_multipolygon(gdf_multipolygon):
    """MultiPolygons are represented by their largest part."""
    result = visualize.convert_to_sv_format(gdf_multipolygon)

    assert len(result) == 2
    assert result.mask.shape[0] == 2


def test_convert_to_sv_format_drops_empty_polygons():
    """Empty geometries are dropped and don't cause errors."""
    data = {
        'geometry': [geometry.Polygon([(10, 10), (20, 10), (15, 25)]),
                     geometry.Polygon()],
        'label': ['Tree', 'Tree'],
        'image_path': [get_data("OSBS_029.tif"), get_data("OSBS_029.tif")],
        'score': [0.9, 0.8]
    }
    gdf = gpd.GeoDataFrame(data)
    gdf.root_dir = os.path.dirname(get_data("OSBS_029.tif"))

    result = visualize.convert_to_sv_format(gdf)

    assert len(result) == 1
    assert result.confidence[0] == 0.9


def test_convert_to_sv_format_label_mapping_is_sorted():
    """Class ids follow sorted label order, not row order."""
    data = {
        'geometry': [geometry.box(0, 0, 10, 10),
                     geometry.box(20, 20, 30, 30),
                     geometry.box(40, 40, 50, 50)],
        'label': ['Tree', 'Bird', 'Tree'],
        'image_path': [get_data("OSBS_029.tif")] * 3,
        'score': [0.9, 0.8, 0.7]
    }
    gdf = gpd.GeoDataFrame(data)
    gdf.root_dir = os.path.dirname(get_data("OSBS_029.tif"))

    result = visualize.convert_to_sv_format(gdf)

    # Bird sorts before Tree regardless of which appears first in the frame.
    assert list(result.class_id) == [1, 0, 1]
    assert list(result.data["class_name"]) == ['Tree', 'Bird', 'Tree']


def test_predict_boxes_and_plot(dummy_box_model, tmp_path):
    dummy_box_model.score_thresh = 0.0
    m = main.deepforest(model=dummy_box_model, config_args={"log_root": str(tmp_path)})
    sample_image_path = get_data("OSBS_029.png")
    results = m.predict_image(path=sample_image_path)
    visualize.plot_results(results, savedir=tmp_path)

    assert os.path.exists(os.path.join(tmp_path, "OSBS_029.png"))


def test_predict_tile_and_plot(dummy_box_model, tmp_path):
    dummy_box_model.score_thresh = 0.0
    m = main.deepforest(model=dummy_box_model, config_args={"log_root": str(tmp_path)})
    sample_image_path = get_data("OSBS_029.png")
    results = m.predict_tile(path=sample_image_path)
    visualize.plot_results(results, savedir=tmp_path)

    assert os.path.exists(os.path.join(tmp_path, "OSBS_029.png"))
