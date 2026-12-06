from pathlib import Path

import geopandas as gpd
import pytest
import rasterio
from shapely.geometry import box

from deepforest import get_data, utilities


def test_box_projection_preserves_raster_edges():
    """A box covering the full raster should project to the raster's bounds."""
    image_name = "OSBS_029.tif"
    image_path = Path(get_data(image_name))
    with rasterio.open(image_path) as source:
        bounds = source.bounds
        resolution = source.res[0]
        pixel_bounds = (0, 0, source.width, source.height)

    boxes = gpd.GeoDataFrame({"image_path": [image_name]}, geometry=[box(*pixel_bounds)])
    projected = utilities.image_to_geo_coordinates(boxes, root_dir=image_path.parent)
    assert projected.geometry.iloc[0].bounds == pytest.approx(tuple(bounds), rel=0)

    round_tripped = utilities.geo_to_image_coordinates(projected, bounds, resolution)
    assert round_tripped.geometry.iloc[0].bounds == pytest.approx(
        pixel_bounds, rel=0, abs=1e-8
    )
