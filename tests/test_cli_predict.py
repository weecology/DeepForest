import os

import pandas as pd
import pytest

from deepforest import get_data
from deepforest.scripts import cli
from deepforest.scripts.predict import predict
from deepforest.utilities import load_config


@pytest.fixture()
def predict_config(tiny_detr, tmp_path):
    return load_config(
        overrides={
            "architecture": "automodel",
            "model": {"name": tiny_detr},
            "score_thresh": 0.0,  # Keep low-confidence boxes from randomly initialized weights
            "log_root": str(tmp_path),
            "validation": {
                "csv_file": get_data("OSBS_029.csv"),
                "root_dir": os.path.dirname(get_data("OSBS_029.csv")),
            },
        },
    )


def test_predict_single_image(predict_config, tmp_path):
    # Test basic prediction
    output_path = tmp_path / "predictions.csv"
    predict(
        predict_config,
        input_path=get_data("OSBS_029.png"),
        output_path=str(output_path),
    )

    assert output_path.exists()
    df = pd.read_csv(output_path)
    assert not df.empty


def test_predict_tile_image(predict_config, tmp_path):
    # Test tiled prediction
    output_path = tmp_path / "predictions.csv"
    predict(
        predict_config,
        input_path=get_data("australia.tif"),
        output_path=str(output_path),
        mode="tile",
    )

    assert output_path.exists()
    df = pd.read_csv(output_path)
    assert not df.empty


def test_predict_missing_input_raises():
    config = load_config()
    with pytest.raises(ValueError, match="No input file provided"):
        predict(config)


def test_predict_csv_uses_root_dir_from_config(tiny_detr, tmp_path):
    # Test that when input is a CSV file and no root_dir is provided, the function uses config.validation.root_dir as root_dir
    csv_file = get_data("OSBS_029.csv")
    root_dir = os.path.dirname(csv_file)
    config = load_config(
        overrides={
            "architecture": "automodel",
            "model": {"name": tiny_detr},
            "score_thresh": 0.0,  # Keep low-confidence boxes from randomly initialized weights
            "log_root": str(tmp_path),
            "validation": {
                "root_dir": root_dir,
            },
        },
    )
    output_path = tmp_path / "predictions.csv"
    predict(config, input_path=csv_file, output_path=str(output_path), mode="csv")
    assert output_path.exists()
    df = pd.read_csv(output_path)
    assert not df.empty


def test_predict_csv_infers_root(tiny_detr, tmp_path):
    # Test that when input is a CSV file and no root_dir is provided, the function uses the CSV directory as root_dir
    csv_file = get_data("OSBS_029.csv")
    config = load_config(
        overrides={
            "architecture": "automodel",
            "model": {"name": tiny_detr},
            "score_thresh": 0.0,  # Keep low-confidence boxes from randomly initialized weights
            "log_root": str(tmp_path),
            "validation": {
                "csv_file": csv_file,
                "root_dir": None,
            },
        },
    )
    output_path = tmp_path / "predictions.csv"
    predict(config, input_path=csv_file, output_path=str(output_path), mode="csv")
    assert output_path.exists()
    df = pd.read_csv(output_path)
    assert not df.empty


def test_predict_with_plot(predict_config, tmp_path, monkeypatch):
    # Check that plotting works (patched to avoid show)
    plot_called = []

    def mock_plot_results(df):
        plot_called.append(df)

    monkeypatch.setattr("deepforest.scripts.predict.plot_results", mock_plot_results)

    output_path = tmp_path / "predictions.csv"
    predict(
        predict_config,
        input_path=get_data("OSBS_029.png"),
        output_path=str(output_path),
        plot=True,
    )
    assert output_path.exists()
    assert len(plot_called) == 1


def test_cli_predict_subcommand(tiny_detr, tmp_path):
    image_path = get_data("OSBS_029.png")
    output_path = tmp_path / "predictions.csv"

    cli.main(
        [
            "predict",
            image_path,
            "-o",
            str(output_path),
            "architecture=automodel",
            f"model.name={tiny_detr}",
            "score_thresh=0.0",  # Keep low-confidence boxes from randomly initialized weights
            f"log_root={tmp_path}",
        ]
    )

    assert output_path.exists()
