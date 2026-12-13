import os
import subprocess
import sys
from importlib.resources import files

import pandas as pd
import pytest
from hydra.core.global_hydra import GlobalHydra

from deepforest import get_data
from deepforest.scripts.cli import main
from deepforest.scripts.evaluate import evaluate
from deepforest.utilities import load_config

SCRIPT = files("deepforest.scripts").joinpath("cli.py")


@pytest.fixture()
def evaluate_config():
    return load_config(
        overrides={
            "validation": {
                "csv_file": get_data("OSBS_029.csv"),
                "root_dir": os.path.dirname(get_data("OSBS_029.csv")),
            },
        }
    )


def test_evaluate_with_ground_truth(evaluate_config, tmp_path):
    output_path = tmp_path / "results.csv"
    evaluate(
        evaluate_config,
        ground_truth=get_data("OSBS_029.csv"),
        root_dir=os.path.dirname(get_data("OSBS_029.csv")),
        output_path=str(output_path),
    )
    assert output_path.exists()
    results = pd.read_csv(output_path)
    assert len(results) > 0


def test_evaluate_saves_output(evaluate_config, tmp_path):
    output_path = tmp_path / "eval_results.csv"
    evaluate(
        evaluate_config,
        ground_truth=get_data("OSBS_029.csv"),
        root_dir=os.path.dirname(get_data("OSBS_029.csv")),
        output_path=str(output_path),
    )
    assert output_path.exists()
    results = pd.read_csv(output_path)
    assert "metric" in results.columns
    assert "value" in results.columns
    assert len(results) > 0


def test_evaluate_missing_input_raises():
    config = load_config()
    with pytest.raises(ValueError, match="No CSV file provided"):
        evaluate(config)


def test_evaluate_uses_validation_csv_from_config(evaluate_config, tmp_path):
    output_path = tmp_path / "results.csv"
    evaluate(evaluate_config, ground_truth=None, output_path=str(output_path))
    assert output_path.exists()
    results = pd.read_csv(output_path)
    assert len(results) > 0


def test_evaluate_uses_root_dir_from_config(tmp_path):
    csv_file = get_data("OSBS_029.csv")
    root_dir = os.path.dirname(csv_file)
    config = load_config(
        overrides={
            "validation": {
                "root_dir": root_dir,
            },
        }
    )
    output_path = tmp_path / "results.csv"
    evaluate(config, ground_truth=csv_file, root_dir=None, output_path=str(output_path))
    assert output_path.exists()
    results = pd.read_csv(output_path)
    assert len(results) > 0


def test_evaluate_saves_predictions(tmp_path):
    csv_file = get_data("OSBS_029.csv")
    root_dir = os.path.dirname(csv_file)
    config = load_config()
    predictions_path = tmp_path / "saved_predictions.csv"
    evaluate(
        config,
        ground_truth=csv_file,
        root_dir=root_dir,
        save_predictions=str(predictions_path),
    )
    assert predictions_path.exists()
    predictions = pd.read_csv(predictions_path)
    assert "xmin" in predictions.columns
    assert "ymin" in predictions.columns
    assert len(predictions) > 0


def test_cli_evaluate_subcommand(tmp_path):
    csv_file = get_data("OSBS_029.csv")
    root_dir = os.path.dirname(csv_file)
    output_path = tmp_path / "cli_eval.csv"

    result = subprocess.run(
        [
            sys.executable,
            SCRIPT,
            "evaluate",
            csv_file,
            "--root-dir",
            root_dir,
            "-o",
            str(output_path),
            f"validation.csv_file={csv_file}",
            f"validation.root_dir={root_dir}",
        ],
        capture_output=True,
        text=True,
        check=True,
    )

    assert result.returncode == 0
    assert output_path.exists()


@pytest.mark.parametrize(
    ("flag", "threshold", "expected"),
    [("--predictions", 0.4, 1.0), ("--predictions-csv", 0.6, 0.0)],
)
def test_cli_evaluate_saved_predictions(
    tmp_path, monkeypatch, mocker, capsys, flag, threshold, expected
):
    ground_truth = pd.read_csv(get_data("OSBS_029.csv"), nrows=1)
    ground_truth.to_csv(tmp_path / "ground_truth.csv", index=False)
    predictions = ground_truth.assign(
        xmin=(ground_truth.xmin + ground_truth.xmax) / 2, score=0.9
    )
    predictions.to_csv(tmp_path / "predictions.csv", index=False)
    model = mocker.patch("deepforest.scripts.evaluate.deepforest")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "deepforest",
            "evaluate",
            "ground_truth.csv",
            flag,
            "predictions.csv",
            "--save-predictions",
            "generated.csv",
            "-o",
            "results/metrics.csv",
            f"validation.iou_threshold={threshold}",
        ],
    )

    try:
        main()
    finally:
        GlobalHydra.instance().clear()

    model.assert_not_called()
    assert not (tmp_path / "generated.csv").exists()
    assert "Evaluation Results" in capsys.readouterr().out
    metrics = pd.read_csv(tmp_path / "results/metrics.csv").set_index("metric")["value"]
    assert metrics["box_recall"] == expected
    assert metrics["box_precision"] == expected
    if expected:
        assert metrics["Tree_Recall"] == expected
        assert metrics["Tree_Precision"] == expected


@pytest.mark.parametrize(
    ("contents", "error", "message"),
    [
        (None, FileNotFoundError, "predictions.csv"),
        ("image_path,xmin,ymin,xmax,ymax\n", ValueError, "no label column"),
    ],
)
def test_evaluate_invalid_predictions(
    evaluate_config, tmp_path, mocker, contents, error, message
):
    predictions = tmp_path / "predictions.csv"
    if contents is not None:
        predictions.write_text(contents, encoding="utf-8")
    model = mocker.patch("deepforest.scripts.evaluate.deepforest")

    with pytest.raises(error, match=message):
        evaluate(evaluate_config, predictions=str(predictions))

    model.assert_not_called()


@pytest.mark.parametrize(
    ("columns", "coordinates", "task"),
    [
        ("x,y", "10,20", "point"),
        ("geometry", '"POLYGON ((0 0, 0 2, 2 2, 2 0, 0 0))"', "polygon"),
    ],
)
def test_evaluate_saved_prediction_geometry(tmp_path, columns, coordinates, task):
    ground_truth = tmp_path / "ground_truth.csv"
    ground_truth.write_text(
        f"image_path,label,{columns}\nimage.png,Tree,{coordinates}\n", encoding="utf-8"
    )
    predictions = tmp_path / "predictions.csv"
    predictions.write_text(ground_truth.read_text(encoding="utf-8"), encoding="utf-8")
    output = tmp_path / "metrics.csv"

    evaluate(
        load_config(),
        ground_truth=str(ground_truth),
        predictions=str(predictions),
        output_path=str(output),
    )

    metrics = pd.read_csv(output).set_index("metric")["value"]
    assert metrics[f"{task}_recall"] == 1.0
    assert metrics[f"{task}_precision"] == 1.0


def test_evaluate_empty_saved_predictions(evaluate_config, tmp_path):
    predictions = tmp_path / "predictions.csv"
    pd.read_csv(evaluate_config.validation.csv_file, nrows=0).to_csv(
        predictions, index=False
    )
    output = tmp_path / "metrics.csv"

    evaluate(evaluate_config, predictions=str(predictions), output_path=str(output))

    metrics = pd.read_csv(output).set_index("metric")["value"]
    assert metrics["box_recall"] == 0.0
    assert pd.isna(metrics["box_precision"])


def test_evaluate_generates_predictions(evaluate_config, tmp_path, mocker):
    model = mocker.patch("deepforest.scripts.evaluate.deepforest")
    model.return_value.evaluate.return_value = {
        "box_recall": 0.5,
        "predictions": pd.DataFrame({"image_path": ["image.png"]}),
    }
    model.return_value.precision_recall_metric._class_recall = None
    predictions = tmp_path / "predictions.csv"
    output = tmp_path / "metrics.csv"

    evaluate(evaluate_config, save_predictions=str(predictions), output_path=str(output))

    model.assert_called_once_with(config=evaluate_config)
    model.return_value.evaluate.assert_called_once_with(
        csv_file=evaluate_config.validation.csv_file,
        root_dir=evaluate_config.validation.root_dir,
    )
    assert pd.read_csv(predictions)["image_path"].tolist() == ["image.png"]
    assert pd.read_csv(output).to_dict("records") == [
        {"metric": "box_recall", "value": 0.5}
    ]
