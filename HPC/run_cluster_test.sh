#!/usr/bin/env bash
# Shared launcher for DeepForest cluster pytest cases.
#
# Usage (batch):
#   sbatch --export=ALL,CASE=validation_empty_rank HPC/run_cluster_test.sbatch
#   sbatch --export=ALL,CASE=predict_crop_alive_dead HPC/run_cluster_test.sbatch
#   sbatch HPC/run_cluster_predict_test.sbatch          # CASE=predict, heavier defaults
#   sbatch HPC/run_cluster_predict_tile_test.sbatch     # CASE=predict_tile
#
# Usage (interactive allocation):
#   CASE=validation_empty_rank bash HPC/run_cluster_test.sh
#
# Add a new case by extending the CASE table below and adding a matching
# tests/test_cluster_*.py file. Keep site paths and GPU counts in this
# launcher; keep asserts in pytest.
#
# Launch styles:
#   srun_pytest  - Lightning DDP inside the test; wrap pytest with srun
#   pytest       - test shells out to srun itself; run pytest once on the node
set -euo pipefail

HPC_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=/dev/null
source "${HPC_DIR}/_cluster_common.sh"

CASE="${CASE:-validation_empty_rank}"
REPO_ROOT="$(cluster_repo_root)"
cd "${REPO_ROOT}"

export RUN_CLUSTER_TESTS="${RUN_CLUSTER_TESTS:-1}"
cluster_export_hf_home
cluster_export_pythonpath "${REPO_ROOT}"

DEFAULT_HPC_ROOT="/blue/ewhite/everglades/cluster_deepforest/hpc_test_data"
DEFAULT_BIRD_ROOT="/blue/ewhite/b.weinstein/bird_detector_retrain/zero_shot/avian_images_annotated/test_splits/patch_600"
DEFAULT_TILE_DIR="/blue/ewhite/everglades/projected_mosaics/2023/6thBridge"

GPUS_PER_NODE="${DEEPFOREST_HPC_GPUS_PER_NODE:-${SLURM_GPUS_ON_NODE:-${SLURM_GPUS_PER_NODE:-2}}}"
export DEEPFOREST_HPC_GPUS_PER_NODE="${GPUS_PER_NODE}"

PYTEST_TARGET=""
JOB_DESC=""
LAUNCH_STYLE="srun_pytest"
REQUIRED_FILES=()
REQUIRED_DIRS=()

case "${CASE}" in
    validation_empty_rank)
        JOB_DESC="empty-rank validation"
        CONDA_ENV_NAME="${CONDA_ENV_NAME:-mypredict}"
        export DEEPFOREST_HPC_VALIDATION_CSV="${DEEPFOREST_HPC_VALIDATION_CSV:-${DEFAULT_HPC_ROOT}/treeA_blank.csv}"
        export DEEPFOREST_HPC_ROOT_DIR="${DEEPFOREST_HPC_ROOT_DIR:-${DEFAULT_HPC_ROOT}}"
        PYTEST_TARGET="tests/test_cluster_validation_empty_rank.py"
        REQUIRED_FILES+=("${DEEPFOREST_HPC_VALIDATION_CSV}")
        REQUIRED_DIRS+=("${DEEPFOREST_HPC_ROOT_DIR}")
        ;;
    validation_uneven_nonempty)
        JOB_DESC="uneven nonempty validation (#1460)"
        CONDA_ENV_NAME="${CONDA_ENV_NAME:-mypredict}"
        export DEEPFOREST_HPC_VALIDATION_CSV="${DEEPFOREST_HPC_VALIDATION_CSV:-${DEFAULT_HPC_ROOT}/treeABC_blank.csv}"
        export DEEPFOREST_HPC_ROOT_DIR="${DEEPFOREST_HPC_ROOT_DIR:-${DEFAULT_HPC_ROOT}}"
        PYTEST_TARGET="tests/test_cluster_validation_uneven_nonempty.py"
        REQUIRED_FILES+=("${DEEPFOREST_HPC_VALIDATION_CSV}")
        REQUIRED_DIRS+=("${DEEPFOREST_HPC_ROOT_DIR}")
        ;;
    predict_crop_alive_dead)
        JOB_DESC="tree + dead/alive crop predict"
        CONDA_ENV_NAME="${CONDA_ENV_NAME:-mypredict}"
        export DEEPFOREST_HPC_PREDICT_CSV="${DEEPFOREST_HPC_PREDICT_CSV:-${DEFAULT_HPC_ROOT}/TreeAB.csv}"
        export DEEPFOREST_HPC_ROOT_DIR="${DEEPFOREST_HPC_ROOT_DIR:-${DEFAULT_HPC_ROOT}}"
        export GDAL_ERROR_ON_LIBJPEG_WARNING="${GDAL_ERROR_ON_LIBJPEG_WARNING:-FALSE}"
        PYTEST_TARGET="tests/test_cluster_predict_crop_alive_dead.py"
        REQUIRED_FILES+=("${DEEPFOREST_HPC_PREDICT_CSV}")
        REQUIRED_DIRS+=("${DEEPFOREST_HPC_ROOT_DIR}")
        ;;
    predict)
        JOB_DESC="multi-node bird predict"
        CONDA_ENV_NAME="${CONDA_ENV_NAME:-mypredict}"
        LAUNCH_STYLE="pytest"
        export DEEPFOREST_HPC_PREDICT_CSV="${DEEPFOREST_HPC_PREDICT_CSV:-${DEFAULT_BIRD_ROOT}/test_split_patch_600.csv}"
        export DEEPFOREST_HPC_ROOT_DIR="${DEEPFOREST_HPC_ROOT_DIR:-${DEFAULT_BIRD_ROOT}}"
        export DEEPFOREST_HPC_PREDICT_MODEL_NAME="${DEEPFOREST_HPC_PREDICT_MODEL_NAME:-weecology/deepforest-bird}"
        export DEEPFOREST_HPC_NNODES="${DEEPFOREST_HPC_NNODES:-${SLURM_NNODES:-2}}"
        export DEEPFOREST_HPC_OUTPUT_DIR="${DEEPFOREST_HPC_OUTPUT_DIR:-${REPO_ROOT}/cluster_test_outputs}"
        mkdir -p "${DEEPFOREST_HPC_OUTPUT_DIR}"
        PYTEST_TARGET="tests/test_cluster_predict.py"
        REQUIRED_FILES+=("${DEEPFOREST_HPC_PREDICT_CSV}")
        REQUIRED_DIRS+=("${DEEPFOREST_HPC_ROOT_DIR}")
        ;;
    predict_tile)
        JOB_DESC="multi-node tiled predict"
        CONDA_ENV_NAME="${CONDA_ENV_NAME:-mypredict}"
        LAUNCH_STYLE="pytest"
        export DEEPFOREST_HPC_NNODES="${DEEPFOREST_HPC_NNODES:-${SLURM_NNODES:-2}}"
        export DEEPFOREST_HPC_OUTPUT_DIR="${DEEPFOREST_HPC_OUTPUT_DIR:-${REPO_ROOT}/cluster_tile_outputs}"
        export DEEPFOREST_HPC_TILE_DIR="${DEEPFOREST_HPC_TILE_DIR:-${DEFAULT_TILE_DIR}}"
        export DEEPFOREST_HPC_TILE_MODEL_NAME="${DEEPFOREST_HPC_TILE_MODEL_NAME:-weecology/everglades-bird-species-detector}"
        export DEEPFOREST_HPC_TILE_PATCH_SIZE="${DEEPFOREST_HPC_TILE_PATCH_SIZE:-1500}"
        export DEEPFOREST_HPC_TILE_PATCH_OVERLAP="${DEEPFOREST_HPC_TILE_PATCH_OVERLAP:-0}"
        export DEEPFOREST_HPC_TILE_IOU_THRESHOLD="${DEEPFOREST_HPC_TILE_IOU_THRESHOLD:-0.15}"
        export DEEPFOREST_HPC_TILE_DATALOADER_STRATEGY="${DEEPFOREST_HPC_TILE_DATALOADER_STRATEGY:-window}"
        mkdir -p "${DEEPFOREST_HPC_OUTPUT_DIR}"

        if [[ -z "${DEEPFOREST_HPC_TILE_PATH:-}" ]]; then
            shopt -s globstar nullglob nocaseglob
            tile_candidates=("${DEEPFOREST_HPC_TILE_DIR}"/**/*.tif "${DEEPFOREST_HPC_TILE_DIR}"/*.tif)
            shopt -u globstar nullglob nocaseglob
            if (( ${#tile_candidates[@]} == 0 )); then
                echo "No TIFF files found under: ${DEEPFOREST_HPC_TILE_DIR}"
                exit 1
            fi
            export DEEPFOREST_HPC_TILE_PATH="${tile_candidates[0]}"
        fi

        PYTEST_TARGET="tests/test_cluster_predict_tile.py"
        REQUIRED_FILES+=("${DEEPFOREST_HPC_TILE_PATH}")
        ;;
    *)
        echo "Unknown CASE: ${CASE}"
        echo "Known cases: validation_empty_rank, validation_uneven_nonempty,"
        echo "  predict_crop_alive_dead, predict, predict_tile"
        exit 1
        ;;
esac

cluster_activate_conda

echo "Running cluster case: ${CASE} (${JOB_DESC})"
echo "REPO_ROOT: ${REPO_ROOT}"
echo "PYTEST_TARGET: ${PYTEST_TARGET}"
echo "LAUNCH_STYLE: ${LAUNCH_STYLE}"
echo "GPUS_PER_NODE: ${DEEPFOREST_HPC_GPUS_PER_NODE}"
if [[ -n "${DEEPFOREST_HPC_VALIDATION_CSV:-}" ]]; then
    echo "VALIDATION_CSV: ${DEEPFOREST_HPC_VALIDATION_CSV}"
fi
if [[ -n "${DEEPFOREST_HPC_PREDICT_CSV:-}" ]]; then
    echo "PREDICT_CSV: ${DEEPFOREST_HPC_PREDICT_CSV}"
fi
if [[ -n "${DEEPFOREST_HPC_ROOT_DIR:-}" ]]; then
    echo "ROOT_DIR: ${DEEPFOREST_HPC_ROOT_DIR}"
fi
if [[ -n "${DEEPFOREST_HPC_TILE_PATH:-}" ]]; then
    echo "TILE_PATH: ${DEEPFOREST_HPC_TILE_PATH}"
fi
if [[ -n "${DEEPFOREST_HPC_OUTPUT_DIR:-}" ]]; then
    echo "OUTPUT_DIR: ${DEEPFOREST_HPC_OUTPUT_DIR}"
fi

for path in "${REQUIRED_FILES[@]}"; do
    cluster_require_file "${path}"
done
for path in "${REQUIRED_DIRS[@]}"; do
    cluster_require_dir "${path}"
done

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    echo "SLURM_JOB_ID is not set. Submit with sbatch or run inside an allocation."
    exit 1
fi

PYTEST_ARGS=(-o addopts="" -m cluster "${PYTEST_TARGET}" -s)

case "${LAUNCH_STYLE}" in
    srun_pytest)
        srun --ntasks-per-node="${DEEPFOREST_HPC_GPUS_PER_NODE}" \
            python -m pytest "${PYTEST_ARGS[@]}"
        ;;
    pytest)
        python -m pytest "${PYTEST_ARGS[@]}"
        ;;
    *)
        echo "Unknown LAUNCH_STYLE: ${LAUNCH_STYLE}"
        exit 1
        ;;
esac
