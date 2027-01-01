#!/usr/bin/env bash
# Thin Slurm wrapper: multi-node bird predict (CASE=predict).
# Logic lives in HPC/run_cluster_test.sh.
#
#SBATCH --job-name=deepforest-predict-test
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=2
#SBATCH --gpus-per-node=2
#SBATCH --cpus-per-task=4
#SBATCH --mem=80G
#SBATCH --time=05:30:00

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:?SLURM_SUBMIT_DIR not set}"
export CASE=predict

bash "${SLURM_SUBMIT_DIR}/HPC/run_cluster_test.sh"
