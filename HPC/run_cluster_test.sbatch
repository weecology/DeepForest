#!/usr/bin/env bash
# Shared Slurm entry for small 2-GPU cluster pytest cases.
#
# Default resources fit validation + crop cases. Override CASE / resources:
#   sbatch --export=ALL,CASE=validation_empty_rank HPC/run_cluster_test.sbatch
#   sbatch --export=ALL,CASE=validation_uneven_nonempty HPC/run_cluster_test.sbatch
#   sbatch --export=ALL,CASE=predict_crop_alive_dead HPC/run_cluster_test.sbatch
#   sbatch --time=00:30:00 --partition=hpg-b200 --account=ewhite \
#     --export=ALL,CASE=predict_crop_alive_dead HPC/run_cluster_test.sbatch
#
# Heavier multi-node predict cases use the thin wrappers:
#   HPC/run_cluster_predict_test.sbatch
#   HPC/run_cluster_predict_tile_test.sbatch
#
#SBATCH --job-name=deepforest-cluster-test
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=2
#SBATCH --gpus-per-node=2
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:10:00

set -euo pipefail

# Slurm copies this .sbatch into the spool dir, so BASH_SOURCE is not the repo.
cd "${SLURM_SUBMIT_DIR:?SLURM_SUBMIT_DIR not set}"
CASE="${CASE:-validation_empty_rank}"
export CASE

bash "${SLURM_SUBMIT_DIR}/HPC/run_cluster_test.sh"
