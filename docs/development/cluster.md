# Cluster Distributed Runs

Run these from `/blue/ewhite/everglades/cluster_deepforest/DeepForest`. Launchers are in `HPC/`.

To run the cluster pytest suite and read the report, see [Cluster Integration Tests](cluster_tests.md).

## Train

Use `HPC/run_cluster_train.sbatch` for production training and smoke tests. The launcher script is `run_cluster_train.sh`.

### Production training (single GPU)

Defaults use `TRAIN_MODE=train` and `CONFIG_NAME=bird`. Submit from the repo root:

```bash
sbatch HPC/run_cluster_train.sbatch
```

Hydra overrides and resume:

```bash
export COMET_EXPERIMENT_NAME="exp_lr_0.0005"
sbatch HPC/run_cluster_train.sbatch train.lr=0.0005 train.epochs=80

RESUME_CKPT=/path/to/last.ckpt sbatch HPC/run_cluster_train.sbatch
```

Multi-GPU or multi-node training: set Slurm resources at submit time and pass matching Hydra settings if needed. The script infers `SCENARIO` from the allocation.

```bash
sbatch --nodes=2 --ntasks-per-node=2 --gpus-per-node=2 --cpus-per-task=8 --mem=128G --time=15:00:00 \
  HPC/run_cluster_train.sbatch \
  --strategy ddp devices=2 num_nodes=2
```

### Smoke tests

Smoke tests use bundled OSBS sample data (`TRAIN_MODE=smoke`, `CONFIG_NAME=smoke`, 1 epoch). Set `SCENARIO` and match `#SBATCH` resources:

```bash
# 1 GPU
TRAIN_MODE=smoke SCENARIO=1gpu sbatch --nodes=1 --ntasks-per-node=1 --gpus-per-node=1 \
  --cpus-per-task=8 --mem=32G --time=00:30:00 \
  HPC/run_cluster_train.sbatch

# Multi-GPU (one node)
TRAIN_MODE=smoke SCENARIO=multigpu GPUS_PER_NODE=2 sbatch --nodes=1 --ntasks-per-node=2 --gpus-per-node=2 \
  --cpus-per-task=8 --mem=64G --time=00:45:00 \
  HPC/run_cluster_train.sbatch

# Multi-node
TRAIN_MODE=smoke SCENARIO=multinode GPUS_PER_NODE=2 NNODES=2 sbatch --nodes=2 --ntasks-per-node=2 --gpus-per-node=2 \
  --cpus-per-task=8 --mem=64G --time=01:00:00 \
  HPC/run_cluster_train.sbatch
```

Optional: `export COMET_EXPERIMENT_NAME="my-smoke-run"` before `sbatch`. Disable Comet with `USE_COMET=0`.

Predict and predict-tile on this checkout are covered in [Cluster Integration Tests](cluster_tests.md). General DDP settings are in the [multi-GPU and multi-node guide](../user_guide/distributed.md).
