# Cluster Integration Tests

These tests run only on HiPerGator, from this checkout:

`/blue/ewhite/everglades/cluster_deepforest/DeepForest`

## Run everything

```bash
cd /blue/ewhite/everglades/cluster_deepforest/DeepForest
bash HPC/run_weekly_cluster_tests.sh
```

That submits all five cases on partition `hpg-b200` and account `ewhite`. Each job loads the `conda` module and activates the conda environment `mypredict`.

Set up Hugging Face before you run these cases. The jobs download model weights from the Hub. Follow [HuggingFace Authentication](../getting_started/install.md#huggingface-authentication-optional): run `huggingface-cli login` or set `HF_TOKEN`.

Results:

- Report: `HPC/reports/<YYYY-MM-DD>/summary.md`
- Job list: `HPC/reports/<YYYY-MM-DD>/jobs.txt`
- Logs in the repo root: `deepforest-*-<jobid>.out` and `.err`
- Pass line in each `.out`: `1 passed`

## Run one case

From the same directory. Small cases share `HPC/run_cluster_test.sbatch` (1 node, 2 GPUs). Set `CASE`:

```bash
cd /blue/ewhite/everglades/cluster_deepforest/DeepForest

# one of: validation_empty_rank, validation_uneven_nonempty, predict_crop_alive_dead
sbatch --partition=hpg-b200 --account=ewhite \
  --export=ALL,CASE=validation_empty_rank HPC/run_cluster_test.sbatch
```

The two multi-node cases have their own wrappers:

```bash
sbatch --partition=hpg-b200 --account=ewhite HPC/run_cluster_predict_test.sbatch
sbatch --partition=hpg-b200 --account=ewhite HPC/run_cluster_predict_tile_test.sbatch
```

`sbatch` prints a job id. Check it with `sacct -j <jobid> --format=JobID,State,ExitCode,Elapsed`, then read `deepforest-*-<jobid>.out` and `.err` in the repo root. A failure shows the pytest traceback in `.out` and the Lightning or NCCL messages in `.err`.

## Data

Tree fixtures (images + CSVs) live in `/blue/ewhite/everglades/cluster_deepforest/hpc_test_data`.

| Data | What it is | Used by |
|---|---|---|
| `treeA_blank.csv` | Tree photo `treeA.jpg` (4 boxes) plus empty `blank.jpg` | empty-rank validation |
| `treeABC_blank.csv` | Tree photos `treeA.jpg`, `treeB.jpg`, `treeC.jpg` (4 boxes each) plus `blank.jpg` | uneven nonempty validation |
| `TreeAB.csv` | Tree photos `treeA.jpg` and `treeB.jpg` (4 boxes each) | crop predict (tree detector + dead/alive crop model) |
| `test_split_patch_600.csv` | Bird patches (600×600 PNGs) under `/blue/ewhite/b.weinstein/bird_detector_retrain/zero_shot/avian_images_annotated/test_splits/patch_600` | bird CSV predict (`weecology/deepforest-bird`) |
| 6thBridge `.tif` | Everglades mosaic under `/blue/ewhite/everglades/projected_mosaics/2023/6thBridge` | tiled bird predict (`weecology/everglades-bird-species-detector`) |

## What each case checks

| Case | Data | Check |
|---|---|---|
| `validation_empty_rank` | `treeA_blank.csv` | 2-GPU validation finishes when one GPU gets only the blank frame |
| `validation_uneven_nonempty` | `treeABC_blank.csv` | validation finishes when GPUs keep 2 nonempty images vs 1 |
| `predict_crop_alive_dead` | `TreeAB.csv` | both tree images come back with a crop label, no duplicated rows |
| `predict` | bird patch CSV | multi-node `deepforest predict` writes a nonempty CSV |
| `predict_tile` | 6thBridge TIFF | multi-node `predict_tile` writes a nonempty CSV |
