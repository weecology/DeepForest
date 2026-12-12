#!/usr/bin/env bash
# Submit the DeepForest cluster pytest suite and start a dated report directory.
#
# These jobs run only from the HiPerGator checkout below.
#   bash /blue/ewhite/everglades/cluster_deepforest/DeepForest/HPC/run_weekly_cluster_tests.sh

set -euo pipefail

REPO_ROOT="/blue/ewhite/everglades/cluster_deepforest/DeepForest"
HPC_DIR="${REPO_ROOT}/HPC"
cd "${REPO_ROOT}"

PARTITION="${PARTITION:-hpg-b200}"
ACCOUNT="${ACCOUNT:-ewhite}"
REPORT_ROOT="${REPORT_ROOT:-${REPO_ROOT}/HPC/reports}"
MAIL_USER="${MAIL_USER:-}"
SKIP_HEAVY="${SKIP_HEAVY:-0}"
DATE_STAMP="$(date +%Y-%m-%d)"
REPORT_DIR="${REPORT_ROOT}/${DATE_STAMP}"
mkdir -p "${REPORT_DIR}"

SBATCH_EXTRA=()
if [[ -n "${PARTITION}" ]]; then
    SBATCH_EXTRA+=(--partition="${PARTITION}")
fi
if [[ -n "${ACCOUNT}" ]]; then
    SBATCH_EXTRA+=(--account="${ACCOUNT}")
fi
if [[ -n "${MAIL_USER}" ]]; then
    SBATCH_EXTRA+=(--mail-user="${MAIL_USER}" --mail-type=FAIL)
fi

submit_case() {
    local case_name="$1"
    local script="$2"
    local export_args="${3:-}"
    local output
    local job_id

    if [[ -n "${export_args}" ]]; then
        output="$(sbatch "${SBATCH_EXTRA[@]}" --export="${export_args}" "${script}")"
    else
        output="$(sbatch "${SBATCH_EXTRA[@]}" "${script}")"
    fi
    job_id="$(echo "${output}" | awk '{print $NF}')"
    echo "${case_name} ${job_id}" >> "${REPORT_DIR}/jobs.txt"
    echo "Submitted ${case_name}: ${output}"
}

: > "${REPORT_DIR}/jobs.txt"

submit_case validation_empty_rank \
    "${HPC_DIR}/run_cluster_test.sbatch" \
    "ALL,CASE=validation_empty_rank"

submit_case validation_uneven_nonempty \
    "${HPC_DIR}/run_cluster_test.sbatch" \
    "ALL,CASE=validation_uneven_nonempty"

submit_case predict_crop_alive_dead \
    "${HPC_DIR}/run_cluster_test.sbatch" \
    "ALL,CASE=predict_crop_alive_dead"

if [[ "${SKIP_HEAVY}" != "1" ]]; then
    submit_case predict \
        "${HPC_DIR}/run_cluster_predict_test.sbatch" \
        "ALL,CASE=predict"

    submit_case predict_tile \
        "${HPC_DIR}/run_cluster_predict_tile_test.sbatch" \
        "ALL,CASE=predict_tile"
fi

{
    echo "# Cluster test report (${DATE_STAMP})"
    echo
    echo "Submitted from \`${REPO_ROOT}\`."
    echo
    echo "| Case | Job ID | State | Notes |"
    echo "|---|---|---|---|"
    while read -r case_name job_id; do
        echo "| ${case_name} | ${job_id} | pending | fill after \`sacct -j ${job_id}\` |"
    done < "${REPORT_DIR}/jobs.txt"
    echo
    echo "## Next steps"
    echo
    echo "1. Wait for jobs to leave the queue: \`squeue -u \$USER\`"
    echo "2. For each job: \`sacct -j <jobid> --format=JobID,State,ExitCode,Elapsed\`"
    echo "3. Copy matching \`deepforest-*-<jobid>.{out,err}\` into this directory if useful."
    echo "4. Update the State column above (COMPLETED / FAILED) and note failures."
} > "${REPORT_DIR}/summary.md"

echo "Report stub: ${REPORT_DIR}/summary.md"
echo "Job list:    ${REPORT_DIR}/jobs.txt"
