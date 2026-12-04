#!/usr/bin/env bash
set -euo pipefail
if [[ "$(uname -s)" != Linux || -z "${SLURM_JOB_ID:-}" ]]; then
  echo "Run inside an active Linux Slurm allocation." >&2
  exit 1
fi
repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
analysis_python="${ANALYSIS_PYTHON:-${repo_dir}/../conda_envs/mrx3_env/bin/python}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
"$analysis_python" -B "$repo_dir/pipeline.py" self-test
exec "$analysis_python" -B "$repo_dir/pipeline.py" run "$@"
