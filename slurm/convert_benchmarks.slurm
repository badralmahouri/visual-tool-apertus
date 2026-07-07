#!/bin/bash
#SBATCH --job-name=conv_bench
#SBATCH --account=infra01
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=200000
#SBATCH --time=01:00:00
#SBATCH --environment=verl_env
#SBATCH --gpus-per-node=1
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# Convert staged benchmarks -> verl-RL parquet (Option C). Args pass through to the script.
# Smoke:  sbatch slurm/convert_benchmarks.slurm --benches cvbench --limit 8
# Full:   sbatch slurm/convert_benchmarks.slurm --benches cvbench blink mmvp mmmu pope
set -euo pipefail
source ~/miniconda3/etc/profile.d/conda.sh
conda activate verl
BASE="/users/$USER/capscratch/verl-vtool-rl"; cd "$BASE"
export PYTHONPATH="/users/$USER/Emu3.5/src:$BASE:${PYTHONPATH:-}"
export HF_HOME="${SCRATCH}/hf_home"; export TRANSFORMERS_CACHE="${HF_HOME}"; export PYTHONUNBUFFERED=1
echo "=== convert start $(date) ==="
python3 data_prep/prepare_benchmarks_rl.py "$@"
echo "=== convert end $(date) ==="
