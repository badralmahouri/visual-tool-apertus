#!/bin/bash
#SBATCH --job-name=probe_coldstart_apertus1p5
#SBATCH --account=infra01
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=200000
#SBATCH --time=00:30:00
#SBATCH --environment=verl_env
#SBATCH --partition=debug
#SBATCH --gpus-per-node=1
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# Format probe: does each cold-start 1.5 epoch ckpt emit <|tools_prefix|>?
# Greedy + sampled decodes over held-out (val) prompts, per epoch ckpt.
# Reads pre-rendered `text` (image tokens baked in) -> no vq_model / GPU-light.

set -euo pipefail
echo "=== Job started at $(date '+%Y-%m-%d %H:%M:%S') ==="

source /users/$USER/miniconda3/etc/profile.d/conda.sh
conda activate verl

BASE="/users/$USER/capscratch/verl-vtool-rl"
cd "$BASE"
export HF_HOME="${SCRATCH}/hf_home"
export TRANSFORMERS_CACHE="${HF_HOME}"
export PYTHONUNBUFFERED=1

# NOTE: $SCRATCH resolves to /iopsstor inside the container; the probe script and
# the checkpoints both live on /capstor, so use absolute /capstor paths here.
PROBE="/capstor/scratch/cscs/badralmahouri/b_coldstart1p5_probe/probe_coldstart_1p5.py"
CKPT_ROOT="/capstor/scratch/cscs/badralmahouri/verl-vtool-rl/checkpoints/apertus1p5-coldstart-sft-rich"
PARQUET="$BASE/data_prep/coldstart_rich_apertus1p5/val.parquet"
OUT="/capstor/scratch/cscs/badralmahouri/b_coldstart1p5_probe/probe_results.json"

echo "=== GPU Info ==="; nvidia-smi -L; echo ""
echo "=== Probing $CKPT_ROOT ==="
python3 "$PROBE" \
    --ckpt-root "$CKPT_ROOT" \
    --parquet "$PARQUET" \
    --num-samples 8 --sampled 4 --max-new-tokens 256 \
    --out "$OUT"

echo "=== Job ended at $(date '+%Y-%m-%d %H:%M:%S') ==="
