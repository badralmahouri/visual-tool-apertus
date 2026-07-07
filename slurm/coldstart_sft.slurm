#!/bin/bash
#SBATCH --job-name=coldstart_sft
#SBATCH --account=infra01
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=460000
#SBATCH --time=01:30:00
#SBATCH --environment=verl_env
#SBATCH --partition=debug
#SBATCH --gpus-per-node=4
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# Cold-start SFT (rich variant) for the Apertus visual-tool RL student.
# Single node x 4 GPU: global batch 64 is reached via grad-accum (=16), so no multi-node needed.
# Launches `-m data_prep.train_coldstart_sft` (adds the image-token embedding-row freeze).
# IMPORTANT: run torchrun DIRECTLY (no nested srun) — a nested srun inside a #SBATCH --environment
# container step fails to load the Slingshot switch plugin (libjson-c.so.5 missing in-container).

set -euo pipefail
echo "=== Job started at $(date '+%Y-%m-%d %H:%M:%S') ==="

source /users/$USER/miniconda3/etc/profile.d/conda.sh
conda activate verl

BASE="/users/$USER/capscratch/verl-vtool-rl"
cd "$BASE"
EMU3_SRC="/users/$USER/Emu3.5/src"   # NOTE: NOT capscratch/Emu3.5 (stale in apertus.yaml + other slurms)
export PYTHONPATH="${EMU3_SRC}:${BASE}:${PYTHONPATH:-}"
APERTUS_CHECKPOINT="/capstor/store/cscs/swissai/infra01/MLLM/ablations/apertus-8b-img-SFT-32nodes-gbs512-mbs1-steps8030-img-text-seqlen8192-s2onlytxtloss/HF"
export HF_HOME="${SCRATCH}/hf_home"
export TRANSFORMERS_CACHE="${HF_HOME}"
export PYTHONUNBUFFERED=1
# W&B offline: container has no API key and can't reach W&B (missing SSL_CERT_FILE).
# Offline keeps the loss/metric curves locally; sync later with `wandb sync` if desired.
export WANDB_MODE=offline
export WANDB_DIR="${SCRATCH}/wandb_coldstart_sft"
mkdir -p "$WANDB_DIR"
rm -rf ~/.cache/torch_extensions/ 2>/dev/null || true

echo "=== Pre-flight Checks ==="
ERROR_COUNT=0
check_path() { if [ -e "$2" ]; then echo "  OK: $1"; else echo "  FAIL: $1 ($2)"; ((ERROR_COUNT++)); fi; }
check_path "Apertus checkpoint" "$APERTUS_CHECKPOINT/config.json"
check_path "SFT train parquet" "$BASE/data_prep/coldstart_rich/train.parquet"
check_path "SFT val parquet" "$BASE/data_prep/coldstart_rich/val.parquet"
check_path "Custom dataset class" "$BASE/data_prep/cof_sft_dataset.py"
check_path "Freeze launcher" "$BASE/data_prep/train_coldstart_sft.py"
check_path "Hydra config" "$BASE/configs/coldstart_sft.yaml"
python3 -c "import verl, transformers" 2>/dev/null \
    && echo "  OK: verl + transformers importable" \
    || { echo "  FAIL: verl or transformers not importable"; ((ERROR_COUNT++)); }
[ $ERROR_COUNT -gt 0 ] && { echo "ERROR: $ERROR_COUNT pre-flight checks failed."; exit 1; }

echo ""; echo "=== GPU Info ==="; nvidia-smi -L; echo ""

echo "=== Starting Cold-start SFT (image-embed-row freeze; 2 epochs; save epoch-1 + epoch-2) ==="
torchrun --standalone --nnodes=1 --nproc-per-node="$SLURM_GPUS_ON_NODE" \
    -m data_prep.train_coldstart_sft \
    --config-path=$BASE/configs \
    --config-name=coldstart_sft

echo ""
echo "=== Job ended at $(date '+%Y-%m-%d %H:%M:%S') ==="
