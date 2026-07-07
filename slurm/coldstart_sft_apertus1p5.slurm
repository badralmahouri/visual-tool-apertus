#!/bin/bash
#SBATCH --job-name=coldstart_sft_apertus1p5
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

# Cold-start SFT (rich variant) on the APERTUS-1.5 base (portability appendix).
# Single node x 4 GPU: global batch 64 via grad-accum (=16). torchrun DIRECTLY
# (no nested srun) — a nested srun in a #SBATCH --environment step fails to load
# the Slingshot switch plugin (libjson-c.so.5 missing in-container).
# Data must be re-rendered with the 1.5 template first (coldstart_rich_apertus1p5/).

set -euo pipefail
echo "=== Job started at $(date '+%Y-%m-%d %H:%M:%S') ==="

source /users/$USER/miniconda3/etc/profile.d/conda.sh
conda activate verl

BASE="/users/$USER/capscratch/verl-vtool-rl"
cd "$BASE"
EMU3_SRC="/users/$USER/Emu3.5/src"   # NOTE: NOT capscratch/Emu3.5
export PYTHONPATH="${EMU3_SRC}:${BASE}:${PYTHONPATH:-}"
APERTUS_CHECKPOINT="/capstor/store/cscs/swissai/infra01/reasoning/models/Apertus-1p5-8B-sft-capfilter-linear-it8816"
export HF_HOME="${SCRATCH}/hf_home"
export TRANSFORMERS_CACHE="${HF_HOME}"
export PYTHONUNBUFFERED=1
export WANDB_MODE=offline
export WANDB_DIR="${SCRATCH}/wandb_coldstart_sft_apertus1p5"
mkdir -p "$WANDB_DIR"
rm -rf ~/.cache/torch_extensions/ 2>/dev/null || true

echo "=== Pre-flight Checks ==="
ERROR_COUNT=0
check_path() { if [ -e "$2" ]; then echo "  OK: $1"; else echo "  FAIL: $1 ($2)"; ((ERROR_COUNT++)); fi; }
check_path "Apertus-1.5 checkpoint" "$APERTUS_CHECKPOINT/config.json"
check_path "SFT train parquet (1.5)" "$BASE/data_prep/coldstart_rich_apertus1p5/train.parquet"
check_path "SFT val parquet (1.5)" "$BASE/data_prep/coldstart_rich_apertus1p5/val.parquet"
check_path "Custom dataset class" "$BASE/data_prep/cof_sft_dataset.py"
check_path "Freeze launcher" "$BASE/data_prep/train_coldstart_sft.py"
check_path "Hydra config (1.5)" "$BASE/configs/coldstart_sft_apertus1p5.yaml"
python3 -c "import verl, transformers" 2>/dev/null \
    && echo "  OK: verl + transformers importable" \
    || { echo "  FAIL: verl or transformers not importable"; ((ERROR_COUNT++)); }
[ $ERROR_COUNT -gt 0 ] && { echo "ERROR: $ERROR_COUNT pre-flight checks failed."; exit 1; }

echo ""; echo "=== GPU Info ==="; nvidia-smi -L; echo ""

echo "=== Starting Cold-start SFT on Apertus-1.5 (image-embed-row freeze; 4 epochs -> steps 22/44/66/88) ==="
torchrun --standalone --nnodes=1 --nproc-per-node="$SLURM_GPUS_ON_NODE" \
    -m data_prep.train_coldstart_sft \
    --config-path=$BASE/configs \
    --config-name=coldstart_sft_apertus1p5

echo ""
echo "=== Job ended at $(date '+%Y-%m-%d %H:%M:%S') ==="
