#!/bin/bash
#SBATCH --job-name=mcqa_rl_parse
#SBATCH --account=infra01
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=460000
#SBATCH --time=01:30:00
#SBATCH --environment=verl_env
#SBATCH --partition=debug
#SBATCH --gpus-per-node=1
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# Parse the MCQ pool (full_pool.jsonl filtered to the rich RL ids) -> verl-RL parquet
# (train/val + metadata.jsonl + stats.json) for the visual-tool GRPO run.
# Extra args pass straight through, e.g.:
#   sbatch slurm/mcqa_rl_parse.slurm --limit 32 --n-val 8 --out-dir $PWD/data_prep/mcqa_rl/pilot
#   sbatch slurm/mcqa_rl_parse.slurm                       # full 17,561 -> data_prep/mcqa_rl/

set -euo pipefail
echo "=== Job started at $(date '+%Y-%m-%d %H:%M:%S') ==="

source /users/$USER/miniconda3/etc/profile.d/conda.sh
conda activate verl

BASE="/users/$USER/capscratch/verl-vtool-rl"
cd "$BASE"
EMU3_SRC="/users/$USER/Emu3.5/src"   # NOT capscratch/Emu3.5 (stale in apertus.yaml + older slurms)
export PYTHONPATH="${EMU3_SRC}:${BASE}:${PYTHONPATH:-}"
export HF_HOME="${SCRATCH}/hf_home"
export TRANSFORMERS_CACHE="${HF_HOME}"
export PYTHONUNBUFFERED=1
rm -rf ~/.cache/torch_extensions/ 2>/dev/null || true

APERTUS_CHECKPOINT="/capstor/store/cscs/swissai/infra01/MLLM/ablations/apertus-8b-img-SFT-32nodes-gbs512-mbs1-steps8030-img-text-seqlen8192-s2onlytxtloss/HF"
VQ_MODEL_PATH="/capstor/store/cscs/swissai/infra01/MLLM/tokenizer/Emu3.5-VisionTokenizer"

echo "=== Pre-flight Checks ==="
ERROR_COUNT=0
check_path() { if [ -e "$2" ]; then echo "  OK: $1"; else echo "  FAIL: $1 ($2)"; ((ERROR_COUNT++)); fi; }
check_path "Apertus tokenizer" "$APERTUS_CHECKPOINT/tokenizer_config.json"
check_path "VQ model" "$VQ_MODEL_PATH/model.ckpt"
check_path "Emu3.5 vision_tokenizer" "$EMU3_SRC/vision_tokenizer/__init__.py"
check_path "MCQ pool" "$BASE/data_prep/pool/full_pool.jsonl"
check_path "RL ids (rich)" "$BASE/data_prep/coldstart_rich/rl_ids.txt"
check_path "tool config (vtool)" "$BASE/configs/vtool_rl_tool_config.yaml"
check_path "apertus config" "$BASE/configs/apertus.yaml"
python3 -c "import einops" 2>/dev/null && echo "  OK: einops" || { echo "  FAIL: einops"; ((ERROR_COUNT++)); }
[ $ERROR_COUNT -gt 0 ] && { echo "ERROR: $ERROR_COUNT pre-flight checks failed."; exit 1; }

echo "=== GPU Info ==="; nvidia-smi --list-gpus; echo ""

echo "=== Starting Parse (args: $*) ==="
python3 data_prep/prepare_vtool_rl_parse.py "$@"

echo "=== Job ended at $(date '+%Y-%m-%d %H:%M:%S') ==="
