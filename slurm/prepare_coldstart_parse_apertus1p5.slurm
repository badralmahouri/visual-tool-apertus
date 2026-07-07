#!/bin/bash
#SBATCH --job-name=prepare_coldstart_parse_apertus1p5
#SBATCH --account=infra01
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=460000
#SBATCH --time=01:00:00
#SBATCH --environment=verl_env
#SBATCH --partition=debug
#SBATCH --gpus-per-node=1
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# Re-render the rich cold-start trajectories with the APERTUS-1.5 chat template.
# Same 1,494 teacher traces / same IDs / same images as the 8B render — only the
# text template differs (1.5 md5 cc6173ab vs 8B a1340e95). Tokenizer comes from
# configs/apertus1p5.yaml:model.checkpoint; vq_model (IBQ) is unchanged.
# Output -> data_prep/coldstart_rich_apertus1p5/ (does NOT touch the 8B coldstart_rich/).

set -euo pipefail
echo "=== Job started at $(date '+%Y-%m-%d %H:%M:%S') ==="

source /users/$USER/miniconda3/etc/profile.d/conda.sh
conda activate verl

BASE="/users/$USER/capscratch/verl-vtool-rl"
cd "$BASE"
EMU3_SRC="/users/$USER/Emu3.5/src"   # NOTE: NOT capscratch/Emu3.5
export PYTHONPATH="${EMU3_SRC}:${BASE}:${PYTHONPATH:-}"
export HF_HOME="${SCRATCH}/hf_home"
export TRANSFORMERS_CACHE="${HF_HOME}"
export PYTHONUNBUFFERED=1
rm -rf ~/.cache/torch_extensions/ 2>/dev/null || true

APERTUS_CHECKPOINT="/capstor/store/cscs/swissai/infra01/reasoning/models/Apertus-1p5-8B-sft-capfilter-linear-it8816"
VQ_MODEL_PATH="/capstor/store/cscs/swissai/infra01/MLLM/tokenizer/Emu3.5-VisionTokenizer"

echo "=== Pre-flight Checks ==="
ERROR_COUNT=0
check_path() { if [ -e "$2" ]; then echo "  OK: $1"; else echo "  FAIL: $1 ($2)"; ((ERROR_COUNT++)); fi; }
check_path "Apertus-1.5 tokenizer" "$APERTUS_CHECKPOINT/tokenizer_config.json"
check_path "VQ model" "$VQ_MODEL_PATH/model.ckpt"
check_path "Emu3.5 vision_tokenizer" "$EMU3_SRC/vision_tokenizer/__init__.py"
check_path "cold-start ids (rich)" "$BASE/data_prep/coldstart_rich/coldstart_ids.txt"
check_path "trajectories (rich)" "$BASE/data_prep/coldstart_sweep_rich/trajectories.jsonl"
check_path "images dir (rich)" "$BASE/data_prep/coldstart_sweep_rich/images"
check_path "apertus1p5 render config" "$BASE/configs/apertus1p5.yaml"
python3 -c "import einops" 2>/dev/null && echo "  OK: einops" || { echo "  FAIL: einops"; ((ERROR_COUNT++)); }
[ $ERROR_COUNT -gt 0 ] && { echo "ERROR: $ERROR_COUNT pre-flight checks failed."; exit 1; }

echo "=== GPU Info ==="; nvidia-smi --list-gpus; echo ""

echo "=== Starting Parse (1.5 template -> coldstart_rich_apertus1p5/) ==="
python3 data_prep/prepare_coldstart_parse.py \
    --config configs/apertus1p5.yaml \
    --out-dir data_prep/coldstart_rich_apertus1p5

echo "=== Job ended at $(date '+%Y-%m-%d %H:%M:%S') ==="
