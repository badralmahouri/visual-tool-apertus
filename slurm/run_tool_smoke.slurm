#!/bin/bash
#SBATCH --job-name=trackc_toolsmoke
#SBATCH --account=infra01
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=240000
#SBATCH --time=0:30:00
#SBATCH --environment=verl_env
#SBATCH --partition=debug
#SBATCH --gpus-per-node=1
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# Phase 4 smoke: prove the tools-ON multi-turn loop plumbing (parser->execute->re-template).
# (1) --smoke injects a synthetic zoom call -> must show tools_called=[image_zoom_in_tool], a crop_coord.
# (2) plain run on the base ckpt -> expected ~0 tool calls (base isn't tool-trained), loop still terminates.
set -uo pipefail
source ~/miniconda3/etc/profile.d/conda.sh
conda activate verl
BASE="/users/$USER/capscratch/verl-vtool-rl"; cd "$BASE"
export PYTHONPATH="/users/$USER/Emu3.5/src:${BASE}:${PYTHONPATH:-}"
export VQ_MODEL_PATH="/capstor/store/cscs/swissai/infra01/MLLM/tokenizer/Emu3.5-VisionTokenizer"
export HF_HOME="${SCRATCH}/hf_home"; export TRANSFORMERS_CACHE="${HF_HOME}"; export PYTHONUNBUFFERED=1
rm -rf ~/.cache/torch_extensions/ 2>/dev/null || true

echo "=== (1) synthetic-injection smoke (proves tool path) ==="
python3 inference/tool_loop.py --smoke --metadata results/baseline_mcqa/holdout.jsonl \
    --config configs/apertus.yaml --tool-config configs/vtool_rl_tool_config.yaml \
    --out-dir results/_tool_smoke/inject --limit 4 || echo "INJECT SMOKE FAILED"

echo "=== (2) base ckpt, no injection (expect ~0 tool calls, loop still terminates) ==="
python3 inference/tool_loop.py --metadata results/baseline_mcqa/holdout.jsonl \
    --config configs/apertus.yaml --tool-config configs/vtool_rl_tool_config.yaml \
    --out-dir results/_tool_smoke/base --limit 4 || echo "BASE SMOKE FAILED"

echo "=== sample inject record ==="
head -1 results/_tool_smoke/inject/predictions.jsonl 2>/dev/null | python3 -c "import sys,json;r=json.loads(sys.stdin.readline());print({k:r[k] for k in ('id','tools_called','n_turns','crop_coords','pred_letter','correct')})" 2>/dev/null
echo "=== done @ $(date '+%H:%M:%S') ==="
