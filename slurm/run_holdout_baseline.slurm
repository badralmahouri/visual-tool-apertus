#!/bin/bash
#SBATCH --job-name=trackc_holdout
#SBATCH --account=infra01
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=460000
#SBATCH --time=1:00:00
#SBATCH --environment=verl_env
#SBATCH --partition=debug
#SBATCH --gpus-per-node=4
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# Track C / C1 — base Apertus (no-tool) on the frozen held-out 500.
# Order: build_holdout (cpu) -> limit-8 SMOKE (fail-fast) -> full 500 -> score.
set -euo pipefail
echo "=== Job started at $(date '+%Y-%m-%d %H:%M:%S') ==="

source ~/miniconda3/etc/profile.d/conda.sh
conda activate verl

BASE="/users/$USER/capscratch/verl-vtool-rl"
cd "$BASE"
EMU3_SRC="/users/$USER/Emu3.5/src"          # NOTE: NOT capscratch/Emu3.5 (that path is missing)
export PYTHONPATH="${EMU3_SRC}:${BASE}:${PYTHONPATH:-}"
export VQ_MODEL_PATH="/capstor/store/cscs/swissai/infra01/MLLM/tokenizer/Emu3.5-VisionTokenizer"
export HF_HOME="${SCRATCH}/hf_home"
export TRANSFORMERS_CACHE="${HF_HOME}"
export PYTHONUNBUFFERED=1
rm -rf ~/.cache/torch_extensions/ 2>/dev/null || true

APERTUS_CHECKPOINT="/capstor/store/cscs/swissai/infra01/MLLM/ablations/apertus-8b-img-SFT-32nodes-gbs512-mbs1-steps8030-img-text-seqlen8192-s2onlytxtloss/HF"

echo "=== Pre-flight ==="
ERR=0
chk() { [ -e "$2" ] && echo "  OK: $1" || { echo "  FAIL: $1 ($2)"; ERR=$((ERR+1)); }; }
chk "Apertus checkpoint" "$APERTUS_CHECKPOINT/config.json"
chk "VQ model" "$VQ_MODEL_PATH/model.ckpt"
chk "Emu3.5 vision_tokenizer" "$EMU3_SRC/vision_tokenizer/__init__.py"
python3 -c "import einops" 2>/dev/null && echo "  OK: einops" || { echo "  FAIL: einops"; ERR=$((ERR+1)); }
[ $ERR -eq 0 ] || { echo "ERROR: $ERR pre-flight failures"; exit 1; }

echo "=== Build held-out 500 (idempotent) ==="
python3 data_prep/build_holdout.py
chk "holdout.jsonl" "$BASE/results/baseline_mcqa/holdout.jsonl" || exit 1

echo "=== SMOKE: run_eval --limit 8 (fail-fast) ==="
python3 inference/run_eval.py --metadata results/baseline_mcqa/holdout.jsonl \
    --config configs/apertus.yaml --tools off --out-dir results/baseline_mcqa/_smoke --limit 8

echo "=== DETERMINISM check (second limit-8, greedy) ==="
python3 inference/run_eval.py --metadata results/baseline_mcqa/holdout.jsonl \
    --config configs/apertus.yaml --tools off --out-dir results/baseline_mcqa/_smoke2 --limit 8
if diff <(sort results/baseline_mcqa/_smoke/predictions.jsonl) \
        <(sort results/baseline_mcqa/_smoke2/predictions.jsonl) >/dev/null; then
    echo "  DETERMINISM OK (byte-identical)"
else
    echo "  WARN: determinism diff (possible GPU greedy nondeterminism)"
fi

echo "=== FULL: run_eval on the 500 (base, greedy) ==="
python3 inference/run_eval.py --metadata results/baseline_mcqa/holdout.jsonl \
    --config configs/apertus.yaml --tools off --out-dir results/baseline_mcqa

echo "=== SCORE: mcq_letter, grouped by source + frac_bin ==="
python3 evaluation/score_eval.py --predictions results/baseline_mcqa/predictions.jsonl \
    --mode mcq_letter --group-by source,frac_bin

echo "=== Job ended at $(date '+%Y-%m-%d %H:%M:%S') ==="
