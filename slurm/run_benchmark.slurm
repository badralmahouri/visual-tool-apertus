#!/bin/bash
#SBATCH --job-name=trackc_bench
#SBATCH --account=infra01
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=460000
#SBATCH --time=1:30:00
#SBATCH --environment=verl_env
#SBATCH --partition=debug
#SBATCH --gpus-per-node=4
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# Track C / C2 — base Apertus (no-tool) on one or more benchmarks, sequentially.
# Usage: sbatch slurm/run_benchmark.slurm [bench ...]   (default: all 5)
#   bench in {cvbench, blink, mmvp, mmmu, pope}; optional checkpoint override via env CKPT=...
# Data must already be staged by data_prep/prepare_benchmarks.py (login node, base env).
# Sequential (one job slot — debug QOS limits parallel jobs); robust: a failing bench is
# logged and skipped, the rest still run.
set -uo pipefail
BENCHES=("$@"); [ ${#BENCHES[@]} -eq 0 ] && BENCHES=(cvbench blink mmvp mmmu pope)
CKPT="${CKPT:-}"
# Variant knobs (defaults reproduce the Base tools-off run -> Base results untouched):
#   CKPT=<hf ckpt>   TOOLS=off|on   OUT_ROOT=<dir>  (e.g. results/benchmarks_coldstart_tool)
TOOLS="${TOOLS:-off}"
OUT_ROOT="${OUT_ROOT:-results/benchmarks}"
echo "=== benchmarks: ${BENCHES[*]} | TOOLS=$TOOLS | OUT_ROOT=$OUT_ROOT | CKPT=${CKPT:-<config default>} @ $(date '+%H:%M:%S') ==="

source ~/miniconda3/etc/profile.d/conda.sh
conda activate verl
BASE="/users/$USER/capscratch/verl-vtool-rl"; cd "$BASE"
export PYTHONPATH="/users/$USER/Emu3.5/src:${BASE}:${PYTHONPATH:-}"
export VQ_MODEL_PATH="/capstor/store/cscs/swissai/infra01/MLLM/tokenizer/Emu3.5-VisionTokenizer"
export HF_HOME="${SCRATCH}/hf_home"; export TRANSFORMERS_CACHE="${HF_HOME}"; export PYTHONUNBUFFERED=1
rm -rf ~/.cache/torch_extensions/ 2>/dev/null || true

CKPT_ARG=""; [ -n "$CKPT" ] && CKPT_ARG="--checkpoint $CKPT"

run_one() {
  local BENCH="$1" MODE GROUP MAXNT
  case "$BENCH" in
    cvbench) MODE=mcq_letter; GROUP="task";     MAXNT=16 ;;
    blink)   MODE=mcq_letter; GROUP="subtask";  MAXNT=16 ;;
    mmvp)    MODE=pair;       GROUP="";         MAXNT=16 ;;
    mmmu)    MODE=auto;       GROUP="subject";  MAXNT=64 ;;
    pope)    MODE=binary_f1;  GROUP="category"; MAXNT=8  ;;
    *) echo "  ERROR: unknown bench $BENCH"; return 1 ;;
  esac
  # tools-on needs room to reason + emit a multi-token tool call; the per-bench MAXNT
  # (e.g. 16) is tuned for tools-off direct-letter extraction and truncates tool calls.
  [ "$TOOLS" = "on" ] && MAXNT="${TOOLS_MAXNT:-512}"
  local META="data_prep/$BENCH/metadata.jsonl" OUT="$OUT_ROOT/$BENCH"
  [ -f "$META" ] || { echo "  ERROR: $META missing"; return 1; }
  mkdir -p "$OUT"
  local LIM_ARG=""; [ -n "${LIMIT:-}" ] && LIM_ARG="--limit $LIMIT"
  echo ">>> $BENCH: run_eval (tools=$TOOLS, max_new_tokens=$MAXNT, limit=${LIMIT:-none}) @ $(date '+%H:%M:%S')"
  python3 inference/run_eval.py --metadata "$META" --bench "$BENCH" --tools "$TOOLS" \
      --config configs/apertus.yaml $CKPT_ARG --out-dir "$OUT" --max-new-tokens "$MAXNT" $LIM_ARG || return 1
  local GROUP_ARG=""; [ -n "$GROUP" ] && GROUP_ARG="--group-by $GROUP"
  echo ">>> $BENCH: score_eval (mode=$MODE group=$GROUP)"
  python3 evaluation/score_eval.py --predictions "$OUT/predictions.jsonl" --mode "$MODE" $GROUP_ARG || return 1
}

for B in "${BENCHES[@]}"; do
  if run_one "$B"; then echo "<<< $B OK"; else echo "<<< $B FAILED (continuing)"; fi
done
echo "=== all benchmarks done @ $(date '+%H:%M:%S') ==="
