#!/bin/bash
#SBATCH --job-name=eval_c_debug
#SBATCH --account=infra01
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=460000
#SBATCH --time=01:30:00
#SBATCH --environment=verl_env
#SBATCH --gpus-per-node=4
#SBATCH --exclude=nid006076
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# Debug-partition twin of eval_c.slurm (same body; partition=debug, no reservation, 1:30 cap).
# Option C: evaluate a (merged HF) checkpoint on ONE benchmark OR a hydra list of benchmarks
# through the verl SGLang agent-loop (val_only) = fast, batched, tools-on, identical inference
# to training. The rollout dump aligns by row order with the parquet(s) (val_files order), so the
# parser attaches bench/split/orig_res/gt from extra_info.
# Usage: sbatch slurm/eval_c_debug.slurm <MODEL_HF_DIR> <VAL_PARQUET> <EXP_TAG> [TOOL_CONFIG]
set -euo pipefail
ulimit -n 65535
source ~/miniconda3/etc/profile.d/conda.sh
conda activate verl
BASE="/users/$USER/capscratch/verl-vtool-rl"; cd "$BASE"
EMU3_SRC="/users/$USER/Emu3.5/src"
export PYTHONPATH="${EMU3_SRC}:${BASE}:${PYTHONPATH:-}"
export HF_HOME="${SCRATCH}/hf_home"; export TRANSFORMERS_CACHE="${HF_HOME}"
export PYTHONUNBUFFERED=1; export HYDRA_FULL_ERROR=1; export WANDB_MODE="${WANDB_MODE:-offline}"
# Apertus-1.5 (longer-ctx RoPE + larger vocab) leaves one GPU ~89% free at SGLang init,
# just under SGLang's 90%-balance heuristic -> downgrade that check to a warning. Safe here:
# rollout gpu_memory_utilization=0.35 << free headroom, so no real OOM risk. Eval semantics unchanged.
export SGL_DISABLE_TP_MEMORY_INBALANCE_CHECK=1

MODEL_PATH="$1"; VAL_PARQUET="$2"; EXP="$3"
TOOL_CONFIG="${4:-$BASE/configs/vtool_rl_tool_config.yaml}"
DUMP="$BASE/results/c_eval/$EXP"; mkdir -p "$DUMP"

echo "=== C-eval (debug): EXP=$EXP @ $(date) ==="
echo "  model=$MODEL_PATH"; echo "  val=$VAL_PARQUET"; echo "  tools=$TOOL_CONFIG"
[ -f "$MODEL_PATH/config.json" ] || { echo "FAIL: model missing"; exit 1; }
# VAL_PARQUET may be a single path OR a hydra list "[p1,p2,...]" -> only file-check the single case.
case "$VAL_PARQUET" in
  \[*\]) echo "val: hydra list (multi-benchmark)" ;;
  *) [ -f "$VAL_PARQUET" ] || { echo "FAIL: val parquet missing ($VAL_PARQUET)"; exit 1; } ;;
esac

python3 -m verl.trainer.main_ppo \
    --config-path="$BASE/configs" --config-name=mcqa_rl_grpo \
    trainer.val_only=true \
    actor_rollout_ref.model.path="$MODEL_PATH" \
    data.train_files="$BASE/data_prep/mcqa_rl/val.parquet" \
    data.val_files="$VAL_PARQUET" \
    actor_rollout_ref.rollout.multi_turn.tool_config_path="$TOOL_CONFIG" \
    trainer.save_freq=-1 \
    trainer.experiment_name="eval_$EXP" \
    trainer.validation_data_dir="$DUMP" \
    "${@:5}"

echo "=== C-eval (debug) done @ $(date) ==="; ls -la "$DUMP"
