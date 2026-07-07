#!/bin/bash
#SBATCH --job-name=eval_c
#SBATCH --account=infra01
#SBATCH --partition=normal
#SBATCH --reservation=SD-69241-apertus-1-5-0
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=720000
#SBATCH --time=02:00:00
#SBATCH --environment=verl_env
#SBATCH --gpus-per-node=4
#SBATCH --exclude=nid006076
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# Option C: evaluate a (merged HF) checkpoint on ONE benchmark through the verl SGLang
# agent-loop (val_only) = fast, batched, tools-on, identical inference to training.
# One benchmark per job -> the rollout dump aligns 1:1 (by row order) with the parquet,
# so the parser can attach bench/split/orig_res/gt from extra_info.
# Usage: sbatch slurm/eval_c.slurm <MODEL_HF_DIR> <VAL_PARQUET> <EXP_TAG> [TOOL_CONFIG]
set -euo pipefail
ulimit -n 65535
source ~/miniconda3/etc/profile.d/conda.sh
conda activate verl
BASE="/users/$USER/capscratch/verl-vtool-rl"; cd "$BASE"
EMU3_SRC="/users/$USER/Emu3.5/src"
export PYTHONPATH="${EMU3_SRC}:${BASE}:${PYTHONPATH:-}"
export HF_HOME="${SCRATCH}/hf_home"; export TRANSFORMERS_CACHE="${HF_HOME}"
export PYTHONUNBUFFERED=1; export HYDRA_FULL_ERROR=1; export WANDB_MODE="${WANDB_MODE:-offline}"

MODEL_PATH="$1"; VAL_PARQUET="$2"; EXP="$3"
TOOL_CONFIG="${4:-$BASE/configs/vtool_rl_tool_config.yaml}"
DUMP="$BASE/results/c_eval/$EXP"; mkdir -p "$DUMP"

echo "=== C-eval: EXP=$EXP @ $(date) ==="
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

echo "=== C-eval done @ $(date) ==="; ls -la "$DUMP"
