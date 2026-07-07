#!/bin/bash
#SBATCH --job-name=mcqa_rl_full
#SBATCH --account=infra01
#SBATCH --partition=normal
#SBATCH --reservation=SD-69241-apertus-1-5-0
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=720000
#SBATCH --time=12:00:00
#SBATCH --environment=verl_env
#SBATCH --gpus-per-node=4
#SBATCH --exclude=nid006076
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# Real (non-smoke) GRPO run for the Apertus visual-tool RL baseline matrix.
# Reusable across variants via env vars (override with sbatch --export):
#   MODEL_PATH  - start checkpoint (Full=cold-start ckpt; R1-Zero/Vanilla=BASE)
#   TOOL_CONFIG - tool config (Full/R1-Zero=all 4 tools; Vanilla=display_answers only)
#   EXP_NAME    - W&B experiment name; also drives ckpt + rollout-dump dirs
#   STEPS       - total GRPO steps (ReVPT-aligned default = 200)
# Full data (16,561 train / 1,000 val), batch 64, n=6, lr 1e-6, KL 1e-3, clip 0.2
# are config defaults (configs/mcqa_rl_grpo.yaml). save_freq=50 + resume_mode=auto so a
# 12h wall can't lose progress; --mem=0 (870GB node) gives FSDP-save headroom.

set -euo pipefail
ulimit -n 65535
echo "=== Job started at $(date '+%Y-%m-%d %H:%M:%S') ==="

source /users/$USER/miniconda3/etc/profile.d/conda.sh
conda activate verl

BASE="/users/$USER/capscratch/verl-vtool-rl"
cd "$BASE"
EMU3_SRC="/users/$USER/Emu3.5/src"
export PYTHONPATH="${EMU3_SRC}:${BASE}:${PYTHONPATH:-}"
export HF_HOME="${SCRATCH}/hf_home"
export TRANSFORMERS_CACHE="${HF_HOME}"
export PYTHONUNBUFFERED=1
export HYDRA_FULL_ERROR=1
export WANDB_MODE="${WANDB_MODE:-offline}"
rm -rf ~/.cache/torch_extensions/ 2>/dev/null || true

# --- Variant parameters (Full defaults; override via sbatch --export for the matrix) ---
MODEL_PATH="${MODEL_PATH:-$BASE/checkpoints/apertus8b-coldstart-sft-rich-lr1.1e-4/global_step_44/huggingface}"
TOOL_CONFIG="${TOOL_CONFIG:-$BASE/configs/vtool_rl_tool_config.yaml}"
EXP_NAME="${EXP_NAME:-apertus8b_grpo_full_v1}"
STEPS="${STEPS:-200}"
LOCAL_DIR="$BASE/checkpoints/$EXP_NAME"
ROLLOUT_DIR="$BASE/slurm/rl_rollouts/$EXP_NAME"
mkdir -p "$ROLLOUT_DIR"

echo "=== Variant: EXP=$EXP_NAME STEPS=$STEPS ==="
echo "    MODEL_PATH=$MODEL_PATH"
echo "    TOOL_CONFIG=$TOOL_CONFIG"
[ -e "$MODEL_PATH/config.json" ] || { echo "FAIL: model.path missing ($MODEL_PATH)"; exit 1; }
[ -e "$TOOL_CONFIG" ] || { echo "FAIL: tool config missing ($TOOL_CONFIG)"; exit 1; }
nvidia-smi --list-gpus

python3 -m verl.trainer.main_ppo \
    --config-path="$BASE/configs" \
    --config-name=mcqa_rl_grpo \
    actor_rollout_ref.model.path="$MODEL_PATH" \
    actor_rollout_ref.rollout.multi_turn.tool_config_path="$TOOL_CONFIG" \
    trainer.total_training_steps="$STEPS" \
    trainer.total_epochs=5 \
    trainer.save_freq=50 \
    trainer.test_freq=50 \
    trainer.resume_mode=auto \
    trainer.max_actor_ckpt_to_keep=2 \
    trainer.val_before_train=true \
    trainer.experiment_name="$EXP_NAME" \
    trainer.default_local_dir="$LOCAL_DIR" \
    trainer.rollout_data_dir="$ROLLOUT_DIR" \
    "$@"

echo "=== Job ended at $(date '+%Y-%m-%d %H:%M:%S') ==="
