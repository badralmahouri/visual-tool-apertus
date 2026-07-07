#!/bin/bash
#SBATCH --job-name=mcqa_rl_smoke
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

# GRPO smoke for the Apertus visual-tool RL pipeline: a few steps from the BASE
# Apertus checkpoint on the 32-row pilot parquet, with all 3 tools + display_answers
# and the ReVPT +1/-1 reward. Proves the loop end-to-end before the full run.
# save_freq=-1 -> no checkpoint save (avoids the FSDP-save host-RAM -> Ray OOM).
# Build the pilot parquet first:
#   sbatch slurm/mcqa_rl_parse.slurm --limit 32 --n-val 8 --out-dir $PWD/data_prep/mcqa_rl/pilot
# Extra args pass straight through as hydra overrides.

set -euo pipefail
ulimit -n 65535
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
export HYDRA_FULL_ERROR=1
export WANDB_MODE="${WANDB_MODE:-offline}"
rm -rf ~/.cache/torch_extensions/ 2>/dev/null || true

BASE_MODEL_PATH="/capstor/store/cscs/swissai/infra01/MLLM/ablations/apertus-8b-img-SFT-32nodes-gbs512-mbs1-steps8030-img-text-seqlen8192-s2onlytxtloss/HF"
PILOT_DIR="$BASE/data_prep/mcqa_rl/pilot"
ROLLOUT_DIR="$BASE/slurm/mcqa_rollout_logs"
mkdir -p "$ROLLOUT_DIR"

echo "=== Pre-flight Checks ==="
ERROR_COUNT=0
check_path() { if [ -e "$2" ]; then echo "  OK: $1"; else echo "  FAIL: $1 ($2)"; ((ERROR_COUNT++)); fi; }
check_path "base model config" "$BASE_MODEL_PATH/config.json"
check_path "trainer yaml" "$BASE/configs/mcqa_rl_grpo.yaml"
check_path "tool config (vtool)" "$BASE/configs/vtool_rl_tool_config.yaml"
check_path "agent loop config" "$BASE/configs/apertus_agent_loop.yaml"
check_path "reward fn" "$BASE/rewards/cof_rl_reward.py"
check_path "custom dataset" "$BASE/data_prep/apertus_rl_dataset.py"
check_path "zoom tool" "$BASE/tools/image_zoom_in_emu_tool.py"
check_path "pilot train parquet" "$PILOT_DIR/train.parquet"
check_path "pilot val parquet" "$PILOT_DIR/val.parquet"
check_path "Emu3.5 vision_tokenizer" "$EMU3_SRC/vision_tokenizer/__init__.py"
python3 -c "import verl, sglang, transformers" 2>/dev/null \
    && echo "  OK: verl + sglang + transformers importable" \
    || { echo "  FAIL: verl/sglang/transformers not importable"; ((ERROR_COUNT++)); }
[ $ERROR_COUNT -gt 0 ] && { echo "ERROR: $ERROR_COUNT pre-flight checks failed."; exit 1; }

echo ""; echo "=== GPU Info ==="; nvidia-smi --list-gpus; echo ""

echo "=== Starting GRPO smoke (BASE model, pilot data, 2 steps + val_before_train) ==="
# Run from BASE so `python -m` does not put a bundled/outdated verl on sys.path[0].
python3 -m verl.trainer.main_ppo \
    --config-path="$BASE/configs" \
    --config-name=mcqa_rl_grpo \
    actor_rollout_ref.model.path="$BASE_MODEL_PATH" \
    data.train_files="$PILOT_DIR/train.parquet" \
    data.val_files="$PILOT_DIR/val.parquet" \
    data.train_batch_size=8 \
    actor_rollout_ref.actor.ppo_mini_batch_size=8 \
    trainer.save_freq=-1 \
    trainer.total_epochs=1 \
    trainer.total_training_steps=2 \
    trainer.val_before_train=false \
    trainer.experiment_name=apertus8b_grpo_mcqa_smoke \
    trainer.rollout_data_dir="$ROLLOUT_DIR" \
    trainer.default_local_dir="$BASE/checkpoints/mcqa_rl_smoke" \
    "$@"

echo ""
echo "=== Job ended at $(date '+%Y-%m-%d %H:%M:%S') ==="
