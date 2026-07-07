#!/bin/bash
#SBATCH --job-name=ckpt_merge
#SBATCH --account=infra01
#SBATCH --partition=normal
#SBATCH --reservation=SD-69241-apertus-1-5-0
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=300000
#SBATCH --time=00:30:00
#SBATCH --environment=verl_env
#SBATCH --gpus-per-node=1
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# Merge a verl FSDP-sharded RL checkpoint into a loadable HF model for eval.
# Usage: sbatch slurm/merge_ckpt.slurm <ACTOR_DIR> <TARGET_HF_DIR>
#   ACTOR_DIR = .../global_step_200/actor   (holds model_world_size_*.pt + huggingface/ config)
#   TARGET_HF_DIR = .../global_step_200/hf
set -euo pipefail
source ~/miniconda3/etc/profile.d/conda.sh
conda activate verl
cd /users/$USER/capscratch/verl-vtool-rl
export PYTHONPATH="/users/$USER/Emu3.5/src:$PWD:${PYTHONPATH:-}"
export HF_HOME="${SCRATCH}/hf_home"; export TRANSFORMERS_CACHE="${HF_HOME}"; export PYTHONUNBUFFERED=1

ACTOR_DIR="$1"; TARGET="$2"
echo "=== merge $ACTOR_DIR -> $TARGET @ $(date) ==="
python3 -m verl.model_merger merge --backend fsdp --local_dir "$ACTOR_DIR" --target_dir "$TARGET" --trust-remote-code
echo "=== merged. target contents: ==="; ls -la "$TARGET"
echo "  safetensors: $(ls "$TARGET"/*.safetensors 2>/dev/null | wc -l)"
echo "=== done @ $(date) ==="
