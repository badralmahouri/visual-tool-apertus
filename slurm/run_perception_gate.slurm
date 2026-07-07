#!/bin/bash
#SBATCH --job-name=trackc_gate
#SBATCH --account=infra01
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=460000
#SBATCH --time=0:30:00
#SBATCH --environment=verl_env
#SBATCH --partition=debug
#SBATCH --gpus-per-node=4
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# Track C image-perception gate for a CANDIDATE checkpoint (no-tool, held-out perception subset).
# Usage: sbatch slurm/run_perception_gate.slurm <checkpoint_dir> <tag>
# Compares against results/perception_gate/base_reference.json (create that once on the base run).
set -euo pipefail
CKPT="${1:?usage: sbatch run_perception_gate.slurm <checkpoint_dir> <tag>}"
TAG="${2:?provide a short tag for this checkpoint}"
echo "=== gate $TAG @ $(date '+%H:%M:%S') ==="

source ~/miniconda3/etc/profile.d/conda.sh
conda activate verl
BASE="/users/$USER/capscratch/verl-vtool-rl"; cd "$BASE"
export PYTHONPATH="/users/$USER/Emu3.5/src:${BASE}:${PYTHONPATH:-}"
export VQ_MODEL_PATH="/capstor/store/cscs/swissai/infra01/MLLM/tokenizer/Emu3.5-VisionTokenizer"
export HF_HOME="${SCRATCH}/hf_home"; export TRANSFORMERS_CACHE="${HF_HOME}"; export PYTHONUNBUFFERED=1
rm -rf ~/.cache/torch_extensions/ 2>/dev/null || true

[ -f results/baseline_mcqa/holdout.jsonl ] || { echo "ERROR: build holdout first"; exit 1; }
OUT="results/perception_gate/$TAG"
echo "=== run_eval on held-out 500 with candidate ckpt (no-tool) ==="
# max_new_tokens 64: a tool-trained ckpt may answer via display_answers([X]) under a no-tool
# prompt (needs >16 tok); extract_letter handles both. Non-tool base answers identically at 16/64,
# so comparison to the base reference (built at 16) stays fair.
python3 inference/run_eval.py --metadata results/baseline_mcqa/holdout.jsonl --tools off \
    --config configs/apertus.yaml --checkpoint "$CKPT" --out-dir "$OUT" --max-new-tokens 64

echo "=== perception gate vs base_reference ==="
python3 evaluation/perception_gate.py --predictions "$OUT/predictions.jsonl" \
    --base-ref results/perception_gate/base_reference.json --out "$OUT/gate_result.json"
echo "=== gate $TAG done @ $(date '+%H:%M:%S') ==="
