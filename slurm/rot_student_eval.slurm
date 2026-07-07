#!/bin/bash
#SBATCH --job-name=rot_student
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

# Rotation-robustness probe — base Apertus student, tools OFF.
# Usage: sbatch slurm/rot_student_eval.slurm [CKPT] [TAG] [META]
#   CKPT default = configs/apertus.yaml model.checkpoint (base img-SFT)
#   TAG  default = student_base   (-> runs/<TAG>/predictions.jsonl)
#   META default = experiments/rotation_robustness/dataset/metadata.jsonl
set -uo pipefail
CKPT="${1:-}"
TAG="${2:-student_base}"
META="${3:-experiments/rotation_robustness/dataset/metadata.jsonl}"

source ~/miniconda3/etc/profile.d/conda.sh
conda activate verl
BASE="/users/$USER/capscratch/verl-vtool-rl"; cd "$BASE"
export PYTHONPATH="/users/$USER/Emu3.5/src:${BASE}:${PYTHONPATH:-}"
export VQ_MODEL_PATH="/capstor/store/cscs/swissai/infra01/MLLM/tokenizer/Emu3.5-VisionTokenizer"
export HF_HOME="${SCRATCH}/hf_home"; export TRANSFORMERS_CACHE="${HF_HOME}"; export PYTHONUNBUFFERED=1
rm -rf ~/.cache/torch_extensions/ 2>/dev/null || true

OUT="experiments/rotation_robustness/runs/$TAG"
mkdir -p "$OUT"
CKPT_ARG=""; [ -n "$CKPT" ] && CKPT_ARG="--checkpoint $CKPT"
echo "=== rot student: TAG=$TAG META=$META CKPT=${CKPT:-<config default>} @ $(date) ==="

python3 inference/run_eval.py --metadata "$META" --bench rotexp --tools off \
    --config configs/apertus.yaml $CKPT_ARG --out-dir "$OUT" \
    --temperature 0 --max-new-tokens 32 --batch-size 16

python3 evaluation/score_eval.py --predictions "$OUT/predictions.jsonl" \
    --mode mcq_letter --group-by angle

echo "=== done $(date) ==="
