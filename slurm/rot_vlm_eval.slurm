#!/bin/bash
#SBATCH --job-name=rot_vlm
#SBATCH --account=infra01
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=460000
#SBATCH --time=0:45:00
#SBATCH --environment=verl_env
#SBATCH --partition=debug
#SBATCH --gpus-per-node=4
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# Generic SGLang VLM rotation-robustness eval (tools OFF), option-rotated metadata.
# Usage: sbatch slurm/rot_vlm_eval.slurm <MODEL_PATH> <SERVED_NAME> <TAG> <META> [TP]
set -euo pipefail
MODEL_PATH="$1"; SERVED="$2"; TAG="$3"; META="$4"; TP="${5:-1}"
ulimit -n 65535
echo "=== rot_vlm $TAG ($MODEL_PATH tp=$TP) $(date) on $(hostname) ==="

source /users/$USER/miniconda3/etc/profile.d/conda.sh
conda activate verl
PROJECT="/users/$USER/capscratch/verl-vtool-rl"
export PYTHONPATH="${PROJECT}:/users/$USER/Emu3.5/src:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1 HF_HOME="${SCRATCH}/hf_home" TRANSFORMERS_CACHE="${SCRATCH}/hf_home"
export SGL_DISABLE_TP_MEMORY_INBALANCE_CHECK=1
cd "$PROJECT"
PORT=30000
OUT="experiments/rotation_robustness/runs/$TAG"
[ -f "$MODEL_PATH/config.json" ] || { echo "FAIL model config missing: $MODEL_PATH"; exit 1; }
[ -f "$META" ] || { echo "FAIL metadata missing: $META"; exit 1; }

python3 -m sglang.launch_server --model-path "$MODEL_PATH" --served-model-name "$SERVED" \
    --tp "$TP" --context-length 8192 --mem-fraction-static 0.85 --trust-remote-code \
    --host 127.0.0.1 --port "$PORT" > "logs/sglang_${SLURM_JOB_ID}.log" 2>&1 &
SPID=$!
cleanup(){ echo "=== kill server $SPID ==="; kill "$SPID" 2>/dev/null || true; }
trap cleanup EXIT
echo "server pid=$SPID -> logs/sglang_${SLURM_JOB_ID}.log"

READY=0
for i in $(seq 1 120); do   # up to ~40 min
    kill -0 "$SPID" 2>/dev/null || { echo "server died"; tail -40 "logs/sglang_${SLURM_JOB_ID}.log"; exit 1; }
    [ "$(curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:${PORT}/health || true)" = "200" ] && { READY=1; echo "/health 200 after ~$((i*20))s"; break; }
    sleep 20
done
[ "$READY" = "1" ] || { echo "not ready"; tail -40 "logs/sglang_${SLURM_JOB_ID}.log"; exit 1; }

echo "=== eval -> $OUT ==="
python3 experiments/rotation_robustness/teacher_rotation_eval.py \
    --metadata "$META" --server "http://127.0.0.1:${PORT}" --model "$SERVED" --out-dir "$OUT" --concurrency 16
echo "=== done $(date) ==="
