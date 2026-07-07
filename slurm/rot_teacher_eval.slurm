#!/bin/bash
#SBATCH --job-name=rot_teacher
#SBATCH --account=infra01
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=460000
#SBATCH --time=1:30:00
#SBATCH --environment=verl_env
#SBATCH --partition=debug
#SBATCH --gpus-per-node=4
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# Rotation-robustness probe — Qwen3-VL-235B teacher, tools OFF.
# Serves the teacher via SGLang, waits for /health, then runs teacher_rotation_eval.py.
# Usage: sbatch slurm/rot_teacher_eval.slurm [META] [TAG]
set -euo pipefail
ARG_META="${1:-}"
ARG_TAG="${2:-teacher}"
ulimit -n 65535
echo "=== Job started $(date) on $(hostname) ==="

source /users/$USER/miniconda3/etc/profile.d/conda.sh
conda activate verl

PROJECT="/users/$USER/capscratch/verl-vtool-rl"
EMU3_SRC="/users/$USER/Emu3.5/src"
export PYTHONPATH="${PROJECT}:${EMU3_SRC}:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
export HF_HOME="${SCRATCH}/hf_home"
export TRANSFORMERS_CACHE="${HF_HOME}"
export SGL_DISABLE_TP_MEMORY_INBALANCE_CHECK=1
cd "$PROJECT"

STORE_TEACHER="/capstor/store/cscs/swissai/infra01/users/mikhaika/hf_models/models--Qwen--Qwen3-VL-235B-A22B-Instruct-FP8/snapshots/7fbcd8c9e2ad011808ed8a57d64c462605c3e381"
SCRATCH_TEACHER="/capstor/scratch/cscs/$USER/hf_models/Qwen3-VL-235B-A22B-Instruct-FP8"
if [ -f "$SCRATCH_TEACHER/model.safetensors.index.json" ] && \
   [ "$(ls "$SCRATCH_TEACHER"/model-*.safetensors 2>/dev/null | wc -l)" = "24" ]; then
    TEACHER="$SCRATCH_TEACHER"; echo "Using STAGED scratch teacher (fast load): $TEACHER"
else
    TEACHER="$STORE_TEACHER"; echo "Using STORE teacher (slow ~40min load): $TEACHER"
fi
TEACHER="${TEACHER_OVERRIDE:-$TEACHER}"
TP="${TP:-4}"
PORT=30000
MODEL_NAME="${MODEL_NAME:-qwen3-vl}"
OUT="experiments/rotation_robustness/runs/${ARG_TAG}"
META="${ARG_META:-experiments/rotation_robustness/dataset/metadata.jsonl}"

echo "=== Pre-flight ==="
[ -f "$TEACHER/config.json" ] && echo "  OK teacher config" || { echo "  FAIL teacher config"; exit 1; }
[ -f "$META" ] && echo "  OK metadata" || { echo "  FAIL metadata missing"; exit 1; }
python3 -c "import sglang, httpx; print('  sglang', sglang.__version__, 'httpx', httpx.__version__)"
nvidia-smi --list-gpus

echo "=== Launch SGLang server (model=$TEACHER tp=$TP) ==="
python3 -m sglang.launch_server \
    --model-path "$TEACHER" \
    --served-model-name "$MODEL_NAME" \
    --tp "$TP" \
    --context-length 8192 \
    --mem-fraction-static 0.85 \
    --trust-remote-code \
    --host 127.0.0.1 --port "$PORT" \
    > "logs/sglang_${SLURM_JOB_ID}.log" 2>&1 &
SERVER_PID=$!
echo "server pid=$SERVER_PID; logs -> logs/sglang_${SLURM_JOB_ID}.log"
cleanup() { echo "=== killing server $SERVER_PID ==="; kill "$SERVER_PID" 2>/dev/null || true; }
trap cleanup EXIT

echo "=== Wait for readiness (/health) ==="
READY=0
for i in $(seq 1 200); do   # up to ~66 min (200 x 20s)
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
        echo "  server process died; tail of log:"; tail -40 "logs/sglang_${SLURM_JOB_ID}.log"; exit 1
    fi
    code=$(curl -s -o /dev/null -w "%{http_code}" "http://127.0.0.1:${PORT}/health" || true)
    if [ "$code" = "200" ]; then READY=1; echo "  /health 200 after ~$((i*20))s"; break; fi
    if [ $((i % 15)) -eq 0 ]; then echo "  ...waiting (${i}x20s); last shard line:"; grep -a "Loading safetensors" "logs/sglang_${SLURM_JOB_ID}.log" | tail -1; fi
    sleep 20
done
[ "$READY" = "1" ] || { echo "  server not ready in time"; tail -40 "logs/sglang_${SLURM_JOB_ID}.log"; exit 1; }

echo "=== Sanity: text-only completion ==="
curl -s "http://127.0.0.1:${PORT}/v1/chat/completions" -H 'Content-Type: application/json' \
  -d "{\"model\":\"${MODEL_NAME}\",\"messages\":[{\"role\":\"user\",\"content\":\"Reply with the single word OK.\"}],\"max_tokens\":8}" \
  | python3 -c "import sys,json; print('  ->', json.load(sys.stdin)['choices'][0]['message']['content'])"

echo "=== Teacher rotation eval -> $OUT ==="
python3 experiments/rotation_robustness/teacher_rotation_eval.py \
    --metadata "$META" --server "http://127.0.0.1:${PORT}" --model "$MODEL_NAME" --out-dir "$OUT"

python3 evaluation/score_eval.py --predictions "$OUT/predictions.jsonl" \
    --mode mcq_letter --group-by angle

echo "=== Job done $(date) ==="
