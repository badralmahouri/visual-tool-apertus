#!/bin/bash
# Persistent warm SGLang server for FAST iteration: load the 235B teacher ONCE, then
# watch a control dir and run data_prep/teacher_generate.py on demand against the warm
# server. This avoids the ~33-min reload per attempt while iterating the teacher prompt.
#
# Control protocol (driven from the login node):
#   <CTRL>/READY        — written by this job once /health is 200
#   <CTRL>/request      — write CLI args here to trigger a run; this job consumes it
#   <CTRL>/done         — written with the run id after each run completes
#   <CTRL>/run_<id>.log — stdout/stderr of run <id>
#   rm <CTRL>/keep_alive (or scancel) to stop the loop and free the node.
#SBATCH --job-name=teacher_serve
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

set -uo pipefail   # NOT -e: a failed iteration run must not kill the server loop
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
cd "$PROJECT"

STORE_TEACHER="/capstor/store/cscs/swissai/infra01/users/mikhaika/hf_models/models--Qwen--Qwen3-VL-235B-A22B-Instruct-FP8/snapshots/7fbcd8c9e2ad011808ed8a57d64c462605c3e381"
SCRATCH_TEACHER="/capstor/scratch/cscs/$USER/hf_models/Qwen3-VL-235B-A22B-Instruct-FP8"
if [ -f "$SCRATCH_TEACHER/model.safetensors.index.json" ]; then TEACHER="$SCRATCH_TEACHER"; else TEACHER="$STORE_TEACHER"; fi
PORT=30000
MODEL_NAME="qwen3-vl-235b"
CTRL="$PROJECT/data_prep/.serve_ctrl"
mkdir -p "$CTRL"
rm -f "$CTRL"/READY "$CTRL"/request "$CTRL"/done "$CTRL"/keep_alive

echo "=== Preflight: selftest (catch code errors before the load) ==="
python3 data_prep/teacher_generate.py --selftest || { echo "SELFTEST FAILED"; exit 1; }

echo "=== Launch SGLang (tp=4) from $TEACHER ==="
python3 -m sglang.launch_server \
    --model-path "$TEACHER" --served-model-name "$MODEL_NAME" \
    --tp 4 --context-length 8192 --mem-fraction-static 0.85 --trust-remote-code \
    --host 127.0.0.1 --port "$PORT" > "logs/sglang_${SLURM_JOB_ID}.log" 2>&1 &
SERVER_PID=$!
cleanup() { echo "=== killing server $SERVER_PID ==="; kill "$SERVER_PID" 2>/dev/null || true; rm -f "$CTRL"/READY "$CTRL"/keep_alive; }
trap cleanup EXIT

echo "=== Wait for /health (up to ~66 min) ==="
READY=0
for i in $(seq 1 200); do
    kill -0 "$SERVER_PID" 2>/dev/null || { echo "server died"; tail -40 "logs/sglang_${SLURM_JOB_ID}.log"; exit 1; }
    [ "$(curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:${PORT}/health || true)" = "200" ] && { READY=1; echo "ready after ~$((i*20))s"; break; }
    sleep 20
done
[ "$READY" = "1" ] || { echo "not ready in time"; exit 1; }

touch "$CTRL/keep_alive"; echo "$(date)" > "$CTRL/READY"
echo "=== SERVER READY. Drop CLI args into $CTRL/request to run; rm $CTRL/keep_alive to stop. ==="

RUN_ID=0
while [ -f "$CTRL/keep_alive" ]; do
    if [ -f "$CTRL/request" ]; then
        RUN_ID=$((RUN_ID + 1))
        ARGS="$(cat "$CTRL/request")"; rm -f "$CTRL/request" "$CTRL/done"
        echo "=== RUN $RUN_ID at $(date): $ARGS ==="
        python3 data_prep/teacher_generate.py $ARGS --server "http://127.0.0.1:${PORT}" --model "$MODEL_NAME" \
            > "$CTRL/run_${RUN_ID}.log" 2>&1 || echo "  run $RUN_ID exited non-zero (see log)"
        echo "$RUN_ID" > "$CTRL/done"
        echo "=== RUN $RUN_ID done at $(date) ==="
    fi
    sleep 5
done
echo "=== keep_alive removed; shutting down $(date) ==="
