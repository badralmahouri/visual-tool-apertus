#!/bin/bash
#SBATCH --job-name=teacher_pilot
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

set -euo pipefail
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

# Prefer the staged scratch copy (fast load); fall back to the slow store snapshot.
STORE_TEACHER="/capstor/store/cscs/swissai/infra01/users/mikhaika/hf_models/models--Qwen--Qwen3-VL-235B-A22B-Instruct-FP8/snapshots/7fbcd8c9e2ad011808ed8a57d64c462605c3e381"
SCRATCH_TEACHER="/capstor/scratch/cscs/$USER/hf_models/Qwen3-VL-235B-A22B-Instruct-FP8"
if [ -f "$SCRATCH_TEACHER/model.safetensors.index.json" ] && \
   [ "$(ls "$SCRATCH_TEACHER"/model-*.safetensors 2>/dev/null | wc -l)" = "24" ]; then
    TEACHER="$SCRATCH_TEACHER"; echo "Using STAGED scratch teacher (fast load): $TEACHER"
else
    TEACHER="$STORE_TEACHER"; echo "Using STORE teacher (slow ~40min load): $TEACHER"
fi
TEACHER="${TEACHER_OVERRIDE:-$TEACHER}"   # e.g. point at Qwen3-VL-8B for cheap dev iteration
TP="${TP:-4}"
PORT=30000
MODEL_NAME="${MODEL_NAME:-qwen3-vl}"
SMOKE_N="${SMOKE_N:-6}"
PILOT_N="${PILOT_N:-100}"
OUT="${OUT:-data_prep/coldstart_pilot}"
EXTRA="${EXTRA:-}"

echo "=== Pre-flight ==="
[ -f "$TEACHER/config.json" ] && echo "  OK teacher config" || { echo "  FAIL teacher config"; exit 1; }
python3 -c "import sglang, httpx; print('  sglang', sglang.__version__, 'httpx', httpx.__version__)"
python3 -c "import data_prep.teacher_tools" && echo "  OK teacher_tools import"
python3 data_prep/teacher_generate.py --selftest > /dev/null && echo "  OK selftest" || { echo "  FAIL selftest"; exit 1; }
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
# Loading the 237GB FP8 checkpoint from /capstor/store is I/O-bound (~60-90s/shard x 24
# + warmup), so first-token readiness is ~35-40 min. Budget ~66 min, well within debug 1:30.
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

echo "=== Smoke: SMOKE_N=$SMOKE_N -> data_prep/coldstart_smoke ==="
python3 data_prep/teacher_generate.py --n "$SMOKE_N" --out data_prep/coldstart_smoke \
    --server "http://127.0.0.1:${PORT}" --model "$MODEL_NAME" $EXTRA
python3 data_prep/make_contact_sheet.py --out data_prep/coldstart_smoke

echo "=== Smoke gate (gross-failure check before scaling to pilot) ==="
python3 - "$SMOKE_N" <<'PY'
import json, sys
n = int(sys.argv[1])
att = [json.loads(l) for l in open("data_prep/coldstart_smoke/attempts.jsonl")]
answered = sum(1 for a in att if a.get("final_letter"))
tool_exec = sum(1 for a in att if a.get("tools_invoked"))
malformed = sum(1 for a in att if "JSON error" in str(a.get("fail_reason")))
hinted = sum(1 for a in att if a.get("hints_present"))   # all CORE turns had a hint
correct = sum(1 for a in att if a.get("correct"))
print(f"  gate: attempts={len(att)} answered={answered} tool_exec={tool_exec} "
      f"malformed={malformed} hinted={hinted} correct={correct}")
ok = (answered >= n // 2 and tool_exec >= 1 and malformed <= max(1, n // 3)
      and hinted >= n // 2 and correct >= 1)
sys.exit(0 if ok else 7)
PY
echo "  smoke gate PASSED"

if [ "${SWEEP:-0}" = "1" ]; then
    echo "=== SWEEP: sat-tool=${N_SAT:-1000} gqa-tool=${N_GQA:-500} gqa-direct=${N_DIRECT:-1500} -> $OUT ==="
    python3 data_prep/teacher_generate.py --sweep \
        --n-sat-tool "${N_SAT:-1000}" --n-gqa-tool "${N_GQA:-500}" --n-gqa-direct "${N_DIRECT:-1500}" \
        ${REUSE:+--reuse-from "$REUSE"} ${RESUME:+--resume} --out "$OUT" \
        --server "http://127.0.0.1:${PORT}" --model "$MODEL_NAME" $EXTRA
elif [ "${PILOT_N:-0}" -gt 0 ]; then
    echo "=== Pilot: PILOT_N=$PILOT_N -> $OUT ==="
    python3 data_prep/teacher_generate.py --n "$PILOT_N" --out "$OUT" \
        --server "http://127.0.0.1:${PORT}" --model "$MODEL_NAME" $EXTRA
    python3 data_prep/make_contact_sheet.py --out "$OUT"
else
    echo "PILOT_N=0 -> smoke only (no pilot)"
fi

echo "=== Job done $(date) ==="
