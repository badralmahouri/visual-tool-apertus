#!/bin/bash
# Stage the Qwen3-VL-235B-FP8 teacher from the slow /capstor/store (archive tier,
# ~150 MB/s -> ~40 min GPU-job load) to /capstor/scratch (high-throughput tier) ONCE,
# dereferencing the HF blob symlinks into a self-contained dir. Every later SGLang
# load then reads from scratch (fast), instead of re-paying the store penalty per job.
# Runs on the xfer partition (data-mover nodes) so no GPU node is wasted on a copy.
#SBATCH --job-name=stage_teacher
#SBATCH --account=infra01
#SBATCH --partition=xfer
#SBATCH --nodes=1
#SBATCH --time=2:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -euo pipefail

SRC="/capstor/store/cscs/swissai/infra01/users/mikhaika/hf_models/models--Qwen--Qwen3-VL-235B-A22B-Instruct-FP8/snapshots/7fbcd8c9e2ad011808ed8a57d64c462605c3e381"
DEST="/capstor/scratch/cscs/$USER/hf_models/Qwen3-VL-235B-A22B-Instruct-FP8"

echo "=== Stage start $(date) ==="
echo "SRC : $SRC"
echo "DEST: $DEST"
mkdir -p "$DEST"

# -aL: archive + dereference symlinks (turns blob symlinks into real files).
rsync -aL --info=progress2 "$SRC"/ "$DEST"/

echo "=== Verify ==="
N=$(ls "$DEST"/model-*.safetensors 2>/dev/null | wc -l)
echo "safetensors shards: $N (expect 24)"
[ -f "$DEST/model.safetensors.index.json" ] && echo "index: OK" || { echo "index: MISSING"; exit 1; }
[ -f "$DEST/config.json" ] && [ -f "$DEST/chat_template.json" ] && echo "config+chat_template: OK" || { echo "config/chat_template MISSING"; exit 1; }
[ "$N" = "24" ] || { echo "shard count != 24"; exit 1; }
du -sh "$DEST"
echo "=== Stage done $(date) ==="
