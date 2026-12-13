#!/bin/bash
# W4 split-serve launcher (AC922). usage: serve-w4-launch.sh <LOGTAG> [extra flags...]
# env: W4_CTX (default 131072), W4_PORT (default 8080)
TAG="$1"; shift
PORT="${W4_PORT:-8080}"
CTX="${W4_CTX:-131072}"
D=/mnt/hp-ex900/volta
KEYFILE="$D/.serve${PORT}.key"
LOG="$D/serve${PORT}-w4-${TAG}.log"
ulimit -l unlimited
ss -tlnp | grep -q ":${PORT}[[:space:]]" && { echo "PORT-BUSY :${PORT}"; exit 1; }
openssl rand -hex 16 > "$KEYFILE"; chmod 600 "$KEYFILE"
free -g > "$D/pre-serve-w4-${TAG}-free.txt"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv > "$D/pre-serve-w4-${TAG}-gpu.txt"
cd "$D/volta-revival-main"
date +%s > "$D/serve${PORT}-w4.start"
nohup "$D/build/apps/ninfer-serve" \
  "$D/models/qwen4-35b-a3b-udq4xl.ninfer" \
  --host 0.0.0.0 --port "$PORT" \
  --api-key "***" \
  --devices 0,1 --stage-layers 20,20 \
  --max-context "$CTX" \
  --kv-dtype int8 \
  --model-id qwen4-35B-A3B-udq4xl \
  "$@" \
  > "$LOG" 2>&1 &
echo "serve pid: $! | log: $LOG | ctx: $CTX | extra: $*"
