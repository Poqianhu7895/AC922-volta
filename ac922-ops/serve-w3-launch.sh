#!/bin/bash
# W3 launch: ninfer-serve on $W3_PORT (default 8080) / GPU $W3_CUDA (default 0).
# Per-step extra flags via env W3_FLAGS. Auth -> .serve<PORT>.key (bench reads it).
# Usage: [W3_PORT=8090 W3_CUDA=1 W3_FLAGS="--spec mtp --draft-tokens 2"] ./serve-w3-launch.sh
set -x
PORT="${W3_PORT:-8080}"
CUDA="${W3_CUDA:-0}"
KEYFILE="/mnt/hp-ex900/volta/.serve${PORT}.key"
LOG="/mnt/hp-ex900/volta/serve${PORT}-w3-${W3_TAG:-x}.log"
ulimit -l unlimited
openssl rand -hex 16 > "$KEYFILE"
chmod 600 "$KEYFILE"
SERVE_AUTH="$(sed -n 1p "$KEYFILE")"
free -g > "/mnt/hp-ex900/volta/pre-serve-w3-${PORT}.txt"
cd /mnt/hp-ex900/volta/volta-revival-main
CUDA_VISIBLE_DEVICES="$CUDA" nohup /mnt/hp-ex900/volta/build/apps/ninfer-serve \
  /mnt/hp-ex900/volta/models/qwen4-35b-a3b-udq4xl.ninfer \
  --host 0.0.0.0 --port "$PORT" \
  --api-key "$SERVE_AUTH" \
  --partial-ram-residency --max-context "${W3_MAXCTX:-131072}" \
  --kv-dtype int8 \
  --model-id qwen4-35b-a3b-udq4xl \
  ${W3_FLAGS:-} \
  > "$LOG" 2>&1 &
echo "serve pid: $! port: $PORT cuda: $CUDA log: $LOG"