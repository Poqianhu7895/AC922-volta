#!/bin/bash
# Launch ninfer-serve on 8080 / GPU0 (partial-ram-residency)
set -x
ulimit -l unlimited
ulimit -l
openssl rand -hex 16 > /mnt/hp-ex900/volta/.serve8080.key
chmod 600 /mnt/hp-ex900/volta/.serve8080.key
read KEY < /mnt/hp-ex900/volta/.serve8080.key
ss -tlnp | grep :8080 && { echo PORT-BUSY; exit 1; } || echo PORT-FREE
free -g > /mnt/hp-ex900/volta/pre-serve-free.txt
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv -i 0 > /mnt/hp-ex900/volta/pre-serve-gpu.txt
if [ -d /proc/1961145 ]; then
  { readlink /proc/1961145/cwd; tr "\0" " " < /proc/1961145/cmdline; echo; } > /mnt/hp-ex900/volta/comfyui8192-restore.txt
fi
cat /mnt/hp-ex900/volta/comfyui8192-restore.txt 2>/dev/null
cd /mnt/hp-ex900/volta/volta-revival-main
date +%s > /mnt/hp-ex900/volta/serve8080.start
CUDA_VISIBLE_DEVICES=0 nohup /mnt/hp-ex900/volta/build/apps/ninfer-serve \
  /mnt/hp-ex900/volta/models/qwen4-35b-a3b-udq4xl.ninfer \
  --host 0.0.0.0 --port 8080 \
  --api-key "***" \
  --partial-ram-residency --max-context 131072 \
  --kv-dtype int8 \
  --model-id qwen4-35b-a3b-udq4xl \
  > /mnt/hp-ex900/volta/serve8080.log 2>&1 &
echo "serve pid: $!"