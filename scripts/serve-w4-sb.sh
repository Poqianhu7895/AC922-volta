#!/bin/bash
# serve-w4-sb.sh -- S-B S4 bench driver (AC922, W4 wave 5 / split-5).
# usage: serve-w4-sb.sh <a|b|c|nc>   (nc = no-spec bare control)
# Per config: stop serve (pkill -x: exact name, no ssh self-match) ->
# launch split 0,1 stage 20,20 ctx 131072 headroom 1024 + config flags ->
# wait listening (<=240s) -> smoke probe (w4-known.py) -> bench_w3 30k,121k x3.
set -u
D=/mnt/hp-ex900/volta
CFG="${1:-a}"
HEADROOM=1024
case "$CFG" in
  a)  EXTRA="--spec mtp --draft-tokens 2";;
  b)  EXTRA="--spec dflash2 --draft-model $D/dflash2-drafter --draft-tokens 7 --draft-min-p 0.5";;
  c)  EXTRA="--spec dflash2 --draft-model $D/dflash2-drafter --draft-tokens 7 --draft-min-p 0.5 --lm-head-draft";;
  nc) EXTRA="";;
  nc4) EXTRA="--max-concurrency 4"; HEADROOM=3072;;
  *)  echo "usage: $0 <a|b|c|nc|nc4>"; exit 2;;
esac
TAG="s4b-$CFG"
cd "$D" || exit 1

echo "=== [$TAG] stop ==="
pkill -x ninfer-serve 2>/dev/null && sleep 5 || echo "no serve running"

echo "=== [$TAG] launch ==="
W4_CTX=131072 ./serve-w4-launch.sh "$TAG" --vram-headroom-mib "$HEADROOM" --device-state-slots 1 $EXTRA

echo "=== [$TAG] wait ready (HTTP 200, <=300s) ==="
OK=0
for i in $(seq 1 60); do
  code=$(curl -s -o /dev/null -w "%{http_code}" -H "Authorization: Bearer ***" http://127.0.0.1:8080/v1/models 2>/dev/null)
  if [ "$code" = "200" ]; then OK=1; break; fi
  sleep 5
done
if [ "$OK" != "1" ]; then echo "[$TAG] NOT-READY after 300s (last code=$code)"; tail -20 "serve8080-w4-$TAG.log"; exit 1; fi
echo "[$TAG] ready after ~$((i*5))s"
sleep 2

echo "=== [$TAG] smoke probe ==="
python3 /tmp/w4-known.py 2>&1 | tail -8

echo "=== [$TAG] bench (degraded: 2k+8k x3, corrupted-content-tolerant) ==="
python3 /tmp/w4-conc-bench.py --server 8080 --streams 1 --tier 2k --max-tokens 128 --runs 3 --tag "$TAG-2k" --log "serve8080-w4-$TAG.log" 2>&1 | grep -E "SUMMARY|saved|calib"
python3 /tmp/w4-conc-bench.py --server 8080 --streams 1 --tier 8k --max-tokens 128 --runs 3 --tag "$TAG-8k" --log "serve8080-w4-$TAG.log" 2>&1 | grep -E "SUMMARY|saved|calib"
echo "=== [$TAG] DONE $(date '+%H:%M:%S') ==="