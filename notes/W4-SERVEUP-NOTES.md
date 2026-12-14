# W4-SERVEUP-NOTES -- Volta serve-up 2026-12-14: GPU0+GPU1 -> 8080 常驻
# 指令 (用户 12-14 09:0x): 「0.1上volta」= NC 裸配 v13g 摆 0、1 号卡 8080, 常驻服务。

## Serve (常驻中)
- pid 3526072 | 起 09:11:40 | engine ready 09:11:51 (total 10.9s) | listening 0.0.0.0:8080
- 二进制 /mnt/hp-ex900/volta/build/apps/ninfer-serve = v13g (569,100,064 B, 12-14 06:39)
- cmdline 摘要: ninfer-serve models/qwen4-35b-a3b-udq4xl.ninfer
    --host 0.0.0.0 --port 8080 --api-key *** --devices 0,1 --stage-layers 20,20
    --max-context 131072 --kv-dtype int8 --model-id qwen4-35B-A3B-udq4xl
    --vram-headroom-mib 1024 --device-state-slots 1
  = NC 裸配 (无 MTP 无 DFlash2; s4b-nc 赢家 2K 180.2 / 8K 178.0; nc4 的 3072 headroom 未带)
- 启动方式: cd /mnt/hp-ex900/volta && W4_CTX=131072 ./serve-w4-launch.sh serveup \
    --vram-headroom-mib 1024 --device-state-slots 1   (launcher 内部 nohup, 脱离 ssh)
- log: serve8080-w4-serveup.log | start ts: serve8080-w4.start (1797210700)
- VRAM: GPU0 14111 MiB / GPU1 14650 MiB; "VRAM free 1248 MiB after startup" (= s4b-nc 同值)
- KEY 坑: 生效 key = 字面 *** (在 serve cmdline 里); .serve8080.key 文件是
  launcher 遗留物 (每次启动被 openssl rand 重写, 拿文件值去敲 = 401)。
  keycheck: 权威值在 /proc/3526072/cmdline, 不进报告。

## 探针 (09:13-09:15)
- GET /v1/models: 200, id qwen4-35B-A3B-udq4xl, context 131072 ✓
- 「The capital of France is」max_tokens 64 temp 0 stream: 27p+64g,
  prefill 0.21s, decode 0.35s -> serve log 181.94 / 181.99 tok/s;
  客户端计时 184.3 tok/s (ttft 0.216s)。期望区间 170-180, 实际略高 = 正常。
- 内容: reasoning_content "The" 复读循环 = split 路径已知 corruption (预期内,
  v14 候选带第六波); 看速度不看内容。
- 探针脚本: /tmp/serveup-poll.py, /tmp/w4-probe-serveup.py (key 写死 ***)

## ComfyUI 让位 (8191/8192 拉回方法)
- 存档: /mnt/hp-ex900/volta/comfyui-w4-evac.txt (每 pid 全 cmdline + cwd)
- 09:09:57 按 PID 直 kill: 3479475 (8191) / 3479476 (8192), 皆裸 nohup ppid=1 无守护
- cwd: /mnt/sdb-ro/nvme-backup-2026-11-27/comfy/ComfyUI
- 拉回: cd <cwd> && nohup <evac 文件里的全 args> > log 2>&1 &
  注意: llama-ac922-comfy-8191.service 存在但当天 INACTIVE (h3flex card2 lane),
  别 systemctl start 它, 照 evac 文件手工拉。
- 不自动拉回 (用户要 0、1 给 Volta)。若守护复活抢显存: 记本文件+报告, 不硬 fight。

## GPU0/1 预存显存 (别 fight)
- kill comfy 后残留 332/1627 MiB = Strata 8081 母进程 pid 1945072 (uptime 1d11h)
  持有的 context; s4b-nc 赢家 bench 启动时快照 (pre-serve-w4-s4b-nc-gpu.txt)
  就是 333/1627 -- 同态, 属预期, 非泄漏。
- GPU2-5 Strata 8081 全程未碰未重启 (8081 listener pid 1945072, workers 1945117/1945136)。

## 重启/幂等
- 重启 = 上面同一条 launcher 命令; launcher 自带 PORT-BUSY 守门 (8080 有 listener 即拒起)。
- 停: kill 3526072 (或 pkill -x ninfer-serve)。
