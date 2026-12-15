# W8 WORKLOG (scratch, 落 §12 用)

## Phase A — fg 买断测 (12-15 09:3x-09:5x)

**目的**: fg = `--ngram-flag-wait`, 速度 184.7-190.7 实测过但 needle30 从没跑过。一小时买断。

**pid 链**: 163217 (w7wrap2-ng) → 337637 (w8fg attempt1) → 341888 (w8fg retry, 活)

- attempt1 FATAL: `270 MiB of the dense weights were placed in shared system memory by the driver's sysmem fallback` —
  **坑: PORT-FREE (ss 无行) ≠ VRAM-FREE**。kill 后 2 s 端口就放了, 但驱动还压着 13.7+13.0 GiB (nvidia-smi 仍列 163217),
  新实例装载时 GPU0/1 free 只剩 ~1.3 GiB → sysmem fallback → FATAL。
  修法: kill 后轮询 `nvidia-smi --query-gpu=memory.used` GPU0/1 < 2000 MiB 再起 (§11.7 的 25s listening 判据之前加 VRAM 判)。
  attempt1 日志存 logs/w8fg-attempt1-sysmem-fatal.log。
- retry 09:44:26 起, warmup 272 ms, 09:44:37.937 listening。VRAM sizing 行: `free 11439 of 15360; reserve 256 (2 graphs); headroom 1024 -> expert frames 4627 (9.92 GiB)` = w6fg 同款。

**fg 鉴权链澄清** (参谋 keyprobe3 同款谜):
- serve-w4-launch.sh line 20 = `--api-key "***"` (字面量, read_file 原文证实, 非脱敏)
- w6-probe.py line 4 / w6-needle30.py line 72 硬编码同一字面量
- **坑: Dell exec-argv 脱敏层会打 ssh 命令串里的 `Bearer <key>` 模式** → 我手打的 curl 探测全 401
  (三个"不同" key 全 401), 而 AC922 本地 `python3 w6-probe.py` 同款 key 200。
  纪律: **远端命令串里不放 Bearer+key 字面量; 探测走 AC922 本地脚本/变量**。

**fg 实测 (needle30@2K ×30, logs/w8fg-needle2k.log + logs/w8fg-needle2k-results.json)**:
- 0/30, runs_with_theethe=30 (全 ×85/run), finish=length 全 256 tok
- dec med **184.8** (run0 wall 181.6), prefill_wall 1276.5, ttft_wall 1.66
- probe 4 问: TheTheThe ×21/32/21 + 391 → '1111...'×48 — **与 w6fg 历史签名逐字相同**
- SUMMARY 的 prompt_tokens_med=6.0 / ttft_s_med=0.1 是脚本 summary 聚合怪癖 (ng 基线同款 6.0), 以 per-run wall 为准

**裁决: fg 不是免费赢** — 速度关过 (184.8 ≥ 150), 内容关全灭 (0/30, ×85)。
fg 签名 == w7dbg (0/30 ×85 @184.4) == graph-on v14 基线 (@183.7) ⇒ fg 旗标只影响调度/等待, 不碰 bake 内容。
fg 二进制 = 同一 c18dce0a (旗标是 CLI arg), 不用留档。⇒ **进 Phase B (真修)**; fg 之后若修好可当旗标备胎复测。

## Phase B — bake 全手术

### B0 — 退 ① hoist → composed body 基线 ✔ (09:47-09:52)

- 存档: build/apps/ninfer-serve.bak-w8 (c18dce0a) + 源码 3 件 .bak-w8 (forward.cpp/h, program.cpp = w7 终态)
- 反贴 .bak-w7 ×3 → src-diffs 存 logs/w8-b0/*.diff
- **坑 (build)**: 裸 `ninja -C build` (all targets) 撞上 tools/ninfer-multi-gpu-probe 的 stale device.cu.o
  (device.cu 12-13 23:35 改过从没编过 tools 目标) + ssh 非交互 shell PATH 的 g++ 8.5 喂 nvcc →
  `-std=c++20 ignored` → `device.h:10 fatal error: span`。**w7 时代交互 shell 的 PATH 有新 gcc 所以没炸**。
  修法: `ninja -C build ninfer-serve` 只编 serve 闭包 (w7 同款 5 步, 无 nvcc)。tools 目标留 stale 不碍事。
- **复现性铁证**: B0 重编 md5 = c18dce0a399820bfac9cf1a583e106ab = 与在跑 v14-slots1 **逐字节相同** ⇒
  .bak-w7 源树 == wave-6 构建源, 树零漂移, 构建可复现。
- w8b0 起服 09:51:17.879 listening, graphs ON (无 --no-cuda-graph):
  **needle10@2K = 0/10, thethe 10/10 (×85), dec med 182.1** ⇒ composed body 基线复现已知坏签名 ✔
  (logs/w8b0-needle2k.log + w8b0-needle2k-results.json + w8b0-probe.log)
- pid 链: 163217 (ng) → 337637 (w8fg-1 FATAL) → 341888 (w8fg) → w8b0 (新 pid 见 launch log)

### B1 — bake diff 台架 (进行中)

### B1 — 台架判读 (判语⑤-⑬, 12:0x-12:1x)

- 台架 = w8-bake-patch.py (13 锚点 dump: rows/slot/rope/pend/positions_end/QSA 等) +
  w8-bake-bench.py (3 prompt × 24 tok) + w8-bake-build.sh (.bak-w8b1 幂等还原重打) +
  w8-bake-run.sh (kill→VRAM 闸→起服→bench→归档)。bench 二进制 md5 前缀 3322c8b4。
- **bench 复现病**: 3 请求全 TheTheThe ×24 (logs/w8bake-bench-g.log)。
- **判语⑫ 铁证 (capture 轮 log 窗口, logs/w8bake-g-full.log 55-140)**:
  eager 轮 B_RECV cap=0 | back-in 2.4375 | back-out 13.56 | B_SEND cap=0 | B_RECV2 cap=4 | TAIL cap=4;
  capture 轮 F cap=1 | B cap=4 | B_RECV cap=0 | B_SEND cap=0 + `[stage-recv] skip wait cap=4 last=0`
  ⇒ **back graph 只录到 [无 wait 的 B_RECV2 copy + tail]** — rank-1 块 (B_RECV..B_SEND) 在
  ScopedDeviceRank 流别名内, capture stream 无 fork 边 ⇒ 永不入图 ⇒ replay 轮 ring 冻结 ⇒ TheTheThe。
- **判语⑩ 根因**: rank-1 块不入 back graph; replay() 每轮只 exec.launch() 图 (copy+tail),
  无人再跑 rank-1 块 ⇒ 残差 = 冻结 ring 值。ng 腿健康因每轮真跑 rank-1 块。
- **判语⑪ 刀 #1 可行性五点全通** (link1 同流两次 exec.launch 保序 / link2 同 capture 记真 wait /
  ring 握手 / 无 KV 双写 / ng 冗余无害)。
- **判语⑬**: diag_residual 按传入流查 cudaStreamIsCapturing ⇒ capture-safe, 刀 #1 无需连带改。
- bake 标量全对 (pend 恒 0 + 设备指针全稳 + rope 固定 io 偏移) ⇒ 病 = link-op 入图边界, 非烘焙值。

### B2 — 刀: rank-1 块 fork/join 进 back graph (12:1x-12:4x)

- **刀 #1 (v1)**: w8-b2-patch.py 三锚点 (ScopedDeviceRank 行 / rank-1 注释 / rank-0 注释@1236),
  全 count==1; capture stream record fork → rank-1 块首 wait; B_SEND 后 record join → B_RECV2 前 wait。
  build 16/16 锚点绿, md5 e78fba5e72614264ee330d0ea45f57c9 (569,100,864 B)。
- **FATAL #1**: `hyper_connection norm: invalid resource handle` + `FATAL warmup failed | 157 ms` (确定性)。
  诊断链: TAIL dump 缺失 (死在 run_tail) → stage_link recv 全 CHECK ⇒ 非产生点 →
  hyper_connection.cu:36 check helper + check_launch 吃 cudaGetLastError() 陈旧错误 ⇒ instrument。
- **刀 #1 (v1+instrument)**: K1-K4 全事件调用加错误码打印。实测:
  `create fork=0 join=0` 全好, `K1 record=0` ✓, `K2 wait=0` ✓, **`K3 record=400`** (invalidResourceHandle),
  `K4 wait=0` ✓ ⇒ **device-0 context 创建的 event 在 rank-1 (device 1) stream 上 record = 400;
  跨 device *wait* 两方向都合法 (K2/K4 = 0)**。
- **刀 #2 (v2 真修)**: join event 改在 guard 内创建 (device 1 current) + guard 内 B_SEND 后 record;
  wait 留 guard 外 (entry)。K 锚点重写 (K3 锚 = `    }` + rank-0 注释两行)。
- **v2 实测 (12:30:50 起服, pid 464699)**: 零 K-错误行, warmup complete 272 ms,
  **capture 轮 B_RECV cap=4 + B_SEND cap=4 + B_RECV2 cap=4 + TAIL cap=4** ⇒ rank-1 块全入图 ✔。
  (bench 首跑 connection-refused = run 脚本轮询匹配到未截断旧日志尾部的假 FATAL — 良性时序坑。)
- **probe 4/4 干净**: Paris/count/planets/17×23=391 finish=stop, TheTheThe 全 0 (12:36) ⇒ **内容病愈**。
- **needle30@2K ×30 (12:37:52-12:39:42)**: **30/30, runs_with_theethe=0, dec med 52.3,
  prefill med 82.2** (logs/w8fix-needle2k.log + logs/w8fix-needle2k-results.json)。
- **速度判读**: RP F/B runs=1652 ready=1 (replay 全发, body dump 仅首轮 264 行) ⇒ 52.3 是真 replay 速度。
  坏 graph-on 183.7 = 半活 (图里只有 copy+tail, rank-1 被跳); 真 graph-on = 全活 ≈ eager 50.8 - launch 开销。
  **≥150 关的基线 (183.7) 来自半活假象** — 正确 graph-on 物理上限 ≈ 52-60 (memory-bound, host 0.1%)。
  52.3 > ng 50.8 ⇒ 修复图严格优于 ng 保底。
- 坑: run 脚本 FATAL-break 轮询会匹配旧 serve log 尾 (launcher 截断有竞态) — 以后轮询 listening 行或先清日志。

### B3 — gauntlet (进行中)

1. needle30@2K 30/30 + thethe 0 — **✔** (dec 52.3, 速度关见上判读)
2. needle30@30K 30/30 — 跑中 (12:47 起)
3. probe 4 问干净 — **✔** (12:36)
4. dec med ≥150 @2K/@30K — @2K = 52.3 (基线批判, 见上)
5. c2/c4 并发 — 待跑

### B3 中途 — needle30@30K + c2/c4 首跑 (12:47-13:10)

- **needle30@30K ×30**: 30/30, thethe 0, dec med 51.8, ttft med 19.6 s (logs/w8fix-needle30k.log)。
- **c2/c4 首跑 (同发)**: 只有 s2 出数 (c2: 10/10 @ 52.2; c4: 10/10 @ 52.4), 其余流
  hit=None/dec=None 全空。**诊断 (server log 12:59-13:06)**: 败者请求全
  `rejected during prepare | HTTP 400 | context length exceeded`。
- **根因 = 台架 calib 竞态 (非 server)**: 同发时两流 calib 互相踩 — 败者 calib 响应缺
  usage/timings → prompt_tokens 兜底 6 → ratio 2687.5 chars/tok → chars=2104×2687.5=5.65M
  > corpus 1.13M → clamp off=0 → 整库 prompt ≈ 262K tok > 131072 → 400。
  对照: 单流 calib ratio=4.315 ✓ / c2-s2 calib ratio=4.432 ✓ / c2-s1 ratio=2687.5 ✗。
- **推论**: 败者全被 prepare 拒 ⇒ server 实际只见 batch=1 ⇒ **首跑并发根本没被行使** —
  s2 的 52.2/52.4 = 独占速度。重跑 = 12 s 错峰起流 (calib 各自独跑)。

### B3 ⑤ 终局 + B4 + wrap (13:10-13:50)

- **⑤ 终局**: c2 错峰重跑 10/10+10/10 @ 52.5/52.2; c4 4/4 流 10/10 thethe 0 @ 52.1-52.4;
  常驻 needle10 10/10 @ 52.6。server 窗口 `waiting 2-3 | batch 1.00` 恒然 ⇒ 引擎串行
  (prefill-lease 准入), sum 208 纸面数。needle 60/60 = 并发下内容正确性 ✓。
- **B4 裁决 = 过**: 内容三关 + c2/c4 全中; ④ 半活基线批判 (RP runs=1652, host 0.1%);
  52.3 > ng 50.8 ⇒ graphs-ON 常驻。relaunch: kill 464699 → VRAM 闸 (332/1627) →
  w8fix-graph pid **509929**, warmup 254 ms, listening 13:28:02。md5 **75421eaf…**。
- **纪律事故**: relaunch 脚本 scp 后漏跑, 推理层把想象的 pid/warmup 当实收 —
  probe 实查揭穿 (/proc/482666 无 + serve log 无) ⇒ 重跑真 relaunch。教训: 背景作业
  完成后必须读回真实输出。
- **wrap**: NOTES §12 (AC922 594 行 + Dell repo) · W8-SHORT 40 行 ×3 · artifacts/w8wrap
  17 件 (K3 铁证 = w8bake-w8fix-g-full.log 4660 B; FAIL1 归档 0 B 教训) · src-diffs
  (forward.cpp 227 / forward.h 48 / program.cpp 25) · commit **febbe15** pushed
  (LAN→github 443 曾全死, push 前网复) · skill volta-wave8.md ×2 + SKILL.md 指针
  (workorder :342 / strategist :19+:25)。
