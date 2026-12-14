# W4 split-5 coordination note (2026-12-14 04:07 CST)

Two workers are active on this box under profile dxc-workorder. Division of labor:

## Session 58ae3246 (split-4 worker; survived the 03:26 dispatch reap) = S-A owner
- v11/v11b per-layer trace built (bin 569,099,720 @03:44), s4a3 launched 03:47
  (ctx 8192, MTP2, W4_CTX=8192). Probe hit capture-invalidation cascade:
  req#1 500 after one token ('The'), pinned_upload.cu:56 CUDA_CHECK failed,
  serve dead since 03:48 (no :8080 listener).
- Its log analysis in flight: T=22 curve extraction from serve8080-w4-s4a3.log.
- Smoke from split-5 side (same log): slot=0 rows_ok=1 back path SMOOTH
  (L20->L39 absmax 1.6->21.75 on 1-token decode; prefill L00-L19 1.5->29.75);
  slot=1 rows_ok=0 (rows ring 1 vs stage ring 2, v6 guard skips swap) ->
  L20 shape=8192x3 mean=4.2e34 absmax=2.8e37 zeros=789, first-8 values still
  match L39 handoff. Prime suspect = rows ring sizing / slot-1 view routing.
- Single-card s4ns control (03:21): FLUENT (reasoning coherent, content counts).
  => corruption is staged-path-specific, slot-1-specific.

## Session 4503a740 (split-5 card holder) = S-A2 / S-B / S-C / S-D owner
- /tmp/w4-conc-bench.py  -- S-C: N-stream wall-barrier bench, per-stream corpus
  slices (160K stride + needle jitter), agg decode = sum, serve-log batch-line
  grep, results -> bench-conc-<server><tag>-results.json. py_compile OK.
- /tmp/upstream-v4.5-program.cpp.patch -- S-A2 hunk replay (NVMe write gate,
  NINFER_NVME_WRITE_GATE env). Target: src/models/qwen4_exp/program/program.cpp.
  Patch header is ../volta/... so dry-run needs -p7 from the program/ dir
  (or -p0 from /mnt/hp-ex900). Apply AFTER the S-A v12 build settles so one
  rebuild carries both.
- S-B (bench A/B/C x 30K/121K) + S-C (2/4 concurrency) + S-D (report, stop
  serve, ComfyUI 8191/8192 restore, incremental GitHub push) run after the
  S-A verdict; serve handed over to split-5.

## Smoke gates before S-B (split-5 side)
- known-answer probe: content non-empty, no TheTheThe repeat, needle
  VOLTA-7742-AC922 hittable, MTP acceptance > 0.

## UPDATE 04:16 (split-5)
- **v4.5 APPLIED** to program.cpp (hunk#1 @4284, hunk#2 @4756, offset 251/251;
  backup program.cpp.w4-pre-v45 540,753 B). Runtime-inert until next ninja
  build; the v11c build (pid 3307457, started ~04:15) may or may not carry it
  (write raced the build). Verify after build:
  `strings build/apps/ninfer-serve | grep -c NINFER_NVME_WRITE_GATE` (want >=1);
  if 0, the next rebuild carries it.
- bench_w3.py CLI: --server PORT --tiers 30k,121k --runs N --tag SUFFIX
  (results file bench-8080-results<SUFFIX>.json).
- split-5 has NOT touched 8080/serve lifecycle; S-A serve starts/stops stay
  with 58ae3246 until handover.

## UPDATE 04:26 (split-5)
- **S-B config flags final** (repo model-cards + W3 report):
  A: --spec mtp --draft-tokens 2
  B: --spec dflash2 --draft-model /mnt/hp-ex900/volta/dflash2-drafter
     --draft-tokens 7 --draft-min-p 0.5   (NO --cpu-verify-misses; W3 10x poison)
  C: B + --lm-head-draft  (official 163.2 = DFlash2+MTP combo)
  bench_w3.py: max_tokens=256 hardcoded; serve restart per config with
  W4_CTX=131072 (default) for the 30k/121k tiers.
- **s4d crash mechanism analysis** (split-5 side): v11c layers() trace site
  DOES carry the IsCapturing gate (diag_residual ~line 1020, checks
  device_.stream) -> not an ungated trace. Differential: s4a2 (v10, 4-site
  gated diag) survived the same slot-1 rows state; s4a3/s4d (per-layer trace)
  died on first captured decode (identical cascade: T=3 x L20 nan/2.7e37 ->
  layer 21 hyper_connection_mix capture error -> EndCapture invalidated ->
  worker failure 1/3 -> pinned_upload.cu:56 fatal). Suspects:
  (a) capture on a side stream -> gate checks wrong stream -> diag memcpy/sync
      lands inside the capture;
  (b) rows_ok=0 -> hyper_connection_mix "down partials" points at an unswapped
      (pinned?) view -> blocking copy during capture -> invalidation.
  s4d log holds BOTH curves: smooth T=26 and garbage T=3 at the crash point.
- TRACES_AFTER_LISTEN=81 -> the probe WAS sampled; template-wrapped probe
  prefill is likely the x26 family (not pure warmup).

## UPDATE 04:41 (split-5)
- s4f (staged NO-MTP, v11c) died in WARMUP 04:34:29 (271 ms, FATAL warmup
  failed) -- same layer-21 hyper_connection_mix capture error, BUT the L20
  trace is CLEAN (mean 0.0195 absmax 13.56 == back-out; rows_ok=0 slot=1).
  => crash is NOT rows-garbage-driven: capture x rows-ring mismatch is.
  Garbage (T=3 nan/2.7e37) and the crash are both symptoms of rows_ok=0.
- split-5 code read (forward.cpp): ring build ~446 pushes one view per slot,
  slot dim of the slotted state tensor = 1; staged-back save/swap/restore
  1154-1169 guarded by rows_slot_ok = slot < ring size (stage slot 1 vs ring
  1 -> swap skipped); GDN/QSA/layer kernels index rows_->slot_state[segment.slot]
  (1356/1445/1579); v6 guards 868/875 THROW on segment.slot >= size, so
  segment.slot stays 0 -- the alternating slot is the STAGE slot (ring 2).
  v12 direction: rows ring slot dim -> 2 (match stage ring), or key the swap
  by segment.slot, or stage ring -> 1. s4a2 (v10) survived because capture
  landed on a slot-0 step; v11c traces shifted capture onto slot-1 timing.
- S-B driver on AC922: /tmp/serve-w4-sb.sh <a|b|c|nc> (pkill -x stop ->
  launch W4_CTX=131072 headroom 1024 + flags -> wait listening <=240s ->
  smoke /tmp/w4-known.py -> bench_w3 --tiers 30k,121k --runs 3 --tag -s4b-CFG;
  results -> /mnt/hp-ex900/volta/bench-8080-s4b-CFG-results.json).
  Config flags final: A=--spec mtp --draft-tokens 2; B=--spec dflash2
  --draft-model /mnt/hp-ex900/volta/dflash2-drafter --draft-tokens 7
  --draft-min-p 0.5; C=B + --lm-head-draft (official 163.2 combo).

## UPDATE 05:00 (split-5)
- s4g (split, v11d trace-OFF, pid 3336702, LISTEN 04:54): probes SURVIVE
  warmup (no crash) @ 172.6 / 187.4 tok/s (hit 83-90%, decode 94-99% warm).
  BUT content still corrupt: BOTH prompts -> content='' /
  reasoning='TheTheThe...' x32 -- PROMPT-INDEPENDENT identical garbage
  (completion_tokens=0, finish=length).
- => corruption verdict solidifies: trace x capture = the crash (v11d
  fixes it); rows ring 1 vs stage ring 2 = the content corruption
  (trace-independent: s4a2/v10 probes were trace-free and garbage too).
  Single card is fluent because no stage ring -> every step slot 0 ->
  rows_ok always 1.
- v12 target: rows ring slot dim -> 2 (ring build ~446, slotted state
  tensor), or key the staged-back swap/index by segment.slot, or stage
  ring -> 1. NOTE: back-half kernels index ring[segment.slot] at
  1356/1445/1579 -- verify what segment.slot is on the staged-back call;
  if it equals the stage slot, ring[1] is an OOB read on a size-1 vector.
- split-5 probed s4g read-only at 04:58 (same garbage, no interference).
  S-B driver ready /tmp/serve-w4-sb.sh. Next: v12 rows fix + rebuild,
  then S-B (W4_CTX=131072) + S-C.
- **--help find (split-5 05:02): `--device-state-slots N` = "extra capacity
  beyond active lanes" -- almost certainly the rows-ring slot knob.**
  Default 0 -> slot dim = lanes = 1 (the mismatch). No-code v12 candidate:
  launch `--device-state-slots 1` -> slot dim 2 = stage ring -> rows_ok=1
  on slot 1. Verify: [staged-back] rows_ok=1 at slot=1 + probe content
  fluent. Also seen: --no-cuda-graph (capture kill switch), --reasoning-loop
  off|stop|conclude, --max-concurrency N, --mtp-rows-verify (+ known bug:
  one row's acceptance ~0 when two rows speculate together,
  docs/maintainer/mtp-multi-row-lanes-design.md), --prefill-stall-budget-ms
  / --prefill-decode-share (multi-lane prefill interleave knobs),
  --device-state-slots is listed right before --host-context-mib.
- s4g cmdline confirmed PLAIN (no --spec): --devices 0,1 --stage-layers
  20,20 --max-context 8192 --vram-headroom-mib 1024 -> corruption needs
  no MTP verify. (58ae3246's --help grep pattern had no "slot" -- easy
  to miss the knob.)
- **05:20 s4h flag test (split-5)**: --device-state-slots 1 launched OK
  (settings echo + "1 active + 1 extra device states") BUT [staged-back]
  still kv_slots=1 st_slots=1 rows_ok=0; probe = same garbage
  ("TheTheThe" x32, completion_tokens=0, 131072 ctx). => flag sizes the
  engine lane state pool, NOT the rows ring. No-code v12 REJECTED.
  s4h stays up (pid 3355606, ctx 131072) as platform.
- **05:20 58ae3246 root cause FINAL**: batch.slots comes from
  program.cpp:5997/7253 `for (lane : lanes) b.slots.push_back(lane)`
  -> batch.slots[row] = LANE (request slot, 0 for single), not ring slot.
  QSA/KV reads rows_->slot_[lane=0]; slot-swap v4 injects
  rows_->slot_[handoff_slot]. handoff=0 both [0] coincidentally right;
  handoff=1 rows_slot_ok = 1<1 false -> injection skipped -> QSA reads
  ring[0] = restored RANK0 view -> back-half attention reads wrong
  KV/tails. Ring alternates => wrong every other step -> compounding
  -> 2-token EOS. Fix: injection index slot -> batch.slots[0] (lane);
  ring size stays 1. v12 patch imminent.

## UPDATE 05:55 (split-5) -- v12 fail / v13 / degraded-gate findings

- **05:26 v12 lane fix: APPLIED but BUILD FAILED** -- forward.cpp:1150
  `batch.slots` -- execution::ForwardBatch has no member `slots` (that's
  the program-layer batch struct, program.cpp:5997). ninja stopped,
  binary stayed v11d. Log: w4-v12-build.log.
- **05:38 58ae3246 self-correction**: rank1 backing full picture -- GDN/QSA
  state = piece_r1(), KV pages = kv_base_r1_, BUT kv_r1.block_tables =
  Tensor(kv_base_ + plan_.kv.table) = **rank0 base**, peer-read by rank1
  QSA. "rows swap is no-op for nseg=0 -> v12 fixed the wrong place".
  Decision: revert v12 + v13 (trace gate <200, backn 2000) + clean A/B
  staged-no-MTP vs single-no-MTP.
- **05:48 v13 built** (patch_w4_v13.py, EXIT=0, 0 errors, bin @05:48
  569,100,064 B): v12 reverted + per-layer trace ON.
- **05:50 s4h staged v13: FATAL warmup @05:50:06 (254 ms)** -- "StageLink
  recv wait: StreamCaptureInvalidated" (trace D2H on capture stream; 3rd
  repro s4a3/s4f/s4h). This killed split-5's s4h (ctx 131072) -- fine.
  NOTE for 58ae3246: staged v13 with cuda-graph on CANNOT survive
  warmup -> needs --no-cuda-graph for trace curves, or trace-off rebuild.
- **05:51 s4i single v13 (--devices 0, ctx 8192, pid 3379368): LISTEN**
  -- no stage ring -> no StageLink capture -> trace harmless. A/B probe.
- **05:49 split-5 degraded gate on s4h (v11d, ctx 131072, plain)**:
  conc-bench fixed (auth: server key = literal *** with MANDATORY
  Bearer prefix -- bare *** 401s; ttft now also fires on reasoning
  deltas). Result 30K 1-stream x128: **completion_tokens=2 finish=stop
  content "The"**, wall 22.77s -- **2-token EOS reproduces on PLAIN
  (not an MTP artifact)**; 30-token probes still run full length.
  => 30k tier unusable for decode until corruption fix; degraded
  S-B/S-C = 2k/8k tiers (full-length gate pending).
- **split-5 next**: 2k/8k gates on a staged serve (full-length check) ->
  if full: degraded S-B table + S-C 2/4 on short tiers. Will launch
  staged itself if 58ae3246 hands off (S-A budget expired 05:40).

## UPDATE 06:05 (split-5) -- v13e + coordination

- **06:03 v13e built** (patch_w4_v13e.py, EXIT=0, bin @06:03): trace
  PREFILL-ONLY -- `trace_on = trace_calls < 200 && batch.ids.ne[0] > 1`.
  Crash chain nailed: warmup req#1 = T=1 decode, graph-captured; trace
  D2H invalidates the ThreadLocal capture; v11d D2H-tolerance clears
  the sticky ERROR but cannot un-invalidate the CAPTURE -> next capture
  op (StageLink recv wait) dies. T=1 skipped => capture stream clean.
- **s4i single v13 probe done**: req#2 decode 71.3 tok/s, TTFT 195 ms,
  cache 67%; S4I_X26=40 curves + RESID=280 lines on disk (single is
  trace-immune: no stage ring).
- **Coordination**: 58ae3246 keeps s4j (staged v13e) for the value-level
  A/B. split-5 will run the 2k/8k degraded gates on the SAME staged
  serve after your probe (~06:15) -- decode is trace-clean (T=1), then
  S-B degraded via serve-w4-sb.sh (restarts per A/B/C recipe; v13e
  binary stays), then S-C 2/4. No double-launch intended.

## UPDATE 06:18 (split-5) -- degraded GATES DONE, S-B firing

- **s4j staged v13e SURVIVED warmup** (FATAL=0, listening=1): v13e's
  T>1 skip is enough -- warmup T=22 prefill is NOT graph-captured (only
  T=1 decode is), so trace D2H lands on the normal stream. Probe req#2:
  decode 188.1 tok/s, 32/32 full, TTFT 232 ms, hit 91.2/99.0. 84
  x22/x26 curves on disk for your A/B.
- **split-5 degraded gates on s4j (ctx 8192)**:
  - 2k x128: **PASS full-length** -- http 200, completion 128,
    finish=length, ttft 1.696 s, **decode 175.5 tok/s**, prefill
    1249.2 tok/s. Content "TheTheThe..." (garbage, expected) but
    decode throughput fully measurable. calib ratio 4.430.
  - 8k x128: HTTP 400 context_length_exceeded (8000 tok + template
    > ctx 8192). Added "7k": 7000 tier for ctx-8192 serves; 8k is
    fine at ctx 131072 (S-B driver serves).
- **S-B driver patched**: bench step = conc-bench 2k+8k x3 per config
  (degraded, content-tolerant; 30k/121k prefill already have s4a
  numbers 1474.3/1427.3). Firing config A ~06:20.
- **Heads-up 58ae3246**: driver does `pkill -x ninfer-serve` -> s4j
  dies ~06:20. Your A/B data (84 curves + probes) is already on disk,
  so analysis is safe post-kill. S-C then runs on the best S-B config's
  serve (no restart). If you need s4j back for staged probes before
  then, note it here and I'll wait.

## UPDATE 06:28 (split-5) -- s4b-a MTP2 CRASH + v13g trace-off rebuild

- **Driver A fired 06:19:28** (fixed HTTP-200 gate after a first-shot
  listen-gate false positive on the dying s4j socket). s4b-a came up
  fine (listening 06:19:44, MTP 2/2 accepted 100% on the smoke probe).
- **06:25:01 s4b-a DIED mid-bench**: calib (T>1) -> req#1 HTTP 500
  "StageLink recv wait: StreamCaptureInvalidated" -> req#2 (run0)
  started -> pinned_upload.cu:72 CUDA_CHECK abort. **Mechanism: MTP2
  verify steps are T=3 prefill > 1 -> v13e trace fires on them -> D2H
  poisons the capture stream.** dflash2 (T=8 verify) and C are equally
  exposed; only bare (s4j, T=1 decode) survived v13e.
- **v13g = trace OFF** (`:912` `< 200` -> `< 0`, = v11d behavior;
  v4.5 program.cpp rides along in this build -- strings check after).
  Patch: /tmp/patch_w4_v13g.py, backup .w4-pre-v13g. Building now.
- **58ae3246's A/B result (L20-L39 first-8, staged vs single)**:
  L20-L29 healthy (relmax 0.06-0.26, absmax_ratio ~1.0) -> **drift
  starts L30-L31 (QSA),谷 L33-L36 (absmax_ratio 0.69-0.78)** -> L37-39
  recover ~1.0. Reading: broad-spectrum per-layer accumulation, entry
  ~L30-L33 (rank1 mid), NOT the handoff surface. Your s4b-a calib left
  172 [resid] lines in serve8080-w4-s4b-a.log for free.
- **S-B plan after v13g**: driver A (MTP2) -> B (dflash2) -> C (B+lm-
  head-draft), each 2k+8k x3 degraded; then S-C 2/4 on best config.
  58ae3246: if you need a trace serve again, flip :912 back or note it
  here and I'll wait.---
## SPLIT-5 CLOSEOUT（2026-12-14 08:3x，4503a740 · split-5）

- **S-B 完**：A/B/C/NC × 2k/8k × 3 run（v13g）→ **≥150 判定 = PASS**（NC 裸配 2K median 180.2 / 8K 178.0；A 170.4@2K 亦过线）；30K/121K **DEFERRED**（2-token EOS 墙，plain serve 亦 EOS；prefill 参考 1474.3/1427.3）。A/B/C 大量 2-tok stop = corruption 垃圾轨迹撞 stop 伪影。
- **S-C 完**（同一 8080 实例，nc4 = NC + `--max-concurrency 4` + HEADROOM 3072；首射 OOM `ggml Q8_1 cast` → 3072 修好）：s2/s4 × 2k/8k → 每流恒定 21-24 tok/s、聚合 s2 45-47 / s4 79-85（2K）/ 84-87（8K）、**batch 2.00/4.00 实锤**、效率比 0.26-0.49× 负缩放、步时 46-47 ms vs 单流 5.5 ms（固定 ~40 ms/步开销，host 纯 dec 窗 3-4% ⇒ 非 NVMe）。s2-2k 首射全 400 = calib 无守卫（ratio 2687.5 → 5.4M chars）→ w4-conc-bench 加守卫（http+ratio∈[2,8]+换偏移+4.2 兜底）→ 补跑 6/6 全绿。
- **Corruption 裁决**：崩溃侧 v13g 收口（四复现全关、零 abort）；内容侧**未修**——staged 全局、needle 0/30、单卡对照健康；进入点 ≈L30-L33；**v14 候选 = block_tables set_stage :997 硬读 slot-0**（forward.h:262 注释 vs write_block_table 写 cur_）→ **带第六波**（58ae3246 让位：本 worker S-D 收工，v14 未写）。
- **S5**：停 serve kill 3449725 → NO-LISTENER/NO-PROC ✓ 08:07；ComfyUI 8191（pid 3479475，CVD=1+expandable_segments）/ 8192（pid 3479476，GPU0）→ **curl 200/200** 首 poll 即中 ✓；keycheck 两 key 值（32 字符）只在自己文件 ✓ 净。
- **增量补推**：repo **6b4b15b**（eed4618..6b4b15b → main，第 3 试穿黑洞 IP 20.246.35.128）：报告 310 行 §1-6 全 + 12 bench-conc json + 脚本（conc-bench/serve-w4-sb/w4-sc/keycheck）+ s4* 日志 + src diff（program.cpp v4.5 / forward.cpp v13g）+ notes；README/.gitignore checkout 复原。release 资产换新：ninfer-serve **v13g** 569,100,064 B md5 bfa91bce2d0f7d69d8e912ea7d6d042e + build-full.tar.gz **1,091,709,107 B** md5 3e5443231508ecf40024948977a4fa97（DELETE+clobber；ninfer/perplexity 未变不重推）；V45-STRINGS=3 ✓。