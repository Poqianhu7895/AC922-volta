# W8-SHORT — wave-8 bakefix 简报 (12-15)

**目标**: graphs ON + needle30@2K 30/30 + thethe 0 + dec ≥150 同一二进制。
**结果**: 内容三关全过 (2K 30/30 · 30K 30/30 · thethe 0 · probe 4/4 · c2/c4 60/60)；
dec 52.3/51.8 — ≥150 关 (183.7) 是半活假象 (坏图只录 copy+tail, rank-1 被跳过)。
**裁决**: B4 = graphs-ON 常驻 (w8fix-graph, pid 509929) — 52.3 > ng 50.8, 修复图严格更优。

## 病与修

- 根因: back graph capture 时 rank-1 块 (B_RECV..B_SEND, 层 20-39) 在 ScopedDeviceRank
  流别名里跑, capture stream 无 fork 边 ⇒ 永不入图; replay 每轮只跑 [无 wait 的 copy+tail]
  ⇒ ring 冻结 ⇒ TheTheThe ×85。ng 腿健康因每轮真跑 rank-1 块。
- 铁证: capture 轮 dump `B_RECV cap=0 | B_SEND cap=0` vs `B_RECV2 cap=4 | TAIL cap=4`。
- 修法 (刀 #3): capture stream record fork → rank-1 块首 wait; **join 事件 guard 内
  创建+record (rank-1 流别名), 只有 K4 wait 留 guard 外** — 跨 device *record* 需同
  device context, *wait* 两方向合法。
- 诊断链: v1 FATAL `norm: invalid resource handle` (check_launch 吃陈旧槽) → K1-K4
  instrument → K3 record=400 定位 → v2 修 → 零 K-错误 + cap=4 全入图。

## Gauntlet

| 关 | 结果 |
|---|---|
| ① needle30@2K | 30/30, thethe 0, dec 52.3 |
| ② needle30@30K | 30/30, thethe 0, dec 51.8 |
| ③ probe 4 问 | 4/4 (391 stop, thethe 0) |
| ④ dec ≥150 | 52.3/51.8 — 半活基线批判; host 0.1% = GPU-bound |
| ⑤ c2/c4 | 60/60 thethe 0; 每流 52.1-52.5 无落; **batch 1.00 = 引擎串行** (sum 208 纸面数) |

## 坑

1. 坏图 183.7 = 半活速度 — 正确 graph-on 上限 ≈ 52-60; 定门槛先问图里录了什么。
2. calib flake: 空闲后首请求缺 usage → ratio 兜底 2687.5 → 整库 prompt 400 — 错峰 12 s + 验 ratio ~4。
3. run 脚本 FATAL-break 轮询匹配截断前旧日志尾 (假 FATAL) ⇒ 轮询 listening 行。
4. 背景作业判读纪律: scp 后漏跑脚本时推理层会把想象输出当实收 — 完成后必须读回真实输出。

## 现场

- 常驻: :8080 label **w8fix-graph** (graphs ON, slots 1, 无 BAKE env), 二进制 md5 75421eaf…。
- 台架复用: w8-bake-{patch,bench,build,run} + w8-b2-patch.py (AC922 volta/); env NINFER_DEBUG_BAKE=1。
- 全录: NOTES §12 + artifacts/w8wrap/ (Dell repo + AC922); commit 9974b64 (push 待网复)。