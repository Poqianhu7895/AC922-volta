# W4 Wave-6 SHORT — v14 修 corruption + 长档复测 + 并发归因 + write-gate + wrap 裁决

**日期** 2026-12-14 · AC922（4×V100 双卡 split-20/20）· 任务卡 019B17 / wave-6 + wrap 卡
**全量** `W4-WAVE6-NOTES.md`（§9 = 操作方补记 / §10 = wrap 裁决）· **探针纪律** 模型全走 reasoning_content 流

## 头条
1. **内容 corruption 修好（split 路径专属）**：needle30 0/30 → 30/30、TheTheThe 消失、答案码干净。s4ns 单卡对照本就健康 ⇒ split 专属。
2. **真凶 = CUDA graph capture/replay 路径**：eager 30/30 干净；graph-on 三变体（per-part 双图 / flag-wait / slots=1）全 corrupt。两个 v14 补丁（rank-1 state zero 破 EOS 墙 + StageLink `.slots 2→1`）修的是 30K 2-token 墙，**不在 graph 内** ⇒ slots=1 编成实测仍 corrupt。
3. **wrap 裁决（V-1/V-2）**：graphs-ON + slots1 needle×30 = **0/30、TheTheThe 30/30（dec 183.7，冷热跑皆坏）** → 150 线救援失败；常驻已回 **no-graph**（pid 3807613，探针 4 绿 ~50）。
4. **121K 长档 decode 首次落数**（EOS 墙破）：2K/8K/30K/121K decode = 51.2 / 50.6 / 50.0 / 49.0 tok/s，prefill 1249.8–1524.8 全档。
5. **并发塌缩 = graph replay 伪影**：eager 2 流聚合 102、4 流 203 线性（needle 全中）；graph-on 每流 21–24 ×4 ≈ 88 ⇒ graph-off 并发净胜 ~2.3×。**write-gate**：2 流 2K on/off 均 ~102 ⇒ 无可测影响（价值在 30K 并发，仅参照）。

## 现场终态
- 8080 常驻 pid **3807613**（label **w6wrap-ng** = v14-slots1 + no-graph，15:08:58 起），探针 4 绿（Paris / count / planets / **17×23=391 finish=stop**），TheTheThe 0，decode 48.4–51.2。归档时（15:1x）还是 w6wrap-gon 3792568 graph-ON（wrap 侧 V-1 实验实例）。
- 二进制 `build/apps/ninfer-serve` = v14-slots1，md5 `c18dce0a399820bfac9cf1a583e106ab`，569,100,064 B（v13g 锚 `bfa91bce…` 同尺寸）。
- 起法 `W4_CTX=131072 ./serve-w4-launch.sh w6wrap-ng --vram-headroom-mib 1024 --device-state-slots 1 --no-cuda-graph`；快照 w6wrap-resident-cmdline-{base,ng}.txt。
- GPU2-5 Strata 8081+8088 不碰；ComfyUI 8191 停着。

## 关键数字
| tier | decode | prefill | TTFT | needle |
|---|---|---|---|---|
| 2K  | 51.2 | 1249.8 | 1.56 s | 1/1 |
| 8K  | 50.6 | 1464.6 | 5.15 s | 1/1 |
| 30K | 50.0 | 1524.8 | 21.0 s | 30/30 |
| 121K| 49.0 | 1442.3 | 87.5 s | — |
| 30K graphs-ON（wrap） | 183.7 | — | — | **0/30** |

并发（graph-off）：1→2→4 流 = 51.2 → 102.6 → 203，scale 1.0/2.0/4.0 线性。每流 ≥150 守卫：graph-off ~50 FAIL = launch-bound 固有代价（非回归 bug）；代价 decode 专属（prefill 完好）。

## wrap 产物 / key 定案
- 裁决：w6-needle30-wrap-gon.log + w6-needle30-wrap-gon-30k-results.json / serve8080-w4-w6wrap-{gon,ng}.log / w6wrap-resident-cmdline-{base,ng}.txt + pre-serve 快照 ×3 组（全在 logs/ + results/）。
- Key 定案：真 key = cmdline 字面量 `***`（launcher line 20）；`.serve8080.key` = 诱饵（实测文件值 401 / `***` 200）。bench_w3 = 文件优先 + *** fallback。

## 回滚
- 二进制：`cp ninfer-serve-v13g.bak ninfer-serve`；起法同 launcher 去 --no-cuda-graph 即 graph-on。

## follow-up
- **graph 修法（183 tok/s）**：根因收窄到 graph bake 内容本身（候选 `[stage-recv]` skip-wait / StageLink rows 被 graph capture）；修好则单流 51→180 且并发不塌。wrap-gon 复证再添一锤。
- 30K 并发 write-gate 对照；fg 档内容未测（只测速度 184.7–190.7）。
- Push/release：命令在 NOTES §9.3/§9.4（release id 480656839；tar 换 + 正文 PATCH 等用户门）。