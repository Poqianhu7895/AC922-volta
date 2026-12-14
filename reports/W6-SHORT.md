# W4 Wave-6 SHORT — v14 修 corruption + 长档复测 + 并发归因 + write-gate

**日期** 2026-12-14 · AC922（4×V100 双卡 split-20/20）· 任务卡 019B17 / wave-6
**全量** `W4-WAVE6-NOTES.md` · **探针纪律** 模型全走 reasoning_content 流

## 头条
1. **内容 corruption 修好（split 路径专属）**：needle30 **0/30 → 30/30**、TheTheThe 复读消失、答案码幻觉消失（答案干净「VOLTA-7742-AC922」）。s4ns 单卡对照本就健康 ⇒ split 专属。
2. **真凶 = CUDA graph capture/replay 路径**：eager（`--no-cuda-graph`）30/30 干净；graph-on 三变体（per-part 双图 / round-graph+flag-wait / slots=1 handoff 固定）**全 corrupt**。两个 v14 补丁（rank-1 state zero 破 EOS 墙 + StageLink `.slots 2→1`）修的是 30K 2-token 墙，**不在 graph 内** ⇒ slots=1 编成实测仍 corrupt。**常驻 = v14-slots1 + no-graph**（唯一已知 30/30）。
3. **121K 长档 decode 首次落数**（EOS 墙破）：2K/8K/30K/121K decode = **51.2 / 50.6 / 50.0 / 49.0** tok/s，prefill 1249.8 / 1464.6 / 1524.8 / 1442.3 全档。
4. **并发塌缩归因 = graph replay 伪影**：eager scaling 扫描 2 流 scale 2.0（聚合 102）、4 流 scale 4.0（聚合 203），每流恒 ~51、needle 全中；graph-on 每流 21–24 ×4 ≈ 88 < 203 ⇒ **graph-off 并发净胜 ~2.3×**。
5. **write-gate（NINFER_NVME_WRITE_GATE）**：2 流 2K on(prefill)/off(never) 聚合均 ~102 ⇒ **无可测影响**；价值在 30K 并发（仅参照）。
6. **wrap-gon 复证（14:51，操作方侧）**：同一 v14 二进制 graph-ON 重起 → needle30 **0/30**、TheTheThe 30/30 @ 183.7 ⇒ graph 归因在**终版二进制**上复证；我的 14:52 四题探针也打到新 serve（req#1–4，decode 177–191）= graph 签名，**非 eager 退化**。

## 现场终态
- **归档时** :8080 = 操作方 **V-2 no-graph 拉回**（pid 3807613，label w6wrap-ng，同 v14 `c18dce0a…`，graph-off，NC 裸配）——操作方 15:10:23 亲自执行 W6-6.1 裁决（四题探针 decode 50.8、finish=stop = eager 签名），15:10:34 起 idle。链：3708855（W6 graph-off 常驻，13:05 探针 4 绿）→ 14:51:03 操作方停 → 3792568 wrap-gon（graph-ON 复证 0/30）→ ~15:09 停 → **3807613 V-2（graph-off 拉回）**。
- 二进制 `build/apps/ninfer-serve` = v14-slots1，md5 `c18dce0a399820bfac9cf1a583e106ab`，569,100,064 B（基线 v13g 同尺寸 / `bfa91bce2d0f7d69d8e912ea7d6d042e`）。
- graph-off 起法 `W4_CTX=131072 ./serve-w4-launch.sh w6ng14 --vram-headroom-mib 1024 --device-state-slots 1 --no-cuda-graph`；log `serve8080-w4-w6ng14.log`（wrap-gon：`serve8080-w4-w6wrap-gon.log`）。
- ComfyUI 8191 停着（不拉回）；GPU2-5 Strata 8081+8088 不碰不重启。

## 关键数字
| tier | decode | prefill | TTFT | needle |
|---|---|---|---|---|
| 2K  | 51.2 | 1249.8 | 1.56 s | 1/1 |
| 8K  | 50.6 | 1464.6 | 5.15 s | 1/1 |
| 30K | 50.0 | 1524.8 | 21.0 s | 30/30 |
| 121K| 49.0 | 1442.3 | 87.5 s | — |

并发（graph-off）：1 流 51.2 → 2 流 102.6 → 4 流 203，scale 1.0/2.0/4.0 线性。

## 回归守卫 / 代价
- 每流 ≥150 守卫（graph-on 头条 180.2/178.0/183.4）→ graph-off 每流 ~50 **FAIL**，是 launch-bound 固有代价非回归 bug；聚合口径 graph-off 并发大胜。
- 代价 decode 专属（prefill compute-bound 完好）；单流 51 vs 180 ≈ 3.6×。

## 回滚
- 二进制：`cp ninfer-serve-v13g.bak ninfer-serve`（v13g）。
- 起法：同上 launcher，v13g 无 `--no-cuda-graph`（graph-on）。

## 收工状态 / follow-up
- **Push + release 资产换等用户**（unattended 审批门拦远端写）：本地 main = `8c547c4` + 补记（远端仍 `f0b41e4`）；release 四资产全在，换 ninfer-serve(v14) + build-full.tar.gz(新 `6a35913c…` 1,516,862,260 B) + 正文（`gh release edit`）。命令在 NOTES §9.3/§9.4。
- **graph 修法（183 tok/s）**：根因收窄到 graph bake 内容本身（候选 `[stage-recv]` residual 交接 skip-wait）；修好则单流 51→180 且并发不塌。wrap-gon 复证再添一锤。
- 30K 并发 write-gate 对照（本波仅 2K）。
- `--api-key` scrub 机制：ps 只见 3 字符 stub（字面 `***`），真 key 在 `.serve8080.key`（bench/探针脚本直读；14:52 探针以真 key 打新 serve 通过）。