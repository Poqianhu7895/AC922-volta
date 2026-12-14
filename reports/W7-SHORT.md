# W7 GRAPHFIX SHORT — ⓪死 / ①敗 / B4-ng 壊れ / 常驻恢复（12-15 02:07–05:0x）

日期 2026-12-15。全录 = repo notes/W4-WAVE6-NOTES.md §11；盘证 = AC922 /mnt/hp-ex900/volta/ + Dell artifacts/w7wrap/。
探针纪律: model id qwen4-35B-A3B-udq4xl；答案在 reasoning_content；/v1/models auth-strict（活体判据 = serve log warmup 行）；needle30 = w6-needle30.py --tier 2k --runs 30。

## Headlines
1. ⓪ skip-wait 竞态 = 死: w7dbg（graph-on + NINFER_DEBUG_STAGE_SYNC=1；env 门 = program.cpp stage_sync_debug()）
   needle30@2K 0/30、TheTheThe 30/30（×85/run）、dec 184.4 = graph-on 基线同签名 ⇒ 确定性 bake 错误非时序。
2. ① 交接移出 capture 区 = 败: forward.cpp +184 / forward.h +31 / program.cpp +83（run_staged_front/back_compute +
   stage_fork/join 显式事件 + rows_->slot 暂换）；w7fix-gon 0/30、TheTheThe=0、新签名 The!!!!、dec 107.8；probe B2/B3/B4 + ngcompute 全 garbage。
3. B4 系二进制连 no-graph 也坏: ng 17×23 garbage dec 80.3；参谋 4 问复验（04:59）全 The!!!!/1!!!! dec 86–102 ≠ 基线 48–51；
   ng 提速 50→80 tok/s + garbage = 共享路径被改。[w7p]: front 干净、back=NaN、logits=0、L20–25 健康 ⇒ 病在回传交接/尾段。
4. trace front-out == back-in 逐项相同（556 行）⇒ 交接残差数据层健康 ⇒ 病在 bake 内容（rows 指针/slot 常量/rope/索引层）。
5. 常驻恢复: B4 存证 → 回装 v14-slots1（c18dce0a… 复核）→ 停 151915 → 起 163217 w7wrap2-ng →
   probe 4 问干净 + needle30 30/30、TheTheThe 0、dec 50.8。

## 现场终态（05:1x）
- :8080 = pid 163217（w7wrap2-ng，v14-slots1 c18dce0a…，--no-cuda-graph + slots 1）；log serve8080-w4-w7wrap2-ng.log。
- pid 链: 3807613（w6wrap-ng）→ [w7dbg/gon/ng 未留档] → 151915（w7fix-ng 04:51）→ 163217（05:06）。
- B4 存证 = ninfer-serve-w7b4.bak（58a37f…，569,166,872 B）；58a37f 严格对应 trace2 构建（任务卡标 B4/build-5）。

## 关键数字
| 指标 | w7dbg A | w7fix-gon B | w7fix-ng B4 | 恢复 |
|---|---|---|---|---|
| needle30@2K | 0/30 TheTheThe 30/30 | 0/30 The!!!! | 17×23 garbage | 30/30 TheTheThe 0 |
| dec 中位 | 184.4 | 107.8 | 80.3–102.2 | 50.8 |

## 后续（下一级 graphfix）
- 手术对象从 stage_link.cu（未动）转向 forward.cpp/program.cpp capture 编排；回 composed body + 修 bake 内容。
- 最近刀口 = 回传交接（back→rank-0 residual_，back=NaN 而 L20–25 健康）；build-4→5 子 delta 未快照（net 状态 = 四 diff）。

## 回滚 / 恢复
- v14-slots1: cp ninfer-serve-v14slots1.bak → .new && mv -f + serve-w4-launch.sh（§7）；B4 回装: mv ninfer-serve-w7b4.bak 回。
- 精确停: ss -ltnp :8080 取 pid 单点 kill（禁宽 pkill，8191 自匹配坑）。