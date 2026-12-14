# W4 split-5 短报告（volta-split-5 · 2026-12-14 08:3x CST）

## 1. Corruption 裁决
- 崩溃侧：trace×capture + pinned_upload.cu:72 abort 四复现 → **v13g 收口**（trace 门 prefill-only, forward.cpp:912）；A/B/C/NC/NC4 全跑零 abort。
- 内容侧：**未修**——staged 路径全局损坏（非长上下文专属）：content = TheTheThe 复读、needle VOLTA-7742-AC922 **0/30**、模型认识问题模式却幻觉答案码；s4ns 单卡对照健康（65.4/74.0）。进入点 ≈L30-L33（rank1 中段，58ae3246 曲线）；v14 候选 = block_tables set_stage :997 硬读 slot-0（forward.h:262）→ **带第六波**。

## 2. S4 bench（v13g · 2K/8K × 3 run 中位；30K/121K = 2-token EOS 墙 DEFERRED，prefill 参考 1474.3/1427.3）
| 配置 | 2K | 8K | 备注 |
|---|---|---|---|
| A split+MTP2 | 170.4（1/3 EOS） | 55.2 stop 伪影 | ≥150 @2K 过线 |
| B split+DFlash2 | 77.9 stop 伪影 | 157.3（run0 满） | 探针接受 20% |
| C B+lm-head-draft | 64.9 stop 伪影 | 60.0 stop 伪影 | = B 孪生 |
| **NC 裸配** | **180.2** | **178.0** | hit 96%（8K） |
- **≥150 判定 = PASS**（口径：取最佳配置 = NC 裸配 2K 180.2 / 8K 178.0）。

## 3. 并发 2/4（同一 8080 实例 continuous batching；nc4 = NC + `--max-concurrency 4`、HEADROOM 3072）
| 流 | 档 | 每流 dec | 聚合 | scale | TTFT | batch 行 |
|---|---|---|---|---|---|---|
| 1 参照 | 2K | 180.6 | — | — | 1.6 s | 1.00 |
| 2 | 2K | 22.6-23.7 | 45.3-47.3 | 2.0 | 2.9-3.3 s | **2.00** ✓ |
| 4 | 2K | 19.7-21.3 | 79.1-84.7 | 4.0 | 6.4-6.9 s | **4.00** ✓ |
| 2 | 8K | 21.4-21.9 | 42.7-43.7 | 2.0 | 10.9-11.5 s | 1.95-1.97 |
| 4 | 8K | 20.4-22.0 | 84.3-86.5 | 4.0 | 21.2-22.4 s | 3.83-3.93 |
- 每流恒定 ~21-24（2K/8K 同值）→ 步时 46-47 ms vs 单流 5.5 ms ⇒ **并发 ≥2 固定 ~40 ms/步开销**；纯 dec 窗 host 仅 3-4% ⇒ 非 NVMe 主因（嫌疑 graph capture churn）。
- 效率比 s2 0.26× / s4 0.47×（2K ÷180.6）= **负缩放**；batch 2.00/4.00 实锤 = 机制 PASS。s2-2k 首射全 400 = bench calib 无守卫（ratio 2687.5 → 5.4M chars）→ 加守卫补跑全绿（6/6 满）。

## 4. S5 收工验证
- 停 serve kill 3449725（s4b-nc4 二射）→ NO-LISTENER + NO-PROC ✓ 08:07；keycheck 两 key 值只在自己文件 ✓ 净。
- ComfyUI 拉回：8191 pid 3479475（CVD=1 + expandable_segments:True）/ 8192 pid 3479476（GPU0 裸）；cwd 均 nvme-backup comfy 树 → **curl 8191=200 / 8192=200**（首 poll 即中）；GPU0 640 / GPU1 1935 MiB。

## 5. 增量补推
- repo commit **6b4b15b**（eed4618..6b4b15b → main，第 3 试穿黑洞 IP）：报告 310 行（§1-6 全）+ 12 个 bench-conc json + 脚本（w4-conc-bench 带 calib 守卫 / serve-w4-sb / w4-sc / keycheck）+ s4* serve/driver/build 日志 + src diff（program.cpp v4.5 + forward.cpp v13g）+ notes；README/.gitignore checkout 复原。
- release 资产换新：ninfer-serve **v13g** 569,100,064 B md5 bfa91bce2d0f7d69d8e912ea7d6d042e + build-full.tar.gz 重打 **1,091,709,107 B** md5 3e5443231508ecf40024948977a4fa97；ninfer/perplexity 未变不重推；V45-STRINGS=3 ✓。