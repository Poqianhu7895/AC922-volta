# AC922-BASELINE — volta-revival fork 基线说明

- Fork: **Poqianhu7895/volta-revival**（fork 自 ddominet/volta-revival，建 2026-12-14 00:04 CST）
- 快照源: `rsync ac922:/mnt/hp-ex900/volta/volta-revival-main/` @ **2026-12-14 00:09**（split-4 运行中，proc 1492178，12-13 23:26 下发）
- 干净源对照: 微信 zip `volta-revival-main(1).zip`（31,557,649 B，12-13 10:02）→ `scratch/volta/volta-revival-main/`（v4.4 树）；diff 记录 `scratch/volta-diff.txt`（20 行）

## 上游状态（基线时刻）
- 上游为**单 commit 仓库、历史被重写**: ef9e10c（0.24.0-v100-qwen4.4，zip 基）→ **cda009a**（0.24.0-v100-qwen4.5）。旧 sha 已不在 main 历史。
- v4.5 改动 = docs（BENCHMARKS/INNOVATIONS/LLM_SETUP/README/VERSION/docs-serving + 新增 data/qwen4.5 + RELEASE_NOTES）+ **唯一源码文件 `src/models/qwen4_exp/program/program.cpp`**（NVMe write gate idle→prefill，新增 `NINFER_NVME_WRITE_GATE` 环境变量，55 行 patch 存 `ac922-ops/upstream-v4.5-program.cpp.patch`）。
- 重叠核对: 我们 12 个改动文件里 **11/12 在 v4.4 zip 与 v4.5 HEAD 逐字节相同**；唯 program.cpp 重叠 → 基线 program.cpp 为 v4.4 基+我们补丁，**缺 v4.5 hunk**。
- 重放时机: split-4 收口后（worker 正在 program.cpp 上迭代，树内有 .w4-pre-guard-fix/.w4-pre-v5/.w4-pre-v6 备份），随树态一起 rebase。dry-run: clean ✓（机械重放）

## v4.5 要点（并发 decode 改善——与我们双实例线直接相关）
- checkpoint 落盘不再等全 lane idle，随 decode 并行 → 3.5 GiB drain 不再占 GPU 页 21–144 s、不再少 ~1,500 专家驻留。
- 两条 30K 并发: 35 和 65-66 → **80 和 80 tok/s**；两条 121K 并发: 54-69 → **70-75**；500K ctx decode: 58/84 → **101/101**；24 题 decode 均值 196.1/194.9 → **199.8/199.9**；30K 会话 warm turn 1.21/1.39 → **0.91/0.87 s**。
- 我们 8191/8192 双实例（聚合 117.9）同形态 → rebase 后 prefill gate 或有同向收益（AC922 未验，NVMe tier 配置待查）。

## 基线改动面（12 文件 + 1 新增，行数 = vs v4.4 干净源）
| 文件 | 行 | 归属 |
|---|---|---|
| src/models/qwen4_exp/program/program.cpp | 323 | W4 StagePlan + guard v1–v6 迭代（含 v4.5 hunk 缺口） |
| src/models/qwen4_exp/execution/forward.cpp | 173 | W4 forward |
| src/models/qwen4_exp/load.cpp | 40 | M1 装载期 |
| src/runtime/engine/qwen4_exp_instance.cpp | 39 | M2 ctor/实例接线 |
| src/models/qwen4_exp/execution/forward.h | 25 | W4 forward |
| src/models/qwen4_exp/program/program.h | 23 | W4 program |
| src/models/qwen4_exp/model.h | 18 | M1 |
| src/core/vmm_arena.cu | 17 | W4 core guard |
| src/core/device.cu | 10 | W4 core guard |
| src/core/vmm_arena.h | 8 | W4 core guard |
| src/core/copy_batch.cpp | 6 | W4 core |
| CMakeLists.txt | 2 | **Route A**: CUDA 门控 12.8→12.4（ppc64le nvcc 12.4 封顶） |
| include/cuda_fp4.h | 新增 | 12.8 头内嵌（deps/cuda-12.8-headers 收集件） |

## 工具链（环境侧，不在树内）
- gcc-toolset-12 + nvcc 12.4（ppc64le 封顶）+ CUDA 12.8 头集 `/mnt/hp-ex900/deps/cuda-12.8-headers/`
- 构建: build3（W4-M1 全编 399 目标 0 FAILED；build-w4-m2.log）；build-hostonly 探针树

## AC922 上的操作者备份（7 个 .w4-pre-*，未入库）
device.cu.w4-pre-v5 / vmm_arena.cu.w4-pre-v5 / vmm_arena.h.w4-pre-v5 / forward.cpp.w4-pre-v5 / forward.cpp.w4-pre-v6 / program.cpp.w4-pre-guard-fix / program.cpp.w4-pre-v5

## ac922-ops/（复现 harness，来自 AC922 工作根）
serve8080-launch.sh, serve-w3-launch.sh, serve-w4-launch.sh, probe-scrub.sh, gdb-probe.gdb, bench_ninfer.py, bench_w3.py, bench_agg.py, bench_monitor.py, memscan.py, BENCH-REPORT.md, BENCH-REPORT-W3.md, BENCH-REPORT-W4.md（**部分快照**——split-4 运行中落盘）, upstream-v4.5-program.cpp.patch
