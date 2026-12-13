# W4 第三波收工笔记 — S3 sanity（staged 首跑）+ 诊断

2026-12-13 21:26→23:35 CST。详表见 `/mnt/hp-ex900/volta/BENCH-REPORT-W4.md`。此页只记「下一波要知道的」。

## 现状一句话

staged 双卡（devices 0,1 / stage-layers 20 / ctx 8192 / headroom 1024）**装载全绿、engine ready 10.3s、5,175 帧**，warmup 推进到 **layer 23（rank1 首个 QSA 层）** 抛 `qsa pool keys: illegal memory access`。S4 被阻。ComfyUI 8191/8192 已拉回（curl 200）。

## 已落地的 4 个修复（都在源码里，已编译验证）

- **program.cpp guard v1**（5 edit 分账）：rank1 五 backing 按 rank 分账。spill 768→149。备份 `program.cpp.w4-pre-guard-fix`。
- **program.cpp guard v2**：`guard_r1->end()` 移进 `ScopedDeviceRank{device_,1}`。根因 `VramBudgetSource::query()` 裸 `cudaMemGetInfo()` 读当前设备。spill 149→0。
- **forward.cpp rows-guard v3**（@790-860）：放行 `end == stage_split_`（PLE 在第 1 层，rows_layer()=1）。过 `batch geometry invalid`。
- **forward.cpp slot-swap v4**（run_staged_back @1027-1029）：临时把 `rows_->slot_*[slot]` 交给 rank1，layers() 后还原。**未生效**（见下）。
- 启动 flag：**headroom 1024**（盖 warmup arena 增长；64 时 layer-20 Q8_1 cast deferred OOM）。

## 下一波第一锤（layer 23 IMA）

故障指针两类，都在 rank0：
1. **批张量**：`positions`/`block_start_rope`/`segment_rope_` 全是 `io_device_`（`DeviceBuffer(plan_.bytes.io)`，program.cpp:1269，rank0 IO buffer）切片。批构造 @5583/5626 `Tensor(base + io.positions,…)`。
2. **slot 视图**：`rows_->slot_kv/slot_state[segment.slot]`（v4 已交 rank1，前提是 segment.slot==rt.next_slot）。

P2P 探针在 device.cu:221-252（ctor，NV2 拓扑硬件可行），**但有静默回退**（enable 失败 → peer_access_=false，forward 读前不查）。StageLink recv 正常 ⇒ IPC 跨卡 OK ⇒ fault 在 io/slot 指针。

**两个候选**：
- (A) `DeviceBuffer` 若是 VMM 且只给 GPU0 access → `cudaDeviceEnablePeerAccess` 不覆盖 VMM（需 `cuMemSetAccess`）→ rank1 直读 fault；或 P2P enable 静默失败。
- (B) segment.slot ≠ rt.next_slot → v4 swap 错 slot。

**查**：① `DeviceBuffer` ctor（core/arena.cpp，header core/arena.h:20）cudaMalloc vs VMM；② 运行期打印 segment.slot vs rt.next_slot + ctor 的 peer_access_/peer_matrix_；③ VMM 则 io_device_ cuMemSetAccess 加 GPU1（或批张量拷到 rank1）；④ P2P enable 失败则查 POWER9 NVLink（dmesg ATS 陈迹）+ 驱动。

## watch ×6 终态

① PLE 归属 **命中**（v3）｜② slot 烘焙 **命中=故障点**｜③ P2P 直读 **命中=故障点**｜④ n-gram 前移 未测｜⑤ K≤PLE 守卫 **命中**（v3）｜⑥ wide_call staged 未测。

## 坑（别重踩）

- `pkill -f "build/apps/ninfer-serve"` **自匹配 ssh 会话**（bash -c cmdline 含该串）→ exit 255、nohup 没跑。拉回别带 pkill。
- ComfyUI 拉回：8192 无 CVD（GPU0）；8191 `CUDA_VISIBLE_DEVICES=1` + `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`（GPU1）；cwd `/mnt/sdb-ro/nvme-backup-2026-11-27/comfy/ComfyUI`；`setsid nohup … </dev/null > log 2>&1 &`。
- GPU0 14.4 GiB 孤儿=瞬态（~25 min 自退）；GPU0 reset 会 NVLink 级联拖 GPU2/Strata → 弃 reset。
- headroom 盖 warmup arena 增长，不止 graphs。
- 补丁脚本：`/tmp/patch_w4_guard{,2,3,4}.py` + 本地 `cache/scratch/`。射史日志 `serve8080-w4-s3{b..i}.log`。

## S4 待下发（配方定稿）

A=`--spec mtp --draft-tokens 2`｜B=`--draft-model /mnt/hp-ex900/volta/dflash2-drafter --draft-tokens 7`（禁 --cpu-verify-misses）｜C=B+MTP 组合。bench_w3.py，30K/121K×3 中位。及格线 ≥150 tok/s。每配置即时 append BENCH-REPORT-W4.md。