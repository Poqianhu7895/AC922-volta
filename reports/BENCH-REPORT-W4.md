# BENCH-REPORT-W4 — Qwen4-35B-A3B 双卡层切分（GPU0+GPU1 staged）

机器 dxc-Dell-Pro-Micro-QCM1250… 实为 AC922（ppc64le，168 核，341G RAM，6×V100-SXM2-16GB ECC，驱动 550.54.15，nvcc 12.4）。
模型 `qwen4-35b-a3b-udq4xl`（40 层 MoE，10,240 routed experts，PLE=第 1 层，GDN+QSA 混合注意力）。
二进制 `0.24.0-v100-qwen4.4`（569,098,336 B）。切分 `--devices 0,1 --stage-layers 20`（rank0=层 0–19，rank1=层 20–39，StageLink 互联，GPU0↔GPU1 NV2）。
日期 2026-12-13。操作机 Dell QCM1250（ssh ac922）。

## 0. TL;DR 判定

| 阶段 | 结果 |
|---|---|
| **S3 sanity** | **卡在 layer 23**（rank1 首个 QSA 注意力层）— `qsa pool keys: illegal memory access`。5 轮修复把失败点一路推深（spill 768→149→0 → geometry → OOM → layer 23），**诊断完整、最后一修未落地**。 |
| **S4 bench** | 未跑（被 S3 阻塞）。A/B/C 配方已定稿待下发。 |
| **S5 收工** | serve 停、ComfyUI 8191+8192 拉回（curl 200 验证见 §7）。 |

**及格线 ≥150 tok/s：本轮无实测（S4 未跑）。**

## 1. S3 起服射史（s3a → s3i）

| tag | 关键 flag | 结局 |
|---|---|---|
| s3a | 基线（ctx 小） | 权重 23.0 GiB OK → `initializing runtime` 88.8ms 死，**768 MiB sysmem fallback** |
| s3b | +`--partial-ram-residency` +headroom 64 | 装载 23.0→3.03 GiB，spill 768→**718**（固定分配，帧减 20 GiB 只挪 50 MiB） |
| s3c | 全驻留 headroom 64 | 实例级检查 1.3s 死「673 MiB free out of 15360」→ GPU0 14,380/979/100% 无主 |
| s3d | 重射（瞬态已退） | 过实例检查，23.0 GiB 全驻留，spill 768→**149** |
| s3e | headroom 32 + `--prefill-chunk 2048` | **仍 149**（常量，与 chunk 无关） |
| s3f | guard v2 | spill 149→**0**，5,175 帧 50.5%，`engine ready 10.3s` → warmup 170ms 抛 **`batch geometry is invalid`** |
| s3g | rows-guard v3 | 过 geometry → layer 20 **`ggml Q8_1 cast: launch: out of memory`**（deferred，GPU1 仅 281 MiB free） |
| s3h | headroom 64→**1024** | 过 OOM（1,241 MiB free）→ layer 23 **`qsa pool keys: illegal memory access`** |
| s3i | slot-swap v4 | **同 s3h**（layer 23 同点）→ v4 未命中 |

## 2. 修复账本（≤2h 预算内 5 修）

1. **guard v1**（program.cpp，5 edit 分账）：rank1 五 backing 全记同一 `allocated`（GPU0 账）→ 按 rank 分账（`guard.end(allocated − allocated_r1)`）。**768→149 MiB**。备份 `program.cpp.w4-pre-guard-fix`。
2. **guard v2**（program.cpp）：`VramBudgetSource::query()` = 裸 `cudaMemGetInfo()`（无 `cudaSetDevice`，读**当前设备**）；`guard_r1->end()` 原在 rank 块之后以 rank0 当前设备执行 → 把 card-two 的 step 记到 card-one。改为在 `ScopedDeviceRank{device_,1}` 内 `end()`。**149→0 MiB**。（Linux 无 WDDM sysmem 回退 ⇒ 149 全是读错设备的假数。）
3. **headroom 64→1024**（启动 flag）：warmup 在 layer 20（rank1）需要 arena 增长（ggml Q8_1 cast scratch），sizing 只预留了 graphs(256)+headroom(64)、**未预留 arena 增长** → GPU1 281 MiB free → deferred OOM。headroom 1024 → 1,241 MiB free → 过。
4. **rows-guard v3**（forward.cpp:790-860）：`run_front` 守卫 `end > rows_layer()`，staged 传 `end=stage_split_=20` 而 `rows_layer()=1`（PLE 在第 1 层）→ `batch geometry is invalid`。放行 `end == stage_split_`（design A：调用点拥有守卫）。**过 geometry**。
5. **slot-swap v4**（forward.cpp run_staged_back）：GDN/QSA 层路径直接解析 `rows_->slot_kv/slot_state[segment.slot]`（rank0 烘焙视图），而 `run_staged_back` 只 swap 了成员 `state_/kv_/experts_` → 临时把该 handoff slot 的 per-segment 视图交给 rank1，layers() 后还原。**未生效**（s3i 同点）。

## 3. 当前故障 — layer 23 `qsa pool keys` illegal address（诊断）

**现象**：s3h/s3i 均在 warmup 171ms、`layers/23: qsa pool keys: an illegal memory access`，经 `device.cu:440 cudaStreamSynchronize(endpoint.stream)`（rank-1 endpoint）同步浮出；engine FATAL → exit。

**定位链**：
- layer 23 = rank1 首个 **QSA 注意力层**（层 20–22 为 GDN）。GDN 20–22 或已同 fault（sticky error 在 23 的首个 check_launch 浮出）。
- QSA 路径（forward.cpp:1432-1452）读的跨卡指针：
  - `positions` / `segment.block_start_rope` / `segment_rope_[i]` —— **全是 `io_device_` 的切片**（`b.positions = Tensor(base + io.positions, …)`，program.cpp:5583/5626；`io_device_ = DeviceBuffer(plan_.bytes.io)` @1269，**rank0 的 IO buffer**）。
  - `kv.block_table` / `kv.pooled` / `slot.qsa_tails` —— `rows_->slot_kv/slot_state[segment.slot]`（v4 已交 rank1，**若 segment.slot == rt.next_slot**）。
- **P2P 探针**（device.cu:221-252，DeviceContext 多 rank ctor）：`cudaDeviceCanAccessPeer`→`cudaDeviceEnablePeerAccess`，拓扑 NV2（硬件可行）。**但有静默回退**：注释自陈「Capability without a usable mapping: fall back rather than fail outright」——enable 失败则 `peer_access_=false`，**而 forward 代码读「peer access」前并不检查 peer_access_**。
- **StageLink recv 正常**（stage_x 收到、进入 layers）⇒ IPC 映射跨卡 OK ⇒ fault 在 io_device_/slot 视图指针，不在 StageLink。

**两个候选根因**（待第四波一锤）：
- **(A) io_device_ 批张量在 GPU1 不可达**：若 `DeviceBuffer` 是 VMM（cuMemMap）且只给 GPU0 access，则 `cudaDeviceEnablePeerAccess` **不覆盖 VMM 指针**（VMM 需 `cuMemSetAccess` 逐设备）→ rank1 直读 fault；或 P2P enable 静默失败。
- **(B) segment.slot ≠ rt.next_slot**：v4 swap 错了 slot，slot 视图仍是 rank0 的（GPU0-only VMM access）。

**第四波下一步**：① 查 `DeviceBuffer` ctor 是 cudaMalloc 还是 VMM（core/arena.cpp，header 在 core/arena.h:20）；② 运行期打印 `segment.slot` vs `rt.next_slot` 与 ctor 的 `peer_access_`/peer_matrix_；③ 若 VMM → 对 io_device_ `cuMemSetAccess` 加 GPU1（或把批张量值拷到 rank1）；④ 若 P2P enable 失败 → 查 POWER9 NVLink P2P（dmesg ATS 陈迹）+ 驱动。

## 4. watch ×6 结果

| # | 项 | 结果 |
|---|---|---|
| ① | PLE 层归属（run_front guard end≤rows_layer()，K≤PLE） | **命中**——rows_layer()=1，staged end=20 撞守卫（v3 修） |
| ② | slot 烘焙两图同槽（q35 同款，理论安全） | **命中（故障点）**——`rows_->slot_*[segment.slot]` 直接解析，绕过成员 swap |
| ③ | **peer access——rank1 直读 rank0**（device.cu:221-252 开 P2P） | **命中（故障点）**——rank1 直读 rank0 io_device_/slot 视图 fault；P2P 是否真开待验 |
| ④ | n-gram 前移落码未实测 | 未测（未到 decode） |
| ⑤ | K≤PLE 守卫只在 run_front 运行时 throw | **命中**（`batch geometry is invalid`，v3 修） |
| ⑥ | wide_call()/wide_work_ staged 路径归属 | 未测（未到） |

## 5. S4 bench（pending，被 S3 阻塞）

配方定稿（官方 163.2 同款语义）：
- **A** = split + MTP2：`--spec mtp --draft-tokens 2`
- **B** = split + DFlash2：`--draft-model /mnt/hp-ex900/volta/dflash2-drafter --draft-tokens 7`，**禁 `--cpu-verify-misses`**（W3 证 10× 毒药：7.5 vs 86.7）
- **C** = DFlash2 + MTP 组合（官方 163.2 同款）
- 每配置：30K/121K × 3 中位；记单流 decode、prefill、hit%、帧数、host%、TTFT。bench 用 `bench_w3.py`（wikitext 1.14M 字符 + needle VOLTA-7742-AC922，流式 TTFT+decode，reasoning_content 剥离，timings.prompt_n，per-run 偏移）。

参考（非本轮实测）：单卡非 split 86.7@30K｜Strata 四卡 94.5（含 MTP spec4）｜官方单张 V100-32GB 163.2 / prefill 1,269–1,342。W3：base 68.2@30K / 69.8@121K；MTP2 77.0/87.6；DFlash2 无 cv 86.7/77.4；双实例聚合中位 117.9。

## 6. 坑（W4 新增）

- **SpillGuard `query()` 裸 `cudaMemGetInfo()`**：无 `cudaSetDevice`，读当前设备 → rank1 的 end() 必须在 `ScopedDeviceRank` 内。
- **headroom 要盖 warmup arena 增长**：sizing 只预留 graphs+headroom，不预留 warmup 期 arena 增长 → layer-20 Q8_1 cast scratch OOM。
- **`rows_->slot_*[segment.slot]` 直接解析绕过成员 swap**：run_staged_back swap `state_/kv_/experts_` 成员不够，GDN/QSA 路径读的是 per-slot 烘焙视图。
- **`pkill -f "build/apps/ninfer-serve"` 自匹配**：ssh 会话自身 `bash -c` cmdline 含该串 → pkill 杀了自己（exit 255，nohup 没跑）。拉回 ComfyUI 时别带 pkill 或用不撞的模式。
- **GPU0 14.4 GiB 孤儿是瞬态**：s3c 后滞留 ~25 min 自退（332 MiB），非泄漏；GPU0 reset 会 NVLink 级联拖 GPU2/Strata → 弃 reset 走需求侧。
- **router 守门（main.cpp:163-175）四射均未拦** split 直起。

## 7. S5 收工验证

- ninfer-serve：s3i FATAL 自退（`exiting in 5s`），pgrep 无残留 ✓。
- ComfyUI 拉回（cmdline/cwd 原样，见 `comfyui-w4-restore.txt`）：
  - **8192**（pid 3070019）：无 CVD（GPU0），`--reserve-vram 3.5`，log `comfyui8192-w4-restore.log`。
  - **8191**（pid 3070022）：`CUDA_VISIBLE_DEVICES=1` + `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`（GPU1），log `comfyui8191-w4-restore.log`。
  - cwd 均 `/mnt/sdb-ro/nvme-backup-2026-11-27/comfy/ComfyUI`。
  - **curl 200 验证：8191 → 200 ✓｜8192 → 200 ✓**（两 restore log 均 "To see the GUI go to: http://0.0.0.0:819x"）。
- 自设备份：`program.cpp.w4-pre-guard-fix`；补丁 `/tmp/patch_w4_guard{,2,3,4}.py` + 本地 `cache/scratch/`。
- 日志：`serve8080-w4{.start,-s3b..-s3i}.log`。

## 8. 收工状态（23:3x CST）

- GPU0 332 MiB / GPU1 1,626 MiB（ComfyUI 加载前基线）；GPU2-5 Strata 8081 生产（`strata-atomicchat-8081.service`，未碰）。
- 游离 `ninfer_context_store_test`（12:16 起，CPU-only，良性，未碰）。
- 源码改动（均带锚计数校验）：program.cpp（guard v1+v2）、forward.cpp（rows-guard v3 + slot-swap v4）。