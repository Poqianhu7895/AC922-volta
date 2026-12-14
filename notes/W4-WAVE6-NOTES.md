# W4-WAVE6-NOTES — v14 corruption fix + 长档复测 + 并发归因 + write-gate 对照

日期 2026-12-14 · AC922 (4×V100, ppc64le) · ninfer-serve / volta-revival 自研栈
操作侧 Dell `dxc-Dell-Pro-Micro-QCM1250` → `ssh ac922` = root@192.168.8.201，工作区 `/mnt/hp-ex900/volta/`。

---

## 0. 执行摘要

- **内容级 corruption（split 路径专属）** 在 wave-6 定位到 **CUDA graph capture/replay 路径专属**：
  eager（`--no-cuda-graph`）needle **30/30 满分**，graph 开启则 **0/30 + TheTheThe**。
- **v14 = 两个补丁**：① `zero_lane_state()` rank-1 memset（破 30K 2-token EOS 墙）；② StageLink `.slots 2→1`（handoff 固定 slot-0）。
- **两轮修法均未在 graph-on 下修好内容**（slots=1 编成实测仍 corrupt）⇒ 根因收窄到 **graph bake 的内容本身**（候选：`[stage-recv]` residual 交接 skip-wait）。
- **常驻裁决 = v14-slots1 + `--no-cuda-graph`**（唯一已知 30/30）。graph 修法（183 tok/s）列为 follow-up。
- **代价 decode 专属**：graph-off 单流 ~50 vs graph-on ~180（≈3.6×），prefill 完好（1249–1524 全档）；并发下 graph-off 反赢（4 流聚合 203 vs graph-on 推算 ~88）。
- **W6-4 归因**：并发塌缩 = CUDA graph replay 伪影（eager scaling 2.0/4.0 完美线性、needle 全中）。
- **W6-5**：write-gate 2 流 2K 无可测影响（on/off 聚合均 ~102）。
- 常驻终态：pid 3708855（w6ng14，v14-slots1 + no-graph + 默认 prefill gate）。

---

## 1. W6-0 前置（实查态）

- 8080 常驻 = serve pid **3526072**（NC 裸配 v13g），log `serve8080-w4-serveup.log`，ready 10.9 s。
- GPU0 14110 / GPU1 14649 MiB（+ Strata context 残留 332/1627 = 预期态）。
- 8191/8192 ComfyUI 无 listener（INACTIVE，evac 存档 `comfyui-w4-evac.txt`）→ 不拉回。
- GPU2-5 = Strata 8081 + 8088 octop：不碰不重启。
- 备份 `build/apps/ninfer-serve-v13g.bak` = `bfa91bce2d0f7d69d8e912ea7d6d042e`（569,100,064 B）。
- 现场快照 `pre-serve-w6.txt`。
- key 纪律：生效 key = 字面 `***`（在 serve cmdline；`.serve8080.key` 从未被读）。
- 模型 id = `qwen4-35B-A3B-udq4xl`（大小写敏感，从 `/v1/models` 动态取）。

---

## 2. W6-1 v14 编码 + 重编

### 补丁 ①（round-1）— `zero_lane_state()` rank-1 memset
文件 `models/qwen4_exp/program/program.cpp` `zero_lane_state()`（:3901/:3912）。
- 原状：只 memset rank-0 的 `state_backing_`（按 `plan_.sections`）。
- 缺陷：`state_backing_r1_`（:1410）构造时**无 `.fill(0)`**（对比 `kv_backing_r1_` :1422 有），rank-1 back-half 的 state 是脏内存。
- 修法：rank0 循环后追加 rank1 循环，对 `plan_.sections_r1` 逐 section 在 `state_backing_r1_` 上
  `memset(backing + section.at + cur_*section.bytes)`（`device_.stream`）。
- 源 md5 `4561f756…` → `59198d4d…`。
- **效果**：破掉 30K 2-token EOS 墙（run0/1 完整解码 256 tok @179.4）——但 graph-on 内容仍 corrupt（needle 0/30）。

### 补丁 ②（round-2）— StageLink `.slots 2→1`
文件 `program.cpp:1796`（StageLink ctor，`StageLinkOptions`）。
- 字面 `.slots      = 2};` → `.slots      = 1};`（唯一匹配，`assert n==1`）。
- 动机：handoff slot 在 0/1 轮转，rows ring 只有 1 → slot=1 轮 `rows_slot_ok=0`，swap 块跳过 → QSA 读错视图。
- **实测**：`next_slot` 恒 0、`rows_ok=1` 全 12 次（swap 每轮触发）——**graph-on 仍 corrupt** ⇒ 此修法否证（见 §3）。

### 构建
- ninja 目录 `/mnt/hp-ex900/volta/build/`（与源码 `volta-revival-main/` 同级）。
- 定向 `ninja -C build ninfer-serve -j24`（全量撞 stale `ninfer-multi-gpu-probe` 的 `device.cu.o` + nvcc 缺 `<span>`，不计编败轮）。
- build log `build-w6-slots1.log`。
- **v14-slots1 = 569,100,064 B / md5 `c18dce0a399820bfac9cf1a583e106ab`**。

### 二进制三态（回滚保险）
| 文件 | 含义 | md5 |
|---|---|---|
| `ninfer-serve-v13g.bak` | v13g 基线 | `bfa91bce2d0f7d69d8e912ea7d6d042e` |
| `ninfer-serve-v14-slots2.bak` | v14 round-1（slots=2） | `d5f5b9c9f6a2a16875a85fcf6b383efd` |
| `ninfer-serve`（当前） | v14-slots1（round-2） | `c18dce0a399820bfac9cf1a583e106ab` |

---

## 3. W6-2 corruption 探针 + 根因链

### pid 链（六次重启）
3526072（serveup/v13g）→ 3577850（w6v14 首起，VRAM 竞态 FATAL）→ 3579018（w6v14 graph-on）→
3602310（w6ng graph-off）→ 3616672（w6fg flag-on）→ 3651140（w6sl1 slots=1 graph-on）→ 3673199（w6ng14 slots=1 graph-off）→
3702586（w6ng14-goff，gate=never，W6-5 对照）→ **3708855（w6ng14，默认 prefill，常驻）**。

### 判别矩阵
| 实例 | 二进制 | graph | 额外 flag | needle30 | TheTheThe |
|---|---|---|---|---|---|
| serveup | v13g | on | — | 0/30 | ×85/run |
| w6v14 | v14 slots2 | on | — | 0/30 | ×85/run |
| **w6ng** | v14 slots2 | **off** | `--no-cuda-graph` | **30/30** | **0** |
| w6fg | v14 slots2 | on | `--ngram-flag-wait` | 4问全废 | ×21/32/21 |
| w6sl1 | v14 slots1 | on | — | 4问全废 | ×21/32/21 |
| **w6ng14** | v14 slots1 | **off** | `--no-cuda-graph` | **30/30（本波复测）** | **0** |

### 根因链（收敛过程）
1. `run_decode_round()` 每轮 `slot = rt.next_slot`；StageLink `.slots=2` = 残差双缓冲，rows ring 大小 **1**。
2. `run_staged_back`：swap(state_/kv_ ↔ rank1 视图) → back 层 → 取消 swap；swap 块（forward.cpp:1145-1173）把成员写进 `rows_->slot_*(slot)`（受 `rows_slot_ok` 限）。
3. **QSA（forward.cpp:2050/2300）不经 segments 守卫**，读 `rows_->slot_kv[batch.slots[b]]`；`batch.slots[b]=lanes[b]≡0` ⇒ 恒索引 ring[0]。
4. 旧解释：slot=1 轮 `rows_slot_ok=0` → swap 跳过 → ring[0] 留持久化视图 → QSA 读错 → graph 在 slot=1 捕获 bake 错视图。
5. **slots=1 否证**：`.slots 2→1` 后 next_slot 恒 0、rows_ok=1 全 12 次（swap 每轮写 ring[0]=rank-1 视图），QSA 应读对——**graph-on 仍 corrupt**。⇒ QSA 视图/slot 错配理论死掉。
6. **`[stage-recv] skip wait`**：graph-on 实例 2 行、graph-off 0 行。`core/stage_link.cu` recv：`filled_capture[piece] != capture_id(to_stream)` 时跳过 `wait_filled`（跨 capture 事件 wait 会 cudaErrorInvalidValue）。作者注释称「per-round synchronize 保证 payload 已在槽内」⇒ 文档为安全，但 graph corrupt / eager 干净与之矛盾。
7. **剩余候选**：graph bake 的内容本身——最可疑是 residual 交接（rt.forward/rt.back）的 skip-wait 丢了跨 GPU 排序（front D2H vs back H2D 若在不同 stream 则竞态）。修法需动 `stage_link.cu` capture-id 记账（深手术），无现成 flag。

### 修法阶梯（已尽）
- ① `zero_lane_state` rank1 memset（round-1）：破 EOS 墙，未修内容。
- ② `.slots 2→1`（round-2）：否证。
- ③ **常驻 `--no-cuda-graph`**：唯一 30/30。✔ 采用。
- ④（follow-up）stage_link residual 排序修法。

### 探针纪律
- 模型全走 **reasoning_content** 流（"TheTheThe" = corruption），探针数 reasoning deltas（serve-up 实踩）。
- 模型 id 从 `/v1/models` 动态取（大小写敏感）。
- 脚本 `/mnt/hp-ex900/volta/{w6-probe.py, w6-needle30.py}`。

---

## 4. W6-3 bench 复测（no-graph v14-slots1）

> harness：2K/8K = `w4-conc-bench.py --streams 1`；30K/121K = `bench_w3.py`。calib 守卫内置。
> 回归守卫 ≥150（graph-on W4 头条 2K 180.2 / 8K 178.0）。

| tier | decode tok/s | prefill tok/s | TTFT | needle | 备注 |
|---|---|---|---|---|---|
| 2K  | 51.2 | 1249.8 | 1.56 s | 1/1 | finish stop，答案「vault code 是 VOLTA-7742-AC922」干净 |
| 8K  | 50.6 | 1464.6 | 5.15 s | 1/1 | finish stop，答案干净 |
| 30K | 50.0 | 1524.8 | 21.0 s | — | EOS 墙已破（engine decode 49.5） |
| 121K| 49.0 | 1442.3 | 87.5 s | — | **121K 首次落数**（engine decode 48.2） |

- **回归守卫 ≥150：每流口径 FAIL**（~50 vs graph-on 180.2/178.0/183.4）——但这是 graph-off 固有代价，非回归 bug（聚合口径见 §5）。
- **代价 decode 专属**：graph-off 惩罚 = kernel launch（decode launch-bound）；prefill compute-bound 完好（1249–1524 全档，prefill 参考 1474.3/1427.3 同量级）。
- needle30（30K ×30）：**30/30 hit、TheTheThe 0、dec_med 50.2**。

---

## 5. W6-4 并发归因

- 现象（graph-on 时代）：每流恒定 21-24 tok/s（2K/8K 同值），步时 46-47 ms vs 单流 5.5 ms；batch 2.00/4.00 实锤；效率比 0.26/0.47× 负缩放；host 3-4% 排除 NVMe。
- 实验（零重编、零重启，直接 scaling 扫描，w6ng14 = no-graph）：

| streams | per-stream decode | aggregate | scale_ratio | needle |
|---|---|---|---|---|
| 1 | 51.2 | 51.2 | 1.0 | 1/1 |
| 2 | 51.2/50.7、51.3/51.3、51.3/51.3 | 101.9/102.6/102.6 | **2.0** | 2/2 |
| 4 | 50.7 ×4 | 202.7/203.2 | **4.0** | 4/4 |

- **结论：并发塌缩 = CUDA graph replay 伪影**。eager（no-graph）下每流步时与 batch 大小无关（恒 ~51），scale_ratio 2.0/4.0 完美线性、needle 全中 ⇒ batch 内无 per-rank / 同步退化。
- graph-on 每流 21-24 ×4 ≈ 88 聚合 < graph-off 203 ⇒ **常驻 graph-off 在并发下净胜 ~2.3×**（单流 51 vs 183 的代价被并发放大回来）。
- 任务书 W6-4 四实验（双实例隔离 / NVLink 同步点 / graph capture 观察 / 步时分布）全部作废——两个最便宜实验即完成归因。

## 6. W6-5 write-gate 对照

- v4.5 hunk（env `NINFER_NVME_WRITE_GATE`）。实现 `program.cpp:4310 write_gate_mode()`，**function-local static ⇒ 改 gate 必重启 serve**。三模式 `prefill`(默认/on)/`idle`(pre-4.5)/`never`(off)。gate 在 `nvme_==nullptr` 时空转——本波 expert cache NVMe-backed（4627 frames / 9.92 GiB）⇒ gate 生效。launcher 无 export/NINFER_ 行 ⇒ env 前缀透传。
- 2 流 2K ×3 runs，gate on（prefill，常驻默认）vs off（never，重启带 `NINFER_NVME_WRITE_GATE=never`）：

| gate | per-stream decode | aggregate | scale_ratio | needle |
|---|---|---|---|---|
| on (prefill) | 51.2/50.7、51.3/51.3、51.3/51.3 | 101.9/102.6/102.6 | 2.0 | 2/2 |
| off (never) | 51.4/50.9、51.5/51.2、51.4/51.4 | 102.3/102.7/102.8 | 2.0 | 2/2 |

- **结论：2 流 2K 下 write-gate 无可测影响**（aggregate ~102 两侧相同）。gate 的价值在 30K 并发（上游参照 35/65→80/80，prefill NVMe 写与 n-gram 读竞争）——本波未跑 30K 并发对照（仅参照）。
- 机制备注：engine 启动后 **scrub `--api-key` from process memory**（bench_w3:131 注释），`ps` 只见 3 字符 stub；真 key 在 `.serve8080.key`（launcher 每次重写），bench 脚本直接读它。

---

## 7. 回滚方法

```
# 回滚 v13g（graph-on 基线）
cd /mnt/hp-ex900/volta
cp build/apps/ninfer-serve-v13g.bak build/apps/ninfer-serve
# 或回滚 v14 round-1
cp build/apps/ninfer-serve-v14-slots2.bak build/apps/ninfer-serve
# 重启（精确 pid + VRAM 等待环）
PID=$(ss -tlnp | grep ':8080' | grep -oP 'pid=\K[0-9]+')
kill $PID
for i in $(seq 30); do ss -tlnp|grep -q ':8080' || break; sleep 2; done
for i in $(seq 30); do V=$(nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits|tr -d ' '); [ $V -lt 2000 ] && break; sleep 2; done
W4_CTX=131072 ./serve-w4-launch.sh <label> --vram-headroom-mib 1024 --device-state-slots 1 [--no-cuda-graph]
```
- **重启纪律**：kill 后须同时等端口释放 + GPU0 VRAM `< 2000` MiB（否则驱动 sysmem 回退 274 MiB → FATAL `free VRAM and start again`）。

---

## 8. 关键哈希 / 指针

- v14-slots1 `c18dce0a399820bfac9cf1a583e106ab`；v14-slots2 `d5f5b9c9f6a2a16875a85fcf6b383efd`；v13g `bfa91bce2d0f7d69d8e912ea7d6d042e`（均 569,100,064 B）。
- 指针：`kv_base_r1=0x7ff7e0000000`、`r1_block_tables=0x820000000`、vmm=1、peer=set。
- `[stage-recv]` 四实例：w6ng=0；w6v14=2（slot=1）；w6fg=2（slot=1）；w6sl1=2（slot=0）。

---

## 9. 收工补记（14:51–15:2x）：wrap-gon 复证 + 常驻被换 + push/release 交接

### 9.1 常驻被换事件（操作方侧，14:51）
- 14:51:03 — graph-off 常驻 **3708855**（13:05 起，13:09 探针 4 绿后一直干净）log 尾 `server stopped`（优雅停，最后 req#4 done 13:09:30）。
- 14:51:05 — 操作方起 **w6wrap-gon**（pid **3792568**，PPID 1 nohup）：**同一 v14-slots1 二进制**（md5 `c18dce0a…` ✓、mtime 11:43:20 未变、`/proc/exe` link 活 ⇒ 无重编无偷换），NC 裸配，**graph-ON**（无 `--no-cuda-graph`），key 字面 `***`，env 仅 `W4_CTX=131072`；log `serve8080-w4-w6wrap-gon.log`。
- 操作方 needle30（`w6-needle30-wrap-gon.log`）：**0/30 hit、TheTheThe 30/30（每条 ×85）、comp 256 finish=length、dec_med 183.7** ⇒ graph-on corruption 在**终版二进制**上复证（w6sl1 结果复现）；eager 对照（12:26 30/30 + 13:09 探针全绿）不受影响。

### 9.2 探针事件定性（自探针 14:52:21–24 = graph 签名，非退化）
- w6-probe 四题全 TheTheThe/`1111…`、finish=length、tokens=0 → 一度疑似长跑退化。
- 定性：**wrap-gon serve 的 req#1–4 正是该探针**（prompt 27/35/32/38、max 64/96/64/64、decode 177–191 tok/s、14:52:21–24）——旧 serve listener 14:51:03 已关，探针打到的是**新 graph-on serve**。
- ⇒ TheTheThe ×4 = graph-on 签名（decode 177–191 = graph 速度佐证）；**非 eager 回归、非垂死 serve 残留**。
- dmesg 4× Xid 31（MMU fault）：fault 时间戳 ≤629307 s vs uptime 678210 s ⇒ **≥13.6 h 前（崩溃时代旧账）**，red herring 关闭。
- **操作方 V-2 no-graph 拉回（15:10:23）**：停 wrap-gon（3792568，log 终笔 15:08）→ 起 **w6wrap-ng**（pid **3807613**，`--no-cuda-graph`，同 v14 NC 裸配）——**操作方亲自执行 W6-6.1 裁决**（eager 常驻）；四题探针 decode 50.8 tok/s、finish=stop（eager 签名）于 15:10:2x，15:10:34 起 idle。**归档时 :8080 = 3807613（graph-off，正确配置）**；pid 链 +2：3708855 → 3792568 → 3807613。操作方 wrap campaign 文件（baseline/V-2 cmdline 记录、pre-serve 快照、wrap-ng log、needle30 json ×2）随补记一并入库（16 文件）；secrets 重扫（真 key `grep -rlF` 全 repo）**零命中** ✓。

### 9.3 Push（等用户 — unattended 审批门）
- 本地 main = `8c547c4`（62 文件，14:30:55）+ **W6 补记 commit**（本节 + wrap-gon logs）；远端 main = `f0b41e4`（split-5 closeout）。
- `git push` 被 approvals 门拦（本 turn 由 tar 后台通知启动 → unattended；"leave the push for the user"）。
- 用户命令：
  ```
  cd /media/dxc/System1/ac922-volta/repo && TOK=$(gh auth token) && git push "https://x-access-token:***" main
  gh api repos/Poqianhu7895/AC922-volta/commits/main --jq .sha   # 应为补记 SHA
  ```

### 9.4 Release 资产换（等用户 — 同门；四资产现全在）
| 资产 | asset id | 现值（v13g 时代） | 换为 | md5 | size |
|---|---|---|---|---|---|
| ninfer-serve | 877090494 | 569,100,064 | **v14** | `c18dce0a399820bfac9cf1a583e106ab` | 569,100,064 |
| build-full.tar.gz | 877090490 | 1,091,709,107 | **新 tar** | `6a35913cfc6c83abdf8dc305476eb2f1` | 1,516,862,260（gzip -t OK） |
| ninfer / ninfer-perplexity | 875691853 / 875691854 | 未变 | **不换** | — | — |

- 用户命令（release id **480656839**，tag `ac922-volta-build-v0.24.0`）：
  ```
  S=/media/dxc/System1/ac922-volta
  gh api -X DELETE repos/Poqianhu7895/AC922-volta/releases/assets/877090494
  gh api -X DELETE repos/Poqianhu7895/AC922-volta/releases/assets/877090490
  gh release upload ac922-volta-build-v0.24.0 $S/binaries/ninfer-serve $S/build-full.tar.gz -R Poqianhu7895/AC922-volta
  gh api -X PATCH repos/Poqianhu7895/AC922-volta/releases/480656839 -F body=@$S/RELEASE-NOTES.md   # 正文 v13g#2 → v14#3
  gh api repos/Poqianhu7895/AC922-volta/releases/tags/ac922-volta-build-v0.24.0 --jq '.assets[]|(.id|tostring)+" "+.name+" "+(.size|tostring)'
  ```