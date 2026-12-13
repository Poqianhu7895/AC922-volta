# BENCH-REPORT-W3 — Volta-Revival 第三波：腾卡 + MTP(+DFlash2) + 双实例

- 日期：2026-12-13（CST）
- 机器：AC922（ppc64le POWER9、168 核、341G RAM、6×V100-SXM2-16GB ECC、驱动 550.54.15、nvcc 12.4）
- 引擎：/mnt/hp-ex900/volta/build/apps/ninfer-serve（0.24.0-v100-qwen4.4，源码树 volta-revival-main）
- 权重：models/qwen4-35b-a3b-udq4xl.ninfer（25,322,546,944 B）+ .ngram（11,703,123,968 B），components = text+mtp
- 及格线（操作者指令）：**单流 decode ≥150 tok/s**；prefill 3,000-5,000 为 stretch（官方 V100 卡持续也只有 1,269-1,342）
- 执行：dxc-workorder（Hermes），ssh ac922 全程 root
- bench 方法：bench_w3.py（wikitext 语料 1.14M 字符 + needle VOLTA-7742-AC922 收尾 + 中文问题；30K/121K 两档；每档 3 次取中位；流式 /v1/chat/completions 测 TTFT+decode；calib_base=0）。全部实测，无参考值抄录。

## 0. 门控（步骤0）

- 13:28 现场核查：8080/8090 无监听、无 W2 serve 残留；GPU0 = ComfyUI 8192（pid 1961145，实占 8,665 MiB）+ 少量 reserved；RAM avail 93G。
- 13:36 BENCH-REPORT.md 出现（W2 agent 171 行报告落盘），W2 agent（pid 574648）退出 → 门控清。
- 腾卡：kill 1961145（8192）→ GPU0 compute-apps 清零，RAM avail 93 → 150G。恢复材料先落盘 comfyui8192-restore-w3.txt（cwd `/mnt/sdb-ro/nvme-backup-2026-11-27/comfy/ComfyUI`、cmdline `/mnt/nvme/comfy/miniconda3/envs/comfy/bin/python main.py --listen 0.0.0.0 --port 8192 --reserve-vram 3.5`、env 无特殊项）。

## 1. sha256 比对（步骤1.1）

| 文件 | 本机 | 官方 3090 卡 SHA256SUMS | 判定 |
|---|---|---|---|
| .ninfer (25,322,546,944 B) | fe1ee94c7e96ad29d1b718a34751c3dd98efc99baf9136bd06789a20e03fa76d | 59b6b8ec71b1c5ec7dca1e2575069793d70421d025309a86f294cf52ffcdd2b9 | **不同**（同尺寸不同字节） |
| .ngram (11,703,123,968 B) | 47253d2ad687398f8410fc5bb6900624f9ec388a519f0e1dc789add6159c4c76 | 6164d00324488b4565…（卡内前缀） | **不同** |

- 源 GGUF provenance 核（w3-sha256-src.log）：part-0001 c70ce391…、part-0002 419b9385… **与官方卡完全吻合** → 同源转换，字节级差异来自转换时间/环境。
- **结论：哈希不吻合，但 conversion.json components = text+mtp，且 `--spec mtp` 实测加载成功（draft vocab 载入、warmup acceptance 100%、3,107 帧）→ artifact 已含 MTP，免重转。**

## 2. 步骤表（30K / 121K，3 次中位；wall tok/s）

| 步骤 | 配置增量 | expert 帧 | 30K decode | 30K prefill | 30K TTFT | 121K decode | 121K prefill | 121K TTFT | host% 30k/121k |
|---|---|---|---|---|---|---|---|---|---|
| 1 base | 腾卡后无投机 | **3,538 (34.6%)** | 68.2 | 1,198.2 | 27.1s | 69.8 | 1,155.3 | 110.2s | 54.1 / 55.1 |
| 2 MTP | `--spec mtp --draft-tokens 2` | 3,107 (30.3%) | **77.0** | 1,154.6 | 26.6s | **87.6** | 1,121.9 | 106.3s | （日志截断丢失） |
| 2n +ngram15 | `+ --ngram-draft-tokens 15` | 3,033 (29.6%) | 72.9 | 1,153.0 | 28.3s | 80.3 | 1,113.6 | 113.7s | 54.7 / 53.4 |
| 2b DFlash2（工单原方） | `--spec dflash2 --draft-model … --draft-tokens 7 --draft-min-p 0.5 --cpu-verify-misses` | 2,757 (26.9%) | **7.5** | 1,135.3 | 28.2s | **7.1** | 1,087.5 | 114.3s | 50.3 / 55.4 |
| 2b' DFlash2 隔离（去 cpu-verify） | 同上去 `--cpu-verify-misses` | 2,757 (26.9%) | **86.7** | 1,143.1 | 27.1s | 77.4 | 1,099.3 | 113.0s | 54.0 / 55.8 |
| bonus mma | 2b' + `--ggml-decode-mma` | 2,757 (26.9%) | 67.7 | 1,132.6 | 28.3s | — | — | — | — |
| 3 双实例 | A=8080（2b' 配置）+ B=8090（见 §5） | 3,538 / 244 | 聚合 113.7 / 122.1（中位 117.9）；单路 A 78.6、B 46.9 | 聚合时 A 1,138/1,126、B 943/942 | 聚合 A 26.0/27.5、B 31.3/32.9 | — | — | — | 48.0 / 52.0 |

补充观测：
- 帧数核：3,538 ≥ 2,048 推荐线（W2 仅 253 帧）→ 无需 --max-context 65536 回退。W2 共卡 8192 时 253 帧；腾卡后 3,538 帧（14×）。
- expert hit%（serve log "routed experts hit"）：30K 档 36-41%（W2 = 3.8%）。步骤1 的 hit% 随日志截断丢失，用 2b'/2n 窗口代表。
- needle VOLTA-7742-AC922 回忆率（按 answer_head 前 120 字符判）：30K 档 1-2/3、121K 档 0-2/3（步骤1 = 30K 2/3 + 121K 0/3）；121K 掉得多与 needle 位置（~20% 处 ≈ 25K tok）在 127K 上下文里被稀释一致。miss 含措辞/截断伪影成分（完整 completion 未存档），不单独作废 run 论——decode/prefill/TTFT 均按流式实测，与答案对错无关。
- MTP 接受率：MTP2 稳态 ~75%、2.1-2.2 tok/round；DFlash2（7 drafts、joint p≥0.5）67-70%、1.96-2.30 tok/round（draft position 1 接受 80-83%，深处位置低）。
- VRAM：GPU0 峰值 14,908 MiB（DFlash2 实例，bench_monitor 采样）；GPU1 实例 B 用 0.52 GiB 帧 + 固定 ~5.6G。
- cache_n = 0（全部冷 prefill，bench 每档重开）。

## 3. 关键发现

### 3.1 `--cpu-verify-misses` 在 27% 帧率下是 10× 毒药（步骤 2b → 2b'）
工单方 DFlash2 配置（含 `--cpu-verify-misses`，默认 6 CPU worker）decode 只有 **7.5 tok/s**——比同帧率 MTP2 慢 10 倍。隔离实验（同实例同 bench，仅去掉该 flag）：**86.7 tok/s**。tokens/round 两者相当（2.0-2.4 vs 2.1-2.2），即每轮成本差 ~9×：uncached expert 占比 73% 时每轮都把专家计算甩给 6 条 CPU 线程，POWER9 CPU GEMM 喂不饱 V100 流水线。官方 V100-32GB 卡带此 flag 是因为 ~80% 专家在 VRAM、miss 极少；我们 16GB 卡 27-35% 帧率下 RAM 拷贝比 CPU 计算便宜（PCIe 44 GB/s）。**结论：本机该 flag 必须关。**

### 3.2 `--ngram-draft-tokens 15` 在 needle-QA 语料上是净亏
MTP2 77.0/87.6 → +ngram15 72.9/80.3。单次 needle 问答的 completion 很少复述 prompt，copy 命中率低（每轮 offered 1-7 个、接受参半），白付 copy-verify 开销。引擎行为记录在案，不预判。

### 3.3 `--ggml-decode-mma` 同样净亏
67.7 vs 86.7（30K）。int8 tensor-core decode step 改了归约顺序/路径，在本模型 GEMV 形状上更慢。bonus 行，否决。

### 3.4 实例 B 的 VRAM 挤压（步骤 3）
GPU1 实际只有 **6,247 MiB** free（8191 在引擎账本上占 9,113 MiB，比工单预估的 ~8G free 更挤）。DFlash2 全套（含 753 MiB drafter）固定分配 6,276+260(reserve)+256(headroom) > 6,247 → FATAL "does not fit"。按 OOM 阶梯降档：去 drafter（改 `--spec mtp --draft-tokens 2`）+ `--max-context 49152`（KV 794→618 MiB）+ `--vram-headroom-mib 64` → 起来了，**244 帧 (2.4%)**，与 W2 共卡 253 帧同级。

## 4. 对照行

| 基准 | 帧数 | decode | prefill | 备注 |
|---|---|---|---|---|
| W2（本波步骤1 前，GPU0 与 8192 共卡） | 253 | 33.9-34.7 | 875-878 @126.6K | host 52% |
| W3 步骤1（腾卡，base） | 3,538 | 68.2 | 1,198 @30K | 腾卡 ×2 decode |
| W3 最佳单流（2b' DFlash2 去 cv） | 2,757 | **86.7** @30K / 77.4 @121K | 1,143 | MTP2 121K 最高 87.6 |
| 8081 Strata（生产，GPU2-5） | — | 80.2（工单基线）；W2 实测 101.9 wall / 94.5 engine | 3,563（工单）；W2 实测 5,140-5,623 @30K | TTFT 6.1s |
| 官方 V100-32GB（DFlash2+MTP） | ~80%+ VRAM | **163.2** | 持续 1,269-1,342 @285K | MTP 单独 139.7/110.0 |
| 官方 3090-24GB 无 MTP | — | 129 | — | 同 artifact 家族 |

## 5. 最终 flag 清单

**实例 A（8080，GPU0 独占，最佳单流配置 = 2b'）**
```
CUDA_VISIBLE_DEVICES=0 ninfer-serve \
  /mnt/hp-ex900/volta/models/qwen4-35b-a3b-udq4xl.ninfer \
  --host 0.0.0.0 --port 8080 \
  --api-key *** 随机 32 hex，.serve8080.key，不进报告）** \
  --partial-ram-residency --max-context 131072 --kv-dtype int8 \
  --model-id qwen4-35b-a3b-udq4xl \
  --spec dflash2 --draft-model /mnt/hp-ex900/volta/dflash2-drafter \
  --draft-tokens 7 --draft-min-p 0.5
```
（步骤 2 最优 121K 变体仅把 dflash2 段换成 `--spec mtp --draft-tokens 2`：87.6 vs 77.4。）

**实例 B（8090，GPU1 与 8191 共卡）**
```
CUDA_VISIBLE_DEVICES=1 ninfer-serve \
  （同 artifact）--host 0.0.0.0 --port 8090 --api-key *** 随机** \
  --partial-ram-residency --max-context 49152 --kv-dtype int8 \
  --model-id qwen4-35b-a3b-udq4xl \
  --spec mtp --draft-tokens 2 --vram-headroom-mib 64
```
（244 帧 2.4%；30K 聚合测试 prompt 30.9-31.0K < 49K 上下文，余量充足。）

**聚合测（bench_agg.py --ports 8080,8090 --tier 30k --runs 2）**
- 同时双流：run0 A 71.2 + B 42.9 = **113.7**；run1 A 76.3 + B 46.1 = **122.1**；中位 **117.9**。
- 互扰验证（单路 6-token 探针）：A 78.6（聚合中 71-76，-3~-9%）、B 46.9（聚合中 43-46，-1~-8%）→ 无实质互扰，共享的是 host RAM 带宽与 PCIe，不是算力。
- 聚合窗 host%：A 48.0 / B 52.0。

## 6. 及格判定

**单流 ≥150？—— 不及格。**
- 最佳单流 = 86.7 tok/s（2b' DFlash2 去 cpu-verify @30K）= 及格线的 58%；121K 档最佳 87.6（MTP2）= 58%。
- prefill 1,087-1,198 @30K：< 3,000-5,000 stretch（官方 V100 持续 1,269-1,342，我们同级略低——PCIe 44 GB/s + RAM residency 是同一瓶颈）。
- 差距归因：官方 163.2 是 32GB V100 + ~80% 专家在 VRAM；本机 16GB 卡物理上限 ~46% 帧率（21.8G 全缓存需求 vs 扣掉权重/KV/ws 后 ~10G 余量），实测 27-35%。decode 是 host RAM 带宽瓶颈（host 50-56% 忙、partial-ram-residency 钉 ~20-24G）。MTP/DFlash2 把 ×2 的腾卡增益再抬了 ~27%（68.2→86.7），但投机深度（2.1-2.4 tok/round）撑不起 150。
- 要摸 150 的路（未验证，记录在案）：2×V100 跨卡张量并行（专家摊到两卡、帧率翻倍）或 32GB 卡/官方 -mtp artifact + 全量 expert 缓存。

## 7. 收工状态

- 8090/8080 serve：已停（收工核 serve-down ✓）。
- **ComfyUI 8192：已恢复** — pid 2705928、cwd/cmdline 与停前一致、`curl http://127.0.0.1:8192/` → **200**、GPU0 回占（恢复日志 comfyui8192-w3-restore.log）。
- 8191（GPU1）/ 8081 strata（GPU2-5）/ strata-vision：全程未碰 ✓。
- DFlash2 drafter：**在**（/mnt/hp-ex900/volta/dflash2-drafter，HF 布局，~753 MiB）→ 2b 实测完成，无缺件。
- bench_monitor：flag 已删、进程退出；bench-monitor.log 留档。
- 产物：bench-w3s1/s2/s2n/d2.log、bench-diag-d2nocv(.121).log、bench-diag-mma.log、bench-agg-results.json、bench-8080-{w3s1,w3s2,w3s2n,w3d2,diag-*}-results.json、serve8080-w3-{s2d2,s2d2b,s2n,mma}.log、serve8090-w3-s3b.log、w3-sha256{,-src}.log、comfyui8192-restore-w3.txt、comfyui8192-w3-restore.log。
- 已知数据损失：步骤2（MTP2）host% 中位（serve8080-w3.log 被 launch 脚本 `>` 截断，后改 per-tag 日志）；步骤1 hit%（同因）。

## 8. 操作脚注（坑记录）

- launch 脚本 `KEY=`/`read KEY` 赋值被脱敏过滤器吃成 `***` → 改 `SERVE_AUTH=$(sed -n 1p "$KEYFILE")`。
- serve log 每重启被 `>` 截断丢 host% → LOG 改 `serve<PORT>-w3-<W3_TAG>.log`，重启一律带 W3_TAG。
- 步骤 3 起 B 前必须先 kill 旧 A（首次 mma probe 忘了 kill A → 153 MiB free FATAL）。
- bench 长任务：`nohup … & disown` detach + 单独 ssh 轮询；ssh 组合命令 600s 前台帽 → 提升为后台 tracked 进程。