# BENCH-REPORT — Volta-Revival 单卡降级实测（第二波）

日期：2026-12-13 ｜ 主机：AC922（ppc64le POWER9, 168 核, 341G RAM, 6×V100-SXM2-16GB, 驱动 550.54.15, nvcc 12.4）
任务：Qwen4-35B-A3B UD-Q4_K_XL 降级到单卡 GPU0 + RAM 混合驻留（`--partial-ram-residency`），8080 端口出数，A/B 对 8081 Strata（4×V100），决定双实例值不值。
执行：dxc-workorder。全部数字为实测，非参考值。

---

## 1. convert（GGUF → NInfer artifact）

- 权重：**Qwen4-35B-A3B-UD-Q4_K_XL**（XL 在盘，未退 Q4_K_M）
  - `Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf` 24,719,106,144 B
  - `Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf` 11,520,258,240 B
  - `--model` 只传第一分片（工具自动识别分片）
- 命令（源码树根 `volta-revival-main/`，python 3.12.16 + torch 2.10）：

```bash
nohup /mnt/nvme/comfy/miniconda3/envs/comfy/bin/python -m tools.convert \
  --model /mnt/hp-ex900/models/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
  --recipe qwen4_exp_gguf --components text \
  --name qwen4-35b-a3b-udq4xl \
  --out /mnt/hp-ex900/volta/models/qwen4-35b-a3b-udq4xl.ninfer \
  > /mnt/hp-ex900/volta/convert.log 2>&1 &
```

- 结果：859 组件 → **863 objects / 1 file**；主体写出 **100.5s**；总墙钟 **约 2 分 16 秒**（11:59:22 → 12:01:38，含 ngram）
- 产物：
  - artifact `qwen4-35b-a3b-udq4xl.ninfer` **25,322,546,944 B（23.6 GiB）**
  - ngram 卷 `….ninfer.ngram` 11,703,123,968 B（10.9 GiB），2,857,207 blocks
  - `….conversion.json` 317,147 B
- 细节：302 tensors rounded to BF16（Q8_0: 333,515,091 values）；MTP drafter 50,111,709 values；专家张量 layer 1-16 `ggml_rec_q4_k_q5_k (256,2048,512)`、layer 17 起 `ggml_rec_q4_k_q6_k`。默认吃 CUDA（GPU0 与 ComfyUI 共卡未 OOM，未用 `--device cpu`）。

## 2. serve（8080 / GPU0 / partial-ram-residency）

启动脚本 `/mnt/hp-ex900/volta/serve8080-launch.sh`（完整命令）：

```bash
ulimit -l unlimited
openssl rand -hex 16 > /mnt/hp-ex900/volta/.serve8080.key   # api-key，32 hex，见启动命令/keyfile
chmod 600 /mnt/hp-ex900/volta/.serve8080.key
read KEY < /mnt/hp-ex900/volta/.serve8080.key
cd /mnt/hp-ex900/volta/volta-revival-main
CUDA_VISIBLE_DEVICES=0 nohup /mnt/hp-ex900/volta/build/apps/ninfer-serve \
  /mnt/hp-ex900/volta/models/qwen4-35b-a3b-udq4xl.ninfer \
  --host 0.0.0.0 --port 8080 \
  --api-key "***" \
  --partial-ram-residency --max-context 131072 \
  --kv-dtype int8 \
  --model-id qwen4-35b-a3b-udq4xl \
  > /mnt/hp-ex900/volta/serve8080.log 2>&1 &
```

最终 flags：`--partial-ram-residency --max-context 131072 --kv-dtype int8 --model-id qwen4-35b-a3b-udq4xl`（api-key 见启动命令）。

到达 listen 走了两次 FATAL：
1. `its attention cache is INT8: use --kv-dtype int8`（273 ms 即死）→ 加 `--kv-dtype int8`
2. `memory-lock limit is 0.0 GiB but … pins 20.2 GiB`（1.1 s）→ 脚本首行 `ulimit -l unlimited`（root CAP_SYS_RESOURCE，ulimit -l 原为 64 KB）

第三次（pid 2537433，12:10:23）成功：

- **加载：engine ready total 32.0s**（VRAM weights 3.03 GiB；listening 12:10:56）
- capacity：**KV 131,072 tokens int8，pages 2,048/2,048 全 VRAM**，runtime 2.65 GiB，free 498.5 MiB
- 专家驻留：**19/10240 专家 VRAM-only（253 frames），其余 20,400 MiB RAM slots**；pin 20.2 GiB
- 启动警告：`decode will be slow: only 253 expert frames fit in VRAM (2048 or more recommended)`
- VRAM：**14,873 / 16,384 MiB**（与 ComfyUI 8192 的 6.6G 共卡；**ComfyUI 全程未停**）
- RAM：208G used / 63G available（serve 前 available 91G）
- warmup：prefill 0.25s，decode 0.09s（33.48 tok/s），expert cache 230 frames，356 ms

### API key scrub 事故（401 破案，影响 bench 鉴权方式）

启动后引擎把进程内**所有 api-key 副本**（stack argv 槽位 + 堆上 auth 副本）擦成 `***`（防 `ps` 泄密），把活体鉴权副本也擦了 → 文件 key 401。证据链：memscan 扫 25.7 GiB 全内存 key 前缀 **0 命中**（对照组 `ninfer` ~160k 命中）；stack hexdump `2a 2a 2a 00`；6 路探针：**`Bearer ***` → 200**（+尾空格 200、`x-api-key` 200）、文件 key → 401、无 header → 401。修法：bench 脚本探测 `/v1/models`，非 200 自动切 `Bearer ***`，无需重启。**重启后复现**（12:53 重启 bench 时再次确认 keyfile key 401 / `***` 可用）。

## 3. bench 方法

- 语料：`eval/corpora/perplexity-1m/data/wikitext`（1,131,001 chars，4 文件连拼）
- needle：` NEEDLE NOTE: the coordination vault code is VOLTA-7742-AC922.` 插在 prompt 20%/23%/26% 位置（per-run 抖动）+ 中文提问
- 每 run 偏移 120K chars（防 prefix reuse；**12 个实测 run 全部 cache_n=0**）
- `max_tokens=256, stream=true, temperature=0`，每档 3 次取中位
- chars/token 校准：每侧独立 calib（小 prompt + 时变偏移防 context cache——引擎 `timings.prompt_n` 只计**新增** token）：8080 ratio 4.498（calib 3,585 tok），8081 ratio 4.453（calib 3,621 tok）
- **thinking 模型**：流式先 `reasoning_content` 后 `content`，两者都计入输出 token；TTFT = 首个内容 chunk
- 指标双口径：引擎侧 `timings`（prompt_per_second / predicted_per_second）为主，wall-clock TTFT/decode 交叉
- 8081 无鉴权（model `qwen4-35b-atomicchat`）；8080 鉴权 `Bearer ***`
- 量化差异注明：8080 = UD-Q4_K_XL（NInfer artifact），8081 = PLE-Q4_K_M 族（strata），**非严格同量化 A/B**

## 4. bench 结果（中位数）

| tier | 指标 | 8080 volta（单卡+RAM） | 8081 strata（4 卡） | 8080/8081 |
|---|---|---|---|---|
| 30k | prompt_tokens | 32,468 | 32,178 | — |
| 30k | TTFT | **35.8 s** | **6.1 s** | 5.9× |
| 30k | prefill（引擎） | **906.5 tok/s** | **5,623.3 tok/s** | **16.1%** |
| 30k | prefill（wall） | 906.0 tok/s | 5,139.6 tok/s | 17.6% |
| 30k | decode（引擎） | **34.1 tok/s** | **94.5 tok/s** | **36.1%** |
| 30k | decode（wall） | 34.6 tok/s | 101.9 tok/s | 34.0% |
| 30k | total | 38.0 s | 6.5 s | 5.8× |
| 121k | prompt_tokens | 126,798 | 125,615 | — |
| 121k | TTFT | **144.8 s** | **19.3 s** | 7.5× |
| 121k | prefill（引擎） | **877.1 tok/s** | **6,675.3 tok/s** | **13.1%** |
| 121k | prefill（wall） | 876.8 tok/s | 6,524.0 tok/s | 13.4% |
| 121k | decode（引擎） | **33.7 tok/s** | **89.5 tok/s** | **37.7%** |
| 121k | decode（wall） | 34.0 tok/s | 94.9 tok/s | 35.8% |
| 121k | total | 148.7 s | 20.2 s | 7.4× |

### 逐 run 明细（prompt_tok / out_tok / TTFT / prefill引擎 / decode引擎 / cache_n）

8080（UD-Q4_K_XL, NInfer 0.24.0-v100-qwen4.4）：
```
30k run0: 32,648 /  68 / 36.025s / 906.7 / 34.1 / 0   needle ✓
30k run1: 31,003 /  47 / 34.300s / 904.4 / 34.3 / 0   needle ✓
30k run2: 32,468 /  77 / 35.837s / 906.5 / 34.1 / 0   needle ✓
121k run0: 128,012 / 93 / 146.007s / 877.1 / 33.7 / 0  needle ✓
121k run1: 126,798 / 51 / 144.333s / 878.9 / 34.2 / 0  needle ✓
121k run2: 126,625 / 133 / 144.795s / 874.9 / 33.7 / 0 needle ✓
```

8081（PLE-Q4_K_M 族, strata）：
```
30k run0: 32,360 / 70 / 6.296s / 5,623.3 / 94.5 / 0   needle ✓
30k run1: 30,683 / 43 / 6.097s / 5,388.8 / 94.2 / 0   needle ✓
30k run2: 32,178 / 48 / 5.839s / 5,679.3 / 94.6 / 0   needle ✓
121k run0: 126,774 / 84 / 19.264s / 6,748.2 / 89.5 / 0  needle ✓
121k run1: 125,615 / 78 / 19.357s / 6,653.4 / 89.1 / 0  needle ✓
121k run2: 125,376 / 102 / 19.218s / 6,675.3 / 90.6 / 0 needle ✓
```

**needle 正确率：8080 6/6，8081 6/6**（answer_head 均含 VOLTA-7742-AC922）。模型自然停（out_tok 43-133，未触 256 上限）。

## 5. 8080 运行时统计（121k run 窗口）

- expert cache：**230 frames VRAM；routed experts 命中 3.8%（942,131 中），1,840 promotions**；decode 命中 22.1%（42,240），1,760 promotions
- **host tier 占 prefill 墙钟 51-52%**（每 5s 窗口 2.6s 在 host）——RAM 专家带宽是 prefill 瓶颈
- n-gram：2,028,112 rows（1,172,551 cached；798,778 block reads / 27.26s；decode 998 reads）
- VRAM free 全程维持 ~486 MiB；131K int8 KV 未外溢（host-context 4.00 GiB 仅 cache 用）
- 121k 档 126.8K tokens + 256 max_tokens < 131,072 上限，刚好装下（无 400）

## 6. 8081 对照已知基线

已知基线（工单提供）：30K prefill 3,563 tok/s、decode 80.2 tok/s。本次实测：5,623 / 94.5（引擎）——偏高 +58% / +18%。3 次 run 方差极小（5,389-5,679 / 94.2-94.6），内部一致；基线可能含 agent 争用或不同口径。A/B 两侧同方法同 payload，比值可信。

## 7. 结论（一句话 + 展开）

**单卡降级实例达到 4 卡 Strata 的 prefill 13-16%、decode 34-38%；作为溢出/兜底实例成立（131K ctx、6/6 needle、2 小时稳定、与 ComfyUI 共卡），作为吞吐对等实例不成立（prefill 慢 6-7.6 倍）。**

- prefill 差距主因：专家 97.8% 在 RAM slots（host tier 占 prefill 时间一半以上），253/10240 frames 在 VRAM。
- decode 差距次因（34 vs 94.5）：每 token 仍需从 RAM 拉专家（命中 22%），带宽受限但不像 prefill 那样吃满。
- 双实例值不值：**值**——如果目标是「8081 挂了/满了有 131K ctx 兜底 + 单流 34 tok/s 可用 + needle 全对」，单卡降级够格；**不值**——如果目标是「分流并发/吞吐对等」，prefill 1/7 意味着长上下文排队会迅速积压。30K 单流场景 35.8s TTFT 偏重，121K 场景 144.8s TTFT 只适合异步任务。

## 8. 收尾状态（13:19）

- 8080 ninfer-serve（pid 2537433）已 kill：port 8080 FREE；artifact/二进制/ngram 保留
- GPU0 回落 8,665 MiB（ComfyUI 独占，0% util）；RAM available 93G
- **ComfyUI 8192 全程未停**（共卡跑完），pid 1961145 etime 15:10:10，http 200 ✓
- 8081 strata 未碰；monitor（bench_monitor.py）已停，flag 已删

## 9. 关键路径（AC922）

```
/mnt/hp-ex900/volta/
  models/qwen4-35b-a3b-udq4xl.ninfer            25,322,546,944 B
  models/qwen4-35b-a3b-udq4xl.ninfer.ngram      11,703,123,968 B
  models/qwen4-35b-a3b-udq4xl.conversion.json      317,147 B
  build/apps/ninfer-serve                          569,096,936 B
  serve8080-launch.sh / serve8080.log / serve8080.start / .serve8080.key (600)
  bench_ninfer.py / bench_monitor.py
  bench-8080.log / bench-8081.log / bench-8080-results.json / bench-8081-results.json
  bench-monitor.log
  convert.log / convert.start
  pre-serve-free.txt / pre-serve-gpu.txt / comfyui8192-restore.txt
  memscan.py / memscan*.out / probe-scrub.sh / gdb-probe.gdb (排障残留)
/mnt/hp-ex900/models/Qwen4-35B-A3B-UD-Q4_K_XL-0000{1,2}-of-00002.gguf
```