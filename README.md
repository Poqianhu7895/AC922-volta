# AC922-volta

**NInfer Qwen4-35B-A3B on an IBM AC922** — POWER9 / ppc64le bring-up, benchmark and
build archive. Six Tesla V100-SXM2-16GB, 168 cores, 341 GiB RAM. This repo carries the
full source tree (AC922 working state), the W1–W4 bench campaign (reports, raw results,
every log), the worker notes, and — as GitHub Release assets — the compiled ppc64le
binaries plus the complete build tree.

Fork line: [ddominet/volta-revival](https://github.com/ddominet/volta-revival)
`0.24.0-v100-qwen4.5` → this fork (renamed from `volta-revival` on 2026-12-14).
Baseline reconciliation: [`AC922-BASELINE.md`](AC922-BASELINE.md) ·
upstream front page: [`UPSTREAM-README.md`](UPSTREAM-README.md).

## Hardware facts (AC922)

| | |
|---|---|
| CPU | IBM POWER9, ppc64le, 168 cores, 341 GiB RAM, glibc 2.28 |
| GPU | 6× Tesla V100-SXM2-16GB, ECC on → **15,360 MiB usable per card** |
| Stack | driver 550.54.15 · nvcc 12.4 (`/usr/local/cuda-12.4`) · gcc-toolset-12 · Ninja |
| Model | Qwen4-35B-A3B-UD-Q4_K_XL → NInfer artifact `qwen4-35b-a3b-udq4xl.ninfer` (25,322,546,944 B) + `.ngram` (11,703,123,968 B) |

## Repository layout

- **root** — volta-revival source tree, AC922 working state @ 2026-12-14 01:52 CST
  (incremental sync; includes `.w4-pre-*` edit backups from the W4 guard-fix
  iterations through **v9**)
- **`reports/`** — `BENCH-REPORT.md` (W2), `BENCH-REPORT-W3.md`, `BENCH-REPORT-W4.md`
  (W4 = mid-run snapshot 12-13 23:24; split-4 iteration was still ongoing at archive time)
- **`results/`** — raw bench JSON: 8080 single-instance runs (W2/W3), 8081 Strata
  4×V100 control, 8090 second instance, `bench-agg-results.json` (dual-instance aggregate)
- **`logs/`** — every runtime log: build*, convert, curl, serve8080/8090 (W2→W4 s3a–s3n),
  ComfyUI 8191/8192 restores, bench, monitor, gdb, w3-sha256, memscan, `pre-serve-*`
  free/GPU/nvidia-smi snapshots
- **`scripts/`** — launchers (`serve8080-launch.sh`, `serve-w3-launch.sh`,
  `serve-w4-launch.sh`, `probe-scrub.sh`), bench tooling (`bench_ninfer.py` current,
  `bench_ninfer-w2-1213.py`, `bench_w3.py`, `bench_agg.py`, `bench_monitor.py`,
  `memscan.py`), W4 guard patches `patch_w4_guard{,2,3,4}.py`, `gdb-probe.gdb`,
  pre-patch originals `CMakeLists.txt.orig`, `copy_batch.cpp.orig`
- **`notes/`** — W4 worker notes: `W4-PORT-PLAN.md`, `w4-m2-design.md`, `w4-s3-close.md`,
  `w4-m1-diff.txt`, reference dumps (q4/q35 load/forward/program/weights)
- **`build-hostonly/`** — host-only build bundle (test binaries + harness, 79 MB)
- **`ac922-ops/`** — first ops-harness snapshot committed during the campaign
  (bench/serve scripts + W2–W4 reports as of 12-14 00:1x; superseded by the dirs above)

## Bench summary (all measured, AC922, 2026-12-13/14)

| Wave | Config | Headline result |
|---|---|---|
| W2 | single card GPU0, `--partial-ram-residency` | 30K decode **34.1 tok/s** (prefill ~907) |
| W3 | best single stream: DFlash2 2b′, `--cpu-verify-misses` **off** | **86.7 tok/s** @30K / 77.4 @121K (MTP2 121K best 87.6); dual-instance aggregate 113.7–122.1 tok/s |
| W4 | GPU0+GPU1 layer split `--devices 0,1 --stage-layers 20,20` | probe decode **178.7 / 170.3 tok/s** (s3l); full S4 bench pending at archive time |

W3 key finding: the `--cpu-verify-misses` flag (default 6 CPU workers) drops decode to
7.5 tok/s on this box — POWER9 CPU GEMM can't feed the V100 pipeline at 27–35% expert
residency; the flag must be off. See `reports/BENCH-REPORT-W3.md`.

W4 status at archive time (2026-12-14 01:52 CST): split-4 still iterating (s3a→s3n+);
report snapshot 12-13 23:24 has S3 stuck at layer 23 `qsa pool keys: illegal memory
access` after 5 landed fixes; a **v9 rebuild of `ninfer-serve` landed 01:37**
(`logs/w4-v9-build.log`, `program.cpp.w4-pre-v9` backup kept) and a fresh v9
`ninfer-serve` has been running on :8080 since 01:40. Logs for s3j–s3n and the probe
numbers above are included; the final W4 report will follow as an incremental push.

## Rebuild on AC922

```sh
export PATH=/opt/rh/gcc-toolset-12/root/usr/bin:$PATH   # system gcc is too old
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_CUDA_ARCHITECTURES=70 \
      -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.4/bin/nvcc
ninja -C build -j24
```

- `-DCMAKE_CUDA_ARCHITECTURES=70` (Volta; no sm_70b fatbin needed)
- CMakeLists.txt CUDA version floor patched **12.8 → 12.4** to match the local nvcc
  (pre-patch original kept at `scripts/CMakeLists.txt.orig`)
- Build tree version: `0.24.0-v100-qwen4.4` (see `VERSION`)

## Release assets — `ac922-volta-build-v0.24.0`

Compiled ppc64le products from the AC922 build tree (rsynced 2026-12-14 01:50 CST;
`ninfer-serve` and `build-full.tar.gz` carry the W4 **v9** relink of 01:37 CST),
each > 100 MB so they live in the release, not in git:

| Asset | Size (bytes) | What |
|---|---|---|
| `ninfer-serve` | 569,098,752 | OpenAI-compatible server binary (what :8080 runs) |
| `ninfer` | 565,237,744 | CLI inference binary |
| `ninfer-perplexity` | 565,238,648 | Perplexity evaluation binary |
| `build-full.tar.gz` | 1,091,689,550 | whole `build/` tree (gzip -1): all objects, CMake cache, `libninfer_ops.a` (633,494,354 B), tests |

## Exclusion notes

- **`.serve8080.key` / `.serve8090.key`** — API keys of the serve instances
  (LLM_SETUP rule ⑦). Deliberately excluded from repo and release. Verified with a
  `grep -rF` scan over the whole AC922 volta tree: each key occurs only in its own key
  file — no log, script or report contamination.
- **Not archived** (stay on AC922): `models/` (35 GB weights), `dflash2-drafter/`
  (754 MB drafter model), `deps-src/` (54 MB dependency sources), `volta-revival.zip`
  (redundant source zip).
