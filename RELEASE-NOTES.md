# AC922-volta build — v0.24.0 (ppc64le)

Compiled products of the **NInfer Qwen4-35B-A3B** port on the IBM AC922
(POWER9 ppc64le, 168 cores, 341 GiB RAM, 6× Tesla V100-SXM2-16GB ECC,
driver 550.54.15, nvcc 12.4). Binaries rsynced from the AC922 build tree
**2026-12-14 14:34 CST** (incremental #3); `ninfer-serve` and
`build-full.tar.gz` carry the W6 **v14** relink of 11:43 CST — the
split-path content-corruption fix (rank-1 back-half state memset over
`state_backing_r1_` + StageLink residual `.slots` 2→1, `program.cpp`):
needle30 `VOLTA-7742-AC922` **30/30** (v13g baseline 0/30), TheTheThe gone,
30K/121K decode real numbers for the first time (2-token EOS wall broken).
Corruption root cause turned out to be the **CUDA-graph capture/replay
path** (all three graph variants corrupt, eager clean) → the resident
:8080 now runs `--no-cuda-graph`. `VERSION` = `0.24.0-v100-qwen4.4` plus
the W4 split-stage (StageLink) changes. Each binary exceeds git's 100
MB/file limit, hence release assets.

## Assets

| Asset | Size (bytes) | Notes |
|---|---|---|
| `ninfer-serve` | 569,100,064 | OpenAI-compatible server (the :8080 W2–W6 bench binary line); **v14** (W6), md5 `c18dce0a399820bfac9cf1a583e106ab` |
| `ninfer` | 565,237,744 | CLI inference (unchanged, 12-13 23:04 relink; md5 `e9216b8f27f1bb359447dcc6924f75a0`) |
| `ninfer-perplexity` | 565,238,648 | Perplexity evaluation (unchanged; md5 `e5f94631e3f15887f815c358d39e94ef`) |
| `build-full.tar.gz` | 1,516,862,260 | complete `build/` tree, gzip -1: all objects, CMake cache, `libninfer_ops.a` (633,494,354 B), test binaries, `ninfer-serve-v13g.bak` rollback copy; md5 `6a35913cfc6c83abdf8dc305476eb2f1` |

Model (not in this release, stays on AC922): `qwen4-35b-a3b-udq4xl.ninfer`
25,322,546,944 B + `.ngram` 11,703,123,968 B, converted from
Qwen4-35B-A3B-UD-Q4_K_XL GGUF.

## Rebuild

```sh
export PATH=/opt/rh/gcc-toolset-12/root/usr/bin:$PATH   # system gcc too old
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_CUDA_ARCHITECTURES=70 \
      -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.4/bin/nvcc
ninja -C build -j24
```

CMakeLists.txt CUDA floor patched 12.8 → 12.4 (original: `scripts/CMakeLists.txt.orig` in the repo).

## Bench state at archive time

- **W2** single card + `--partial-ram-residency`: 30K decode 34.1 tok/s
- **W3** best single stream (DFlash2 2b′, `--cpu-verify-misses` off): 86.7 tok/s @30K; dual-instance aggregate 113.7–122.1 tok/s
- **W4** GPU0+1 split (`--stage-layers 20,20`, v13g, ctx 131072) — `reports/BENCH-REPORT-W4.md` complete (310 lines, §1–6), repo commit `6b4b15b`:
  - Crash line (trace×capture + pinned-upload abort) **closed at v13g** — zero aborts across A/B/C/NC/NC4.
  - Corruption: staged-path global, content-level unfixed then (TheTheThe repetition, needle 0/30; single-card control s4ns healthy 65.4/74.0) — carried to wave 6, fixed there.
  - **≥150 tok/s verdict: PASS** via NC bare config — 2K median **180.2** / 8K median **178.0**; 30K/121K **DEFERRED** (2-token EOS wall; prefill healthy 1474.3/1427.3 tok/s).
  - Split vs single card: 180.2 vs 65.4 (2K) → **≈2.4–2.7×** single-card throughput.
  - Concurrency: per-stream ~21–24 tok/s constant across 2K/8K × 2/4 streams (batch 2.00/4.00 literally; efficiency 0.26–0.49× negative scaling) — later shown to be a **graph-replay artifact** (W6).
- **W6** v14 + graph-off resident — `notes/W4-WAVE6-NOTES.md`, `reports/W6-SHORT.md`, repo commit `8c547c4`:
  - Fix: v14 = rank-1 back-half state memset (breaks the 2-token EOS wall) + StageLink `.slots` 2→1. Verdict: corruption is **CUDA-graph capture/replay-path-specific** — per-part dual-graph, round-graph + `--ngram-flag-wait`, and slots=1 all still corrupt; eager clean.
  - needle30 `VOLTA-7742-AC922` **30/30**, TheTheThe 0, dec_med 50.2.
  - Decode (graph-off): 2K **51.2** / 8K **50.6** / 30K **50.0** / 121K **49.0** tok/s — 121K first real number (ttft 1.564 / 5.146 / 21.0 / 87.5 s); prefill 1249.8 / 1464.6 / 1524.8 / 1442.3 tok/s.
  - Per-stream ≥150 guard **FAILs by design** under graph-off (decode launch-bound; graph-on reference 178–183).
  - Concurrency linear graph-off: s2 ×2.0 (agg 101.9–102.6), s4 ×4.0 (agg 202.7–203.2), needle all-hit ⇒ graph-off wins **~2.3× aggregate** vs graph-on (~88 extrapolated).
  - `NINFER_NVME_WRITE_GATE` prefill vs never @ 2-stream 2K: **no measurable difference** (agg 101.9–102.6 vs 102.3–102.8).
  - Resident: v14-slots1 + --no-cuda-graph, NC bare config, ctx 131072, GPU0/1.
  - 14:51 operator recheck (`wrap-gon`): same v14 binary relaunched **graph-ON** → needle30 **0/30**, TheTheThe 30/30, dec 183.7 — graph attribution re-confirmed on the final binary. 15:10 the operator restored the graph-off resident themselves (V-2, pid 3807613): the archive-time :8080 is that eager serve (verdict executed; 4-question probe decode 50.8, finish=stop).

Full reports/results/logs: see repo `reports/`, `results/`, `logs/`. Short reports: `reports/W6-SHORT.md` (wave 6), `reports/W4-SPLIT5-SHORT.md` (wave 4).

## Exclusions

`.serve8080.key` / `.serve8090.key` (serve-instance API keys, LLM_SETUP rule ⑦) are
deliberately excluded from repo and release; a `grep -rlF` scan over the AC922 volta
tree (2026-12-14, both key values, 32 chars each) confirmed no key contamination in
any log, script, note or report — **W6 re-scan (staged artifacts + repo,
2026-12-14) re-confirmed clean**. The launchers pass the literal `***`; the engine
scrubs `--api-key` from process memory after startup (ps shows a 3-char stub) and
the bench/probe scripts read the keyfile directly (W6 finding — corrects the earlier
"keyfiles never read" note).