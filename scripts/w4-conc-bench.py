#!/usr/bin/env python3
"""W4 S-C: N-stream concurrency bench against ONE serve instance (continuous batching).

Same prompt construction as bench_w3.py (wikitext + needle VOLTA-7742-AC922), but N streams
fire behind a wall barrier. Each stream gets its OWN corpus slice (per-stream offset stride,
needle jittered per stream) so n-gram/context cache cannot hand out fake prefix hits.
Per stream: HTTP code, TTFT, decode tok/s, completion_tokens, finish_reason, needle hit,
engine cache_n. Aggregate decode = sum of per-stream decode tok/s. Best-effort serve-log
grep for "running N | batch X.XX" throughput lines inside the wall window (proves batch 2.00/4.00).

Usage: w4-conc-bench.py --server 8080 --streams 2 --tier 8k --max-tokens 128 [--runs 1]
        [--tag -s4a3] [--log /mnt/hp-ex900/volta/serve8080-w4-s4a3.log]
Tiers: 2k/8k/30k/121k target prompt tokens. KV note: 30K tier ~= 522 MiB/stream at ctx 131072.
Offsets: stream i at i*160000 chars (+120000/run); calib probe parked at >=1.0M so it never
shares a slice with the streams (corpus ~1.14M chars; 121K x4 streams end at ~940K, still clear).
"""
import argparse, json, os, re, statistics, threading, time
import requests

CORPUS = "/mnt/hp-ex900/volta/volta-revival-main/eval/corpora/perplexity-1m/data/wikitext"
NEEDLE = " NEEDLE NOTE: the coordination vault code is VOLTA-7742-AC922."
QUESTION = ("\n\n---\n根据上文（wikitext 长文里混入了一条 NEEDLE NOTE），"
            "vault code 是什么？一句话回答。")
STREAM_STRIDE = 160000   # chars between stream slices
RUN_STRIDE = 120000      # chars between runs of the same stream
TIER_TOKENS = {"2k": 2000, "7k": 7000, "8k": 8000, "30k": 30000, "121k": 121000}

def load_corpus():
    parts = []
    for f in sorted(os.listdir(CORPUS)):
        with open(os.path.join(CORPUS, f), encoding="utf-8", errors="replace") as fh:
            parts.append(fh.read())
    return "\n\n".join(parts)

def build_prompt(corpus, target_tokens, ratio, run_idx, stream_idx):
    chars = int(target_tokens * ratio)
    off = stream_idx * STREAM_STRIDE + run_idx * RUN_STRIDE
    clamped = False
    if off + chars + len(QUESTION) + 64 > len(corpus):
        off = max(0, len(corpus) - chars - len(QUESTION) - 64)
        clamped = True
    text = corpus[off:off + chars]
    # needle near 20% (jittered per stream+run) at a paragraph boundary
    npos = int(len(text) * (0.20 + 0.03 * ((run_idx + stream_idx) % 3)))
    nl = text.find("\n\n", npos)
    if nl == -1:
        nl = npos
    text = text[:nl + 2] + NEEDLE + text[nl + 2:]
    return text + QUESTION, off, clamped

def run_stream(url, key, model, prompt, max_tokens, sid):
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    payload = {"model": model,
               "messages": [{"role": "user", "content": prompt}],
               "max_tokens": max_tokens, "stream": True, "temperature": 0}
    t0 = time.perf_counter()
    r = requests.post(url, json=payload, headers=headers, stream=True, timeout=3600)
    code = r.status_code
    if code != 200:
        body = r.text[:300]
        r.close()
        return {"stream": sid, "http": code, "error": body,
                "t0": t0, "t1": time.perf_counter()}
    ttft = None
    nchunks = 0
    usage = None
    timings = None
    content_text = ""
    reasoning_text = ""
    finish = None
    for raw in r.iter_lines():
        if not raw:
            continue
        line = raw.decode("utf-8", "replace").strip()
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            break
        try:
            obj = json.loads(data)
        except Exception:
            continue
        if obj.get("usage"):
            usage = obj["usage"]
        if obj.get("timings"):
            timings = obj["timings"]
        ch_list = obj.get("choices") or []
        if not ch_list:
            continue
        ch = ch_list[0]
        if ch.get("finish_reason"):
            finish = ch["finish_reason"]
        delta = ch.get("delta") or {}
        c = delta.get("content")
        rc = delta.get("reasoning_content")
        if c:
            content_text += c
            nchunks += 1
            if ttft is None:
                ttft = time.perf_counter()
        if rc:
            reasoning_text += rc
            if ttft is None:
                ttft = time.perf_counter()
    r.close()
    t1 = time.perf_counter()
    prompt_tokens = (usage or {}).get("prompt_tokens") or (timings or {}).get("prompt_n")
    comp_tokens = ((usage or {}).get("completion_tokens")
                   or (timings or {}).get("predicted_n") or nchunks)
    out = {
        "stream": sid,
        "http": code,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": comp_tokens,
        "finish_reason": finish,
        "total_s": round(t1 - t0, 2),
        "ttft_s": round((ttft - t0), 3) if ttft else None,
        "decode_tps_wall": round(comp_tokens / max(t1 - (ttft or t0), 1e-6), 1),
        "prefill_tps_wall": round(prompt_tokens / (ttft - t0), 1) if (prompt_tokens and ttft) else None,
        "needle_hit": ("VOLTA-7742-AC922" in content_text) or ("VOLTA-7742-AC922" in reasoning_text),
        "answer_head": (content_text or reasoning_text)[:80].replace("\n", " "),
        "t0": t0, "t1": t1,
    }
    if timings:
        cache_n = timings.get("cache_n")
        out["engine"] = {
            "prefill_tps": round(timings.get("prompt_per_second", 0), 1),
            "prompt_ms": round(timings.get("prompt_ms", 0), 0),
            "decode_tps": round(timings.get("predicted_per_second", 0), 1),
            "predicted_ms": round(timings.get("predicted_ms", 0), 0),
            "cache_n": cache_n,
            "cache_pct": round(100.0 * cache_n / prompt_tokens, 1) if (cache_n and prompt_tokens) else None,
        }
    return out

def one_round(url, key, model, corpus, ratio, tier, nstreams, max_tokens, run_idx):
    target = TIER_TOKENS[tier]
    prompts = []
    for i in range(nstreams):
        p, off, clamped = build_prompt(corpus, target, ratio, run_idx, i)
        prompts.append((p, off, clamped))
        if clamped:
            print(f"[warn] stream{i} offset clamped -> possible slice overlap", flush=True)
    barrier = threading.Barrier(nstreams)
    results = [None] * nstreams

    def worker(i):
        try:
            barrier.wait(timeout=60)
        except Exception as e:
            results[i] = {"stream": i, "error": f"barrier: {e!r}"}
            return
        p = prompts[i][0]
        try:
            results[i] = run_stream(url, key, model, p, max_tokens, i)
        except Exception as e:
            results[i] = {"stream": i, "error": repr(e)[:200],
                          "t0": time.perf_counter(), "t1": time.perf_counter()}

    wall_start = time.time()
    ths = [threading.Thread(target=worker, args=(i,), daemon=True) for i in range(nstreams)]
    for t in ths:
        t.start()
    for t in ths:
        t.join(timeout=3900)
    wall_end = time.time()

    ok = [r for r in results if r and not r.get("error") and r.get("decode_tps_wall")]
    per_decode = [r["decode_tps_wall"] for r in ok]
    summary = {
        "streams": nstreams, "tier": tier, "run": run_idx,
        "max_tokens": max_tokens,
        "wall_start": wall_start, "wall_end": wall_end,
        "wall_s": round(wall_end - wall_start, 2),
        "per_stream_http": [r.get("http") if r else None for r in results],
        "per_stream_ttft_s": [r.get("ttft_s") if r else None for r in results],
        "per_stream_decode_tps": [r.get("decode_tps_wall") if r else None for r in results],
        "per_stream_completion": [r.get("completion_tokens") if r else None for r in results],
        "per_stream_finish": [r.get("finish_reason") if r else None for r in results],
        "per_stream_needle": [r.get("needle_hit") if r else None for r in results],
        "per_stream_cache_pct": [(r.get("engine") or {}).get("cache_pct") if r else None for r in results],
        "per_stream_prefill_tps": [r.get("prefill_tps_wall") if r else None for r in results],
        "aggregate_decode_tps": round(sum(per_decode), 1),
        "median_stream_decode_tps": round(statistics.median(per_decode), 1) if per_decode else None,
        "scale_ratio": round(sum(per_decode) / statistics.median(per_decode), 2) if len(per_decode) > 1 else None,
        "needle_hits": sum(1 for r in results if r and r.get("needle_hit")),
        "answers_head": [(r.get("answer_head") or "")[:60] for r in results],
        "errors": [r.get("error") for r in results if r and r.get("error")],
    }
    return summary

def grep_log(logpath, t_start, t_end, nstreams):
    """Best-effort: serve-log lines mentioning running/batch inside the wall window."""
    if not logpath or not os.path.exists(logpath):
        return []
    hits = []
    pat = re.compile(r"\b(running|batch)\b")
    with open(logpath, errors="replace") as fh:
        for line in fh:
            m = re.match(r"(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})", line)
            if not m:
                continue
            try:
                ts = time.mktime(time.strptime(m.group(1), "%Y-%m-%d %H:%M:%S"))
            except Exception:
                continue
            if t_start - 3 <= ts <= t_end + 3 and pat.search(line):
                hits.append(line.strip()[:220])
    return hits[:25]

def med(vals):
    return round(statistics.median(vals), 1)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", default="8080")
    ap.add_argument("--streams", type=int, default=2)
    ap.add_argument("--tier", default="8k")
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--runs", type=int, default=1)
    ap.add_argument("--tag", default="")
    ap.add_argument("--log", default=None)
    args = ap.parse_args()

    server = args.server
    url = f"http://127.0.0.1:{server}/v1/chat/completions"
    model = "qwen4-35b-a3b-udq4xl"
    key = "***"
    keyfile = f"/mnt/hp-ex900/volta/.serve{server}.key"
    if os.path.exists(keyfile):
        with open(keyfile) as fh:
            fk = fh.read().strip()
        if fk:
            st = requests.get(f"http://127.0.0.1:{server}/v1/models",
                              headers={"Authorization": f"Bearer {fk}"}, timeout=10).status_code
            if st == 200:
                key = fk
            else:
                print("[auth] file key rejected (%s); using scrubbed key '***'" % st, flush=True)
    ms = None
    for attempt in range(3):
        r = requests.get(f"http://127.0.0.1:{server}/v1/models",
                         headers={"Authorization": f"Bearer {key}"}, timeout=15)
        if r.status_code == 200:
            ms = r.json()
            break
        print(f"[auth] models HTTP {r.status_code}, retry {attempt+1}/3", flush=True)
        import time as _t; _t.sleep(5)
    model = ms["data"][0]["id"]

    corpus = load_corpus()
    print(f"[corpus] {len(corpus)} chars, server {server}, model {model}, "
          f"streams {args.streams}, tier {args.tier}, max_tokens {args.max_tokens}", flush=True)

    # calibrate chars/token with a small prompt parked far from the stream slices
    calib_base = 1_000_000 + (int(time.time()) % 60) * 2000
    ctext = corpus[calib_base:calib_base + 16000]
    npos = int(len(ctext) * 0.2)
    probe = ctext[:npos] + NEEDLE + ctext[npos:] + QUESTION
    c0 = run_stream(url, key, model, probe, max_tokens=4, sid=-1)
    ratio = len(probe) / c0["prompt_tokens"] if c0.get("prompt_tokens") else 3.8
    if c0.get("http") != 200 or not (2.0 <= ratio <= 8.0):
        # calib can hit a degenerate instant-response (s2-2k 07:33: prompt_tokens=6
        # on a 16K-char probe -> ratio 2687.5 -> 5.4M-char stream prompts -> 400).
        roff = min(calib_base + 37000, max(0, len(corpus) - 16200))
        print("[calib] degenerate (http=%s ratio=%.3f) - retry at off=%d" %
              (c0.get("http"), ratio, roff), flush=True)
        ctext = corpus[roff:roff + 16000]
        npos = int(len(ctext) * 0.2)
        probe = ctext[:npos] + NEEDLE + ctext[npos:] + QUESTION
        c0 = run_stream(url, key, model, probe, max_tokens=4, sid=-1)
        r2 = len(probe) / c0["prompt_tokens"] if c0.get("prompt_tokens") else None
        if c0.get("http") == 200 and r2 and 2.0 <= r2 <= 8.0:
            ratio = r2
        else:
            ratio = 4.2
            print("[calib] retry also degenerate - defaulting ratio 4.2", flush=True)
    print(f"[calib] off={calib_base} prompt_tokens={c0.get('prompt_tokens')} ratio={ratio:.3f} "
          f"chars/tok (ttft {c0.get('ttft_s')}s)", flush=True)

    logpath = args.log
    if logpath is None and args.tag:
        logpath = f"/mnt/hp-ex900/volta/serve8080-w4{args.tag}.log"

    summaries = []
    for run in range(args.runs):
        s = one_round(url, key, model, corpus, ratio, args.tier,
                      args.streams, args.max_tokens, run)
        s["log_batch_lines"] = grep_log(logpath, s["wall_start"], s["wall_end"], args.streams)
        summaries.append(s)
        print(f"[run{run} SUMMARY] {json.dumps(s, ensure_ascii=False)}", flush=True)
        for ln in s["log_batch_lines"]:
            print(f"  [log] {ln}", flush=True)
        if run + 1 < args.runs:
            time.sleep(3)

    out = f"/mnt/hp-ex900/volta/bench-conc-{server}{args.tag}-results.json"
    with open(out, "w") as fh:
        json.dump({"server": server, "streams": args.streams, "tier": args.tier,
                   "max_tokens": args.max_tokens, "ratio": ratio,
                   "summaries": summaries}, fh, ensure_ascii=False, indent=1)
    print(f"[saved] {out}", flush=True)

if __name__ == "__main__":
    main()