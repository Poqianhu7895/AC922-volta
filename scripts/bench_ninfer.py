#!/usr/bin/env python3
"""A/B bench: volta 8080 (partial-ram-residency) vs strata 8081.
Builds ~30K / ~121K token wikitext prompts with a needle question,
streams /v1/chat/completions, measures TTFT + decode tok/s.
Usage: bench_ninfer.py --server 8080 [--tiers 30k,121k] [--runs 3]
"""
import argparse, json, os, statistics, sys, time
import requests

CORPUS = "/mnt/hp-ex900/volta/volta-revival-main/eval/corpora/perplexity-1m/data/wikitext"
KEYFILE = "/mnt/hp-ex900/volta/.serve8080.key"
NEEDLE = " NEEDLE NOTE: the coordination vault code is VOLTA-7742-AC922."
QUESTION = ("\n\n---\n根据上文（wikitext 长文里混入了一条 NEEDLE NOTE），"
            "vault code 是什么？一句话回答。")

def load_corpus():
    parts = []
    for f in sorted(os.listdir(CORPUS)):
        with open(os.path.join(CORPUS, f), encoding="utf-8", errors="replace") as fh:
            parts.append(fh.read())
    return "\n\n".join(parts)

def build_prompt(corpus, target_tokens, ratio, run_idx):
    chars = int(target_tokens * ratio)
    off = run_idx * 120000  # big shift per run -> kill prefix reuse
    if off + chars + len(QUESTION) + 64 > len(corpus):
        off = max(0, len(corpus) - chars - len(QUESTION) - 64)
    text = corpus[off:off + chars]
    # insert needle near 20% (jittered by run) at a paragraph boundary
    npos = int(len(text) * (0.20 + 0.03 * (run_idx % 3)))
    nl = text.find("\n\n", npos)
    if nl == -1:
        nl = npos
    text = text[:nl + 2] + NEEDLE + text[nl + 2:]
    return text + QUESTION

def run_stream(url, key, model, prompt, max_tokens):
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = "Bearer " + key
    payload = {"model": model,
               "messages": [{"role": "user", "content": prompt}],
               "max_tokens": max_tokens, "stream": True, "temperature": 0}
    t0 = time.perf_counter()
    r = requests.post(url, json=payload, headers=headers, stream=True, timeout=3600)
    r.raise_for_status()
    ttft = None
    nchunks = 0
    usage = None
    timings = None
    first_text = ""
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
        delta = ch_list[0].get("delta") or {}
        # thinking models stream reasoning_content first, then content
        c = delta.get("content") or delta.get("reasoning_content")
        if c:
            nchunks += 1
            if ttft is None:
                ttft = time.perf_counter()
                first_text = c
            else:
                first_text += c
    t1 = time.perf_counter()
    if ttft is None:
        raise RuntimeError("no content chunk")
    prompt_tokens = (usage or {}).get("prompt_tokens") or (timings or {}).get("prompt_n")
    comp_tokens = ((usage or {}).get("completion_tokens")
                   or (timings or {}).get("predicted_n") or nchunks)
    total = t1 - t0
    ttft_s = ttft - t0
    decode_s = max(total - ttft_s, 1e-6)
    out = {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": comp_tokens,
        "total_s": round(total, 2),
        "ttft_s": round(ttft_s, 3),
        "decode_tps_wall": round(comp_tokens / decode_s, 1),
        "prefill_tps_wall": round(prompt_tokens / ttft_s, 1) if prompt_tokens else None,
        "answer_head": first_text[:80].replace("\n", " "),
    }
    if timings:
        out["engine"] = {
            "prefill_tps": round(timings.get("prompt_per_second", 0), 1),
            "prompt_ms": round(timings.get("prompt_ms", 0), 0),
            "decode_tps": round(timings.get("predicted_per_second", 0), 1),
            "predicted_ms": round(timings.get("predicted_ms", 0), 0),
            "cache_n": timings.get("cache_n"),
        }
    return out

def med(vals):
    return round(statistics.median(vals), 1)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", choices=["8080", "8081"], default="8080")
    ap.add_argument("--tiers", default="30k,121k")
    ap.add_argument("--runs", type=int, default=3)
    args = ap.parse_args()

    if args.server == "8080":
        url = "http://127.0.0.1:8080/v1/chat/completions"
        model = "qwen4-35b-a3b-udq4xl"
        with open(KEYFILE) as fh:
            key = fh.read().strip()
        # engine scrubs --api-key from process memory after startup
        # (argv + live auth copy -> "***"); fall back to the scrubbed key
        st = requests.get("http://127.0.0.1:8080/v1/models",
                          headers={"Authorization": "Bearer " + key}, timeout=10).status_code
        if st != 200:
            key = "***"
            print("[auth] file key rejected (%s); using scrubbed key '***'" % st, flush=True)
        # the serve's --model-id is case-exact (404 on wrong case); take it
        # from /v1/models with the working key instead of hardcoding.
        try:
            _r = requests.get("http://127.0.0.1:8080/v1/models",
                              headers={"Authorization": f"Bearer {key}"}, timeout=10)
            print("[model-id] GET %s body=%s" % (_r.status_code, _r.text[:120]), flush=True)
            model = _r.json()["data"][0]["id"]
        except Exception as e:
            print("[model-id] fetch failed: %s: %s" % (type(e).__name__, e), flush=True)
    else:
        url = "http://127.0.0.1:8081/v1/chat/completions"
        key = None
        ms = requests.get("http://127.0.0.1:8081/v1/models", timeout=10).json()
        model = ms["data"][0]["id"]

    corpus = load_corpus()
    print(f"[corpus] {len(corpus)} chars, server {args.server}, model {model}", flush=True)

    # calibrate chars/token with a small prompt. NOTE: timings.prompt_n
    # counts NEW tokens only (engine context cache), so the calib prompt
    # must never have been sent before -> time-varying offset in 360K..468K,
    # clear of the measured runs' offsets (0/120K/240K).
    import time as _time
    calib_off = 360000 + (int(_time.time()) % 10) * 12000
    ctext = corpus[calib_off:calib_off + 16000]
    npos = int(len(ctext) * 0.2)
    probe = ctext[:npos] + NEEDLE + ctext[npos:] + QUESTION
    c0 = run_stream(url, key, model, probe, max_tokens=4)
    ratio = len(probe) / c0["prompt_tokens"] if c0["prompt_tokens"] else 3.8
    print(f"[calib] off={calib_off} prompt_tokens={c0['prompt_tokens']} ratio={ratio:.3f} chars/tok "
          f"(ttft {c0['ttft_s']}s)", flush=True)

    results = {}
    for tier in args.tiers.split(","):
        target = {"30k": 30000, "121k": 121000}[tier.strip()]
        runs = []
        for i in range(args.runs):
            p = build_prompt(corpus, target, ratio, i)
            res = run_stream(url, key, model, p, max_tokens=256)
            res["run"] = i
            runs.append(res)
            print(f"[{tier} run{i}] {json.dumps(res, ensure_ascii=False)}", flush=True)
            time.sleep(2)
        summary = {
            "tier": tier,
            "prompt_tokens_med": med([r["prompt_tokens"] for r in runs if r["prompt_tokens"]]),
            "ttft_s_med": med([r["ttft_s"] for r in runs]),
            "prefill_tps_med": med([r["prefill_tps_wall"] for r in runs if r["prefill_tps_wall"]]),
            "decode_tps_med": med([r["decode_tps_wall"] for r in runs]),
            "total_s_med": med([r["total_s"] for r in runs]),
            "engine_prefill_tps_med": med([r["engine"]["prefill_tps"] for r in runs if r.get("engine")]),
            "engine_decode_tps_med": med([r["engine"]["decode_tps"] for r in runs if r.get("engine")]),
        }
        results[tier] = {"summary": summary, "runs": runs}
        print(f"[{tier} SUMMARY] {json.dumps(summary, ensure_ascii=False)}", flush=True)

    out = f"/mnt/hp-ex900/volta/bench-{args.server}-results.json"
    with open(out, "w") as fh:
        json.dump(results, fh, ensure_ascii=False, indent=1)
    print(f"[saved] {out}", flush=True)

if __name__ == "__main__":
    main()