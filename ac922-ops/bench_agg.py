#!/usr/bin/env python3
"""Step 3 aggregate bench: one 30K stream per port, SIMULTANEOUSLY, then
solo verification on each port. Reuses bench_w3.py prompt construction.
Usage: bench_agg.py --ports 8080,8090 [--runs 2]
"""
import argparse, json, threading, time
import requests
from bench_w3 import load_corpus, build_prompt, run_stream, NEEDLE, QUESTION

def auth_for(port):
    import os
    from pathlib import Path
    kf = f"/mnt/hp-ex900/volta/.serve{port}.key"
    content = ""
    if os.path.exists(kf):
        content = Path(kf).read_text().strip()
    k = content if content else None
    if k:
        st = requests.get(f"http://127.0.0.1:{port}/v1/models",
                          headers={"Authorization": "Bearer " + k}, timeout=10).status_code
        if st != 200:
            k = "***"
    return k

def one(port, key, model, prompt, max_tokens=256):
    url = f"http://127.0.0.1:{port}/v1/chat/completions"
    return run_stream(url, key, model, prompt, max_tokens)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ports", default="8080,8090")
    ap.add_argument("--runs", type=int, default=2)
    ap.add_argument("--tier", default="30k")
    args = ap.parse_args()
    ports = [p.strip() for p in args.ports.split(",")]
    target = {"30k": 30000, "121k": 121000}[args.tier]

    corpus = load_corpus()
    model = "qwen4-35b-a3b-udq4xl"
    # calibrate ratio on 8080 with a fresh prompt
    calib_base = 900000 + (int(time.time()) % 30) * 4000
    ctext = corpus[calib_base:calib_base + 16000]
    npos = int(len(ctext) * 0.2)
    probe = ctext[:npos] + NEEDLE + ctext[npos:] + QUESTION
    key0 = auth_for(ports[0])
    c0 = one(ports[0], key0, model, probe, 4)
    ratio = len(probe) / c0["prompt_tokens"] if c0["prompt_tokens"] else 3.8
    print(f"[calib] ratio={ratio:.3f}", flush=True)

    keys = {p: auth_for(p) for p in ports}
    results = {"simultaneous": [], "solo": []}

    for i in range(args.runs):
        prompts = {p: build_prompt(corpus, target, ratio, i, 900000) for p in ports}
        t0 = time.perf_counter()
        outs = {}
        def worker(p):
            outs[p] = one(p, keys[p], model, prompts[p])
        ths = [threading.Thread(target=worker, args=(p,)) for p in ports]
        [t.start() for t in ths]
        [t.join() for t in ths]
        wall = time.perf_counter() - t0
        agg_decode = sum(o["completion_tokens"] / max(o["total_s"] - o["ttft_s"], 1e-6)
                         for o in outs.values())
        rec = {"run": i, "wall_s": round(wall, 2),
               "per_port": {p: {k: o[k] for k in ("prompt_tokens", "completion_tokens",
                                                   "ttft_s", "decode_tps_wall", "prefill_tps_wall")}
                            for p, o in outs.items()},
               "agg_decode_tps_approx": round(agg_decode, 1)}
        results["simultaneous"].append(rec)
        print(f"[sim run{i}] {json.dumps(rec, ensure_ascii=False)}", flush=True)
        time.sleep(2)

    # solo verification: each port alone, 1 run
    for p in ports:
        pr = build_prompt(corpus, target, ratio, 7, 900000)
        o = one(p, keys[p], model, pr)
        results["solo"].append({"port": p, **{k: o[k] for k in
                          ("prompt_tokens", "completion_tokens", "ttft_s",
                           "decode_tps_wall", "prefill_tps_wall")}})
        print(f"[solo {p}] {json.dumps(results['solo'][-1], ensure_ascii=False)}", flush=True)
        time.sleep(2)

    out = "/mnt/hp-ex900/volta/bench-agg-results.json"
    with open(out, "w") as fh:
        json.dump(results, fh, ensure_ascii=False, indent=1)
    print(f"[saved] {out}", flush=True)

if __name__ == "__main__":
    main()