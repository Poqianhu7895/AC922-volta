#!/usr/bin/env python3
# w6-needle30.py -- needle VOLTA-7742-AC922 x30 (W6-2), bench_w3.py caliber:
# same corpus/prompt/offset/clamp/calib; full-text needle counter + TheTheThe + cache_n.
import argparse, json, os, statistics, time, re
import requests
CORPUS="/mnt/hp-ex900/volta/volta-revival-main/eval/corpora/perplexity-1m/data/wikitext"
NEEDLE=" NEEDLE NOTE: the coordination vault code is VOLTA-7742-AC922."
QUESTION=("\n\n---\n根据上文（wikitext 长文里混入了一条 NEEDLE NOTE），"
          "vault code 是什么？一句话回答。")
def load_corpus():
    parts=[]
    for f in sorted(os.listdir(CORPUS)):
        with open(os.path.join(CORPUS,f),encoding="utf-8",errors="replace") as fh: parts.append(fh.read())
    return "\n\n".join(parts)
def build_prompt(corpus,target,ratio,run_idx,calib_base):
    chars=int(target*ratio)
    off=calib_base+run_idx*120000
    if off+chars+len(QUESTION)+64>len(corpus): off=max(0,len(corpus)-chars-len(QUESTION)-64)
    text=corpus[off:off+chars]
    npos=int(len(text)*(0.20+0.03*(run_idx%3)))
    nl=text.find("\n\n",npos)
    if nl==-1: nl=npos
    text=text[:nl+2]+NEEDLE+text[nl+2:]
    return text+QUESTION
def run_stream(url,key,model,prompt,max_tokens):
    headers={"Content-Type":"application/json"}
    if key: headers["Authorization"]="Bearer "+key
    payload={"model":model,"messages":[{"role":"user","content":prompt}],"max_tokens":max_tokens,"stream":True,"temperature":0}
    t0=time.perf_counter()
    r=requests.post(url,json=payload,headers=headers,stream=True,timeout=3600)
    r.raise_for_status()
    ttft=None; usage=None; timings=None; text=""; reason=""; finish=None; nchunks=0
    for raw in r.iter_lines():
        if not raw: continue
        line=raw.decode("utf-8","replace").strip()
        if not line.startswith("data:"): continue
        data=line[5:].strip()
        if data=="[DONE]": break
        try: obj=json.loads(data)
        except Exception: continue
        if obj.get("usage"): usage=obj["usage"]
        if obj.get("timings"): timings=obj["timings"]
        ch_list=obj.get("choices") or []
        if not ch_list: continue
        delta=ch_list[0].get("delta") or {}
        if delta.get("content"): text+=delta["content"]; nchunks+=1
        if delta.get("reasoning_content"): reason+=delta["reasoning_content"]
        if ch_list[0].get("finish_reason"): finish=ch_list[0]["finish_reason"]
        if delta.get("content") or delta.get("reasoning_content"):
            if ttft is None: ttft=time.perf_counter()
    t1=time.perf_counter()
    if ttft is None: raise RuntimeError("no content chunk")
    prompt_tokens=(usage or {}).get("prompt_tokens") or (timings or {}).get("prompt_n")
    comp_tokens=((usage or {}).get("completion_tokens") or (timings or {}).get("predicted_n") or nchunks)
    total=t1-t0; ttft_s=ttft-t0; decode_s=max(total-ttft_s,1e-6)
    full=text+reason
    return {"prompt_tokens":prompt_tokens,"completion_tokens":comp_tokens,"finish":finish,
            "total_s":round(total,2),"ttft_s":round(ttft_s,3),
            "decode_tps_wall":round(comp_tokens/decode_s,1),
            "prefill_tps_wall":round(prompt_tokens/ttft_s,1) if prompt_tokens else None,
            "needle_hit":("VOLTA-7742-AC922" in full),"thethe":len(re.findall("TheTheThe",full)),
            "cache_n":(timings or {}).get("cache_n"),
            "answer_head":full[:200].replace("\n"," ")}
def med(vals): return round(statistics.median(vals),1) if vals else None
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--server",default="8080")
    ap.add_argument("--tier",default="30k")
    ap.add_argument("--runs",type=int,default=30)
    args=ap.parse_args()
    url=f"http://127.0.0.1:{args.server}/v1/chat/completions"
    model="qwen4-35b-a3b-udq4xl"; key="***"
    ms=requests.get(f"http://127.0.0.1:{args.server}/v1/models",headers={"Authorization":"Bearer "+key},timeout=10).json()
    model=ms["data"][0]["id"]
    corpus=load_corpus()
    print(f"[corpus] {len(corpus)} chars",flush=True)
    calib_base=360000+(int(time.time())%60)*12000
    ctext=corpus[calib_base:calib_base+16000]
    npos=int(len(ctext)*0.2)
    probe=ctext[:npos]+NEEDLE+ctext[npos:]+QUESTION
    c0=run_stream(url,key,model,probe,max_tokens=4)
    ratio=len(probe)/c0["prompt_tokens"] if c0["prompt_tokens"] else 3.8
    print(f"[calib] off={calib_base} prompt_tokens={c0['prompt_tokens']} ratio={ratio:.3f}",flush=True)
    target={"30k":30000,"121k":121000,"2k":2000,"8k":8000}[args.tier]
    runs=[]
    for i in range(args.runs):
        p=build_prompt(corpus,target,ratio,i,0)
        try:
            res=run_stream(url,key,model,p,max_tokens=256)
        except Exception as e:
            res={"error":str(e)[:200]}
        res["run"]=i; runs.append(res)
        print(f"[run{i}] hit={res.get('needle_hit')} thethe={res.get('thethe')} comp={res.get('completion_tokens')} finish={res.get('finish')} cache_n={res.get('cache_n')} dec={res.get('decode_tps_wall')} head={res.get('answer_head','')[:90]!r}",flush=True)
        time.sleep(2)
    hits=sum(1 for r in runs if r.get("needle_hit"))
    thet=sum(1 for r in runs if (r.get("thethe") or 0)>0)
    summary={"tier":args.tier,"runs":args.runs,"needle_hits":hits,"runs_with_theethe":thet,
             "decode_tps_med":med([r["decode_tps_wall"] for r in runs if r.get("decode_tps_wall")]),
             "prefill_tps_med":med([r["prefill_tps_wall"] for r in runs if r.get("prefill_tps_wall")]),
             "ttft_s_med":med([r["ttft_s"] for r in runs if r.get("ttft_s")]),
             "prompt_tokens_med":med([r["prompt_tokens"] for r in runs if r.get("prompt_tokens")])}
    print(f"[SUMMARY] {json.dumps(summary,ensure_ascii=False)}",flush=True)
    with open(f"/mnt/hp-ex900/volta/w6-needle30-{args.tier}-results.json","w") as fh:
        json.dump({"summary":summary,"runs":runs},fh,ensure_ascii=False,indent=1)
    print("[saved]",flush=True)
if __name__=="__main__": main()
