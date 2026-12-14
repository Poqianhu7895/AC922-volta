#!/usr/bin/env python3
# w6-probe.py -- known-answer corruption probe (W6-2, v13g vs v14)
import json, urllib.request, re
KEY="***"; URL="http://127.0.0.1:8080/v1/chat/completions"
_ms=json.loads(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8080/v1/models",headers={"Authorization":"Bearer "+KEY}),timeout=10).read())
MODEL=_ms["data"][0]["id"]
print("[model]",MODEL,flush=True)
def ask(prompt, max_tokens=64):
    body=json.dumps({"model":MODEL,"messages":[{"role":"user","content":prompt}],"max_tokens":max_tokens,"temperature":0,"stream":True}).encode()
    req=urllib.request.Request(URL,data=body,headers={"Authorization":f"Bearer {KEY}","Content-Type":"application/json"})
    text,reason,finish,ntok="","",None,0
    with urllib.request.urlopen(req,timeout=300) as r:
        for raw in r:
            line=raw.decode("utf-8","replace").strip()
            if not line.startswith("data:"): continue
            p=line[5:].strip()
            if p=="[DONE]": break
            try: ev=json.loads(p)
            except Exception: continue
            ch=(ev.get("choices") or [{}])[0]
            d=ch.get("delta") or {}
            if d.get("content"): text+=d["content"]
            if d.get("reasoning_content"): reason+=d["reasoning_content"]
            if ch.get("finish_reason"): finish=ch["finish_reason"]
            u=ev.get("usage")
            if u and u.get("completion_tokens"): ntok=u["completion_tokens"]
    return text,reason,finish,ntok
PROMPTS=[("The capital of France is",64),("Count from 1 to 20, separated by commas.",96),("List the first five planets of the solar system.",64),("What is 17 * 23? Answer with just the number.",64)]
for p,mt in PROMPTS:
    t,r,f,n=ask(p,mt)
    full=t+r
    tt=len(re.findall("TheTheThe",full))
    print("PROMPT:",repr(p))
    print("  finish:",f,"tokens:",n,"TheTheThe:",tt)
    print("  content  :",repr(t[:160]))
    print("  reasoning:",repr(r[:120]),flush=True)
