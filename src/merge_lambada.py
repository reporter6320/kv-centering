"""Merge LAMBADA results: first 1000 passages (H_lambada.jsonl) + shard 1000:5153 files
into results/H_lambada_full.jsonl (5153 passages). Hit strings are concatenated in the same
order for every configuration, so paired tests remain valid."""
import glob
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(ROOT, "results")
base = {(r["model"], r["cfg"]): r for r in map(json.loads, open(os.path.join(R, "H_lambada.jsonl")))}
shard = {}
for f in glob.glob(os.path.join(R, "H_lambada_shard*.jsonl")):
    for r in map(json.loads, open(f)):
        assert r.get("shard") == "1000:5153", (f, r.get("shard"))
        shard[(r["model"], r["cfg"])] = r
out = []
for k, b in base.items():
    if k not in shard:
        continue
    s = shard[k]
    hits = b["hits"] + s["hits"]
    out.append({"model": k[0], "cfg": k[1], "acc": hits.count("1") / len(hits), "n": len(hits), "hits": hits})
with open(os.path.join(R, "H_lambada_full.jsonl"), "w") as f:
    for r in out:
        f.write(json.dumps(r) + "\n")
print(f"merged {len(out)} rows; models: {sorted({r['model'] for r in out})}")
