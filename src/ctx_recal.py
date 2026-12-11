"""Long context, recalibrated: key mean and scales from 2048-token windows (4 x 2048 tokens)."""
import json
import os
import sys

import torch
from transformers import AutoTokenizer

import kvq
from ctx import CFGS, NSEQ, OUT, SEQ
from sweep import drop_cache

name = sys.argv[1] if len(sys.argv) > 1 else "EleutherAI/pythia-410m"
dtype = torch.bfloat16 if "2.8b" in name else torch.float32
tok = AutoTokenizer.from_pretrained(name)
ev = kvq.load_eval_tokens(tok, NSEQ, SEQ)
cal = kvq.load_calib_tokens(tok, 4, 2048)
m = kvq.load_model(name, "main", dtype)
kvq.calibrate_center(m, cal)
for c in CFGS:
    if not (c.center_k or c.smooth_k):
        continue
    p = kvq.perplexity(m, ev, c, batch=2)
    with open(OUT, "a") as f:
        f.write(json.dumps({"model": name, "cfg": c.name() + "+cal2048", "ppl": p, "seq": SEQ}) + "\n")
    print(name, SEQ, c.name() + "+cal2048", round(p, 3), flush=True)
drop_cache(name)
