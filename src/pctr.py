"""Position-aware key centering (RoPE-aware): 512- and 2048-token evaluation.

Calibration: 16 x 512 WikiText-2 train tokens (same as everywhere else).
Resumable: rows already in results/G_ppl.jsonl are skipped.
"""
import json
import os
import sys

import torch
from transformers import AutoTokenizer

import kvq
from kvq import KVConfig as C
from sweep import drop_cache

torch.set_num_threads(os.cpu_count())
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results", "G_ppl.jsonl")
CFGS = [C(center_pos=True),
        C("tok", 4, center_pos=True), C("tok", 4, center_pos=True, smooth_k=1),
        C("tok", 4, center_pos=True, smooth_k=1, rotate_k=True),
        C("tok", 4, center_pos=True, rotate_k=True),
        C("tok", 3, center_pos=True, smooth_k=1, rotate_k=True),
        C("tok", 2, center_pos=True, smooth_k=0.5, rotate_k=True),
        C("tok", 2, center_pos=True, smooth_k=1, rotate_k=True),
        # matched baselines: constant centering with the same transforms, and per-channel
        C(), C("tok", 4, center_k=True, smooth_k=1, rotate_k=True), C("tok", 4, center_k=True, rotate_k=True),
        C("tok", 3, center_k=True, smooth_k=1, rotate_k=True),
        C("tok", 2, center_k=True, smooth_k=1, rotate_k=True),
        C("tok", 2, center_k=True, smooth_k=0.5, rotate_k=True),
        C("ch", 4), C("ch", 3), C("ch", 2)]
# Reduced set for 4096/8192-token windows (LONG=1)
CFGS_LONG = [C(), C("tok", 4), C("tok", 4, center_k=True, smooth_k=1, rotate_k=True),
             C("tok", 4, center_pos=True, smooth_k=1, rotate_k=True), C("tok", 4, center_pos=True, rotate_k=True),
             C("tok", 4, center_k=True, rotate_k=True), C("ch", 4),
             C("tok", 2, center_k=True, smooth_k=0.5, rotate_k=True),
             C("tok", 2, center_pos=True, smooth_k=0.5, rotate_k=True), C("ch", 2)]
N_SEQ = {512: 32, 2048: 8, 4096: 8, 8192: 4}
BATCH = {512: 8, 2048: 2, 4096: 1, 8192: 1}
MODELS = ["EleutherAI/pythia-70m", "EleutherAI/pythia-160m", "EleutherAI/pythia-410m",
          "EleutherAI/pythia-1b", "EleutherAI/pythia-1.4b", "EleutherAI/pythia-2.8b"]


def done():
    if not os.path.exists(OUT):
        return set()
    return {(r["model"], r["seq"], r["cfg"]) for r in map(json.loads, open(OUT))}


if __name__ == "__main__":
    seqs = [int(s) for s in os.environ.get("SEQS", "512,2048").split(",")]
    if os.environ.get("LONG"):
        CFGS = CFGS_LONG
    for name in sys.argv[1:] or MODELS:
        todo = [(s, c) for s in seqs for c in CFGS if (name, s, c.name()) not in done()]
        if not todo:
            continue
        dtype = torch.bfloat16 if "2.8b" in name else torch.float32
        tok = AutoTokenizer.from_pretrained(name)
        cal = kvq.load_calib_tokens(tok, 16, 512)
        m = kvq.load_model(name, "main", dtype)
        kvq.calibrate_center(m, cal)
        kvq.calibrate_pos(m, cal)
        for s in seqs:
            ev = kvq.load_eval_tokens(tok, N_SEQ[s], s)
            for c in [c for (ss, c) in todo if ss == s]:
                p = kvq.perplexity(m, ev, c, batch=BATCH[s])
                with open(OUT, "a") as f:
                    f.write(json.dumps({"model": name, "cfg": c.name(), "ppl": p, "seq": s}) + "\n")
                print(name, s, c.name(), round(p, 3), flush=True)
        del m
        drop_cache(name)
