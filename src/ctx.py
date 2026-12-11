"""Longer context: evaluate 2048-token windows while calibrating on 512-token windows.

Resumable: rows already in results/F_ppl.jsonl are skipped.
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
OUT = os.path.join(ROOT, "results", "F_ppl.jsonl")
CFGS = [C(), C("tok", 4), C("tok", 4, center_k=True), C("tok", 4, center_k=True, smooth_k=1),
        C("tok", 4, center_k=True, rotate_k=True), C("ch", 4),
        C("tok", 2, center_k=True, smooth_k=0.5, rotate_k=True), C("ch", 2)]
SEQ, NSEQ = 2048, 8


def done():
    if not os.path.exists(OUT):
        return set()
    return {(r["model"], r["cfg"]) for r in map(json.loads, open(OUT))}


if __name__ == "__main__":
    for name in sys.argv[1:] or ["EleutherAI/pythia-410m", "EleutherAI/pythia-1.4b", "EleutherAI/pythia-2.8b"]:
        need = [c for c in CFGS if (name, c.name()) not in done()]
        if not need:
            continue
        dtype = torch.bfloat16 if "2.8b" in name else torch.float32
        tok = AutoTokenizer.from_pretrained(name)
        ev = kvq.load_eval_tokens(tok, NSEQ, SEQ)
        cal = kvq.load_calib_tokens(tok, 16, 512)
        m = kvq.load_model(name, "main", dtype)
        kvq.calibrate_center(m, cal)
        for c in need:
            p = kvq.perplexity(m, ev, c, batch=2)
            with open(OUT, "a") as f:
                f.write(json.dumps({"model": name, "cfg": c.name(), "ppl": p, "seq": SEQ}) + "\n")
            print(name, SEQ, c.name(), round(p, 3), flush=True)
        del m
        drop_cache(name)
