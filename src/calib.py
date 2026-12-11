"""Calibration robustness: how much does the calibrated key mean depend on its data?

Calibration sources (evaluation is always WikiText-2 test):
  wiki    : 16 x 512 tokens of WikiText-2 train (the paper's default)
  code    : 16 x 512 tokens of Python source (the interpreter's standard library)
  wiki512 : a single 512-token window of WikiText-2 train
  wiki64  : the first 64 tokens of that window
Resumable: rows already in results/calib.jsonl are skipped.
"""
import glob
import json
import os
import sys
import sysconfig

import torch
from transformers import AutoTokenizer

import kvq
from kvq import KVConfig as C

torch.set_num_threads(os.cpu_count())
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results", "calib.jsonl")
CFGS = [C("tok", 4, center_k=True), C("tok", 4, center_k=True, smooth_k=1),
        C("tok", 2, center_k=True), C("tok", 2, center_k=True, smooth_k=0.5, rotate_k=True)]


def code_tokens(tok, n_seq, seq_len):
    files = sorted(glob.glob(os.path.join(sysconfig.get_paths()["stdlib"], "*.py")))
    text = "\n\n".join(open(f, errors="ignore").read() for f in files[:200])
    ids = tok(text, return_tensors="pt").input_ids[0]
    return ids[: n_seq * seq_len].view(n_seq, seq_len)


def done():
    if not os.path.exists(OUT):
        return set()
    return {(r["model"], r["calib"], r["cfg"]) for r in map(json.loads, open(OUT))}


def main(models):
    for name in models:
        tok = AutoTokenizer.from_pretrained(name)
        ev = kvq.load_eval_tokens(tok, 32, 512)
        wiki = kvq.load_calib_tokens(tok, 16, 512)
        sources = {"wiki": wiki, "code": code_tokens(tok, 16, 512),
                   "wiki512": wiki[:1], "wiki64": wiki[:1, :64]}
        d = done()
        if all((name, s, c.name()) in d for s in sources for c in CFGS):
            continue
        m = kvq.load_model(name)
        means = {}
        for src, toks in sources.items():
            kvq.calibrate_center(m, toks)
            means[src] = {li: v.clone() for li, v in kvq.STATE.k_center.items()}
            for c in CFGS:
                if (name, src, c.name()) in d:
                    continue
                p = kvq.perplexity(m, ev, c)
                row = {"model": name, "calib": src, "cfg": c.name(), "ppl": p}
                with open(OUT, "a") as f:
                    f.write(json.dumps(row) + "\n")
                print(name, src, c.name(), round(p, 3), flush=True)
        # how far the means are from the default (relative L2, averaged over layers)
        for src in ("code", "wiki512", "wiki64"):
            rel = [((means[src][li] - means["wiki"][li]).norm() / means["wiki"][li].norm()).item()
                   for li in means["wiki"]]
            row = {"model": name, "calib": src, "cfg": "mean_rel_diff", "ppl": sum(rel) / len(rel)}
            with open(OUT, "a") as f:
                f.write(json.dumps(row) + "\n")
            print(name, src, "relative mean difference", round(sum(rel) / len(rel), 4), flush=True)
        del m


if __name__ == "__main__":
    main(sys.argv[1:] or ["EleutherAI/pythia-410m", "EleutherAI/pythia-1.4b", "Qwen/Qwen2.5-0.5B"])
