"""Downstream check: LAMBADA (OpenAI version) last-word accuracy under KV-cache key quantization.

A passage counts as correct if every token of the final word is the greedy prediction.
Passages are batched only with passages of identical token length (no padding), so padding
never enters a per-channel quantization group. Fixed random subset of N passages (seed 0).
Resumable: rows already in results/H_lambada.jsonl are skipped.
"""
import json
import os
import random
import sys
from collections import defaultdict

import torch
from datasets import load_dataset
from transformers import AutoTokenizer

import kvq
from kvq import KVConfig as C
from sweep import drop_cache

torch.set_num_threads(os.cpu_count())
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results", os.environ.get("LAMBADA_OUT", "H_lambada.jsonl"))
N = int(os.environ.get("N_LAMBADA", 1000))
# SHARD="a:b" evaluates passages idx[a:b] of the same seeded shuffle instead of idx[:N]
SHARD = os.environ.get("SHARD")
CFGS = [C(), C("tok", 4),
        C("tok", 4, center_k=True, smooth_k=1, rotate_k=True),
        C("tok", 4, center_pos=True, smooth_k=1, rotate_k=True), C("ch", 4),
        C("tok", 2, center_k=True, smooth_k=0.5, rotate_k=True),
        C("tok", 2, center_pos=True, smooth_k=0.5, rotate_k=True), C("ch", 2)]
MODELS = ["EleutherAI/pythia-410m", "EleutherAI/pythia-1b", "EleutherAI/pythia-1.4b",
          "HuggingFaceTB/SmolLM2-360M", "Qwen/Qwen2.5-0.5B", "EleutherAI/pythia-2.8b"]


def examples(tok):
    d = load_dataset("EleutherAI/lambada_openai", "default", split="test")
    idx = list(range(len(d)))
    random.Random(0).shuffle(idx)
    out = []
    a, b = map(int, SHARD.split(":")) if SHARD else (0, N)
    for i in sorted(idx[a:b]):
        ctx, word = d[i]["text"].rsplit(" ", 1)
        c = tok(ctx, add_special_tokens=False).input_ids
        w = tok(" " + word, add_special_tokens=False).input_ids
        out.append((i, c, w))
    return out


@torch.inference_mode()
def accuracy(model, exs, cfg, batch=16):
    kvq.STATE.cfg = cfg
    by_len = defaultdict(list)
    for e in exs:
        by_len[len(e[1]) + len(e[2])].append(e)
    hits = {}
    for L, group in sorted(by_len.items()):
        for j in range(0, len(group), batch):
            g = group[j : j + batch]
            x = torch.tensor([c + w for _, c, w in g])
            pred = model(x).logits.argmax(-1)
            for r, (i, c, w) in enumerate(g):
                p = pred[r, len(c) - 1 : len(c) - 1 + len(w)].tolist()
                hits[i] = int(p == w)
    kvq.STATE.cfg = C()
    return hits


def done():
    if not os.path.exists(OUT):
        return set()
    return {(r["model"], r["cfg"]) for r in map(json.loads, open(OUT))}


if __name__ == "__main__":
    for name in sys.argv[1:] or MODELS:
        need = [c for c in CFGS if (name, c.name()) not in done()]
        if not need:
            continue
        dtype = torch.bfloat16 if "2.8b" in name else torch.float32
        tok = AutoTokenizer.from_pretrained(name)
        exs = examples(tok)
        cal = kvq.load_calib_tokens(tok, 16, 512)
        m = kvq.load_model(name, "main", dtype)
        kvq.calibrate_center(m, cal)
        kvq.calibrate_pos(m, cal)
        for c in need:
            h = accuracy(m, exs, c)
            ids = sorted(h)
            acc = sum(h.values()) / len(h)
            with open(OUT, "a") as f:
                f.write(json.dumps({"model": name, "cfg": c.name(), "acc": acc, "n": len(h), "shard": SHARD,
                                    "hits": "".join(str(h[i]) for i in ids)}) + "\n")
            print(name, c.name(), round(100 * acc, 2), flush=True)
        del m
        drop_cache(name)
