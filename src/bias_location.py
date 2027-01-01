"""Where does the Pythia key bias live: rotary or non-rotary channels?

Weight-only analysis (no forward passes). For each GPT-NeoX checkpoint, split
the key part of every layer's fused QKV bias into the first r = D * rotary_pct
channels of each head (rotated by RoPE) and the remaining D - r channels (not
rotated). A bias in the non-rotary channels adds q . b to every logit in a
softmax row, so it cancels exactly and gets zero gradient; only the rotary
part can affect the output.

Usage:  python bias_location.py      -> results/bias_location.jsonl
"""
import json
import os
import sys

import torch
from huggingface_hub import hf_hub_download, list_repo_files
from safetensors import safe_open

ROOT = os.path.join(os.path.dirname(__file__), "..")
OUT = os.path.join(ROOT, "results", "bias_location.jsonl")

FINAL = ["EleutherAI/pythia-70m", "EleutherAI/pythia-160m", "EleutherAI/pythia-410m",
         "EleutherAI/pythia-1b", "EleutherAI/pythia-2.8b"]
STEPS_70M = [0, 512, 1000, 2000, 4000, 8000, 16000, 33000, 66000, 143000]


def key_bias(name, rev):
    cfg = json.load(open(hf_hub_download(name, "config.json", revision=rev)))
    H, hid = cfg["num_attention_heads"], cfg["hidden_size"]
    D = hid // H
    pct = cfg.get("rotary_pct", 0.25)
    r = int(D * pct)
    files = [f for f in list_repo_files(name, revision=rev) if f.endswith(".safetensors")]
    out = {}
    for fn in files:
        p = hf_hub_download(name, fn, revision=rev)
        with safe_open(p, "pt") as f:
            for k in f.keys():
                if k.endswith("attention.query_key_value.bias"):
                    li = int(k.split(".layers.")[1].split(".")[0])
                    out[li] = f.get_tensor(k).float().view(H, 3, D)[:, 1, :]
    return [out[i] for i in sorted(out)], r


def summarize(name, rev, step):
    bs, r = key_bias(name, rev)
    rot = torch.cat([b[:, :r].flatten() for b in bs])
    non = torch.cat([b[:, r:].flatten() for b in bs])
    e_rot, e_non = float((rot ** 2).sum()), float((non ** 2).sum())
    return {"model": name, "rev": rev, "step": step, "n_layers": len(bs), "rot_channels": r,
            "rms_rot": float(rot.pow(2).mean().sqrt()), "rms_nonrot": float(non.pow(2).mean().sqrt()),
            "energy_share_rot": e_rot / (e_rot + e_non) if e_rot + e_non > 0 else None}


def main():
    jobs = [(n, "main", 143000) for n in FINAL]
    jobs += [("EleutherAI/pythia-70m", f"step{s}", s) for s in STEPS_70M if s != 143000]
    done = set()
    if os.path.exists(OUT):
        done = {(j["model"], j["rev"]) for j in map(json.loads, open(OUT))}
    for name, rev, step in jobs:
        if (name, rev) in done:
            continue
        row = summarize(name, rev, step)
        print(json.dumps(row), flush=True)
        with open(OUT, "a") as f:
            f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    sys.exit(main())
