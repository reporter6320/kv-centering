"""Does Adam grow a key bias that the loss cannot see?

In a RoPE model the key bias in the *non-rotary* channels adds q.b to every logit of a
query, so softmax cancels it and its gradient through attention is exactly zero; only
rounding makes it nonzero. Adam divides each coordinate's update by that coordinate's own
gradient RMS, so a pure-noise gradient still gets a step of size ~lr. This script trains
a tiny GPT-NeoX (Pythia architecture: rotary on 25% of channels, QKV bias initialised to
zero) on WikiText-2 under several settings and logs the RMS of the key bias in rotary and
non-rotary channels.

  python3 bias_drift.py            # all settings, writes results/drift.jsonl
"""
import json
import os
import sys
import time

import torch
from transformers import AutoTokenizer, GPTNeoXConfig, GPTNeoXForCausalLM

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results", "drift.jsonl")
STEPS, BATCH, SEQ, LR = 3000, 16, 128, 1e-3
SETTINGS = {  # name: (autocast dtype or None, optimizer, eps)
    "adam-fp32": (None, "adam", 1e-8),
    "adam-bf16": (torch.bfloat16, "adam", 1e-8),
    "adam-bf16-eps1e-3": (torch.bfloat16, "adam", 1e-3),
    "sgd-bf16": (torch.bfloat16, "sgd", None),
}


def data(tok):
    from datasets import load_dataset

    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    ids = tok("\n\n".join(ds["text"]), return_tensors="pt").input_ids[0]
    n = ids.numel() // SEQ
    return ids[: n * SEQ].view(n, SEQ)


def bias_rms(model):
    c = model.config
    H, D = c.num_attention_heads, c.hidden_size // c.num_attention_heads
    r = int(D * c.rotary_pct) if hasattr(c, "rotary_pct") else D // 4
    rot = non = 0.0
    for L in model.gpt_neox.layers:
        b = L.attention.query_key_value.bias.detach().float().view(H, 3, D)[:, 1]
        rot += b[:, :r].pow(2).mean().item()
        non += b[:, r:].pow(2).mean().item()
    n = len(model.gpt_neox.layers)
    return (rot / n) ** 0.5, (non / n) ** 0.5


def train(name, X, vocab):
    amp, opt_name, eps = SETTINGS[name]
    torch.manual_seed(0)
    cfg = GPTNeoXConfig(vocab_size=vocab, hidden_size=128, num_hidden_layers=2, num_attention_heads=4,
                        intermediate_size=512, max_position_embeddings=SEQ, rotary_pct=0.25,
                        partial_rotary_factor=0.25, use_parallel_residual=True)
    m = GPTNeoXForCausalLM(cfg)
    for L in m.gpt_neox.layers:  # Pythia initialises biases to zero
        torch.nn.init.zeros_(L.attention.query_key_value.bias)
    dec = [p for n, p in m.named_parameters() if p.dim() >= 2]
    nodec = [p for n, p in m.named_parameters() if p.dim() < 2]
    groups = [{"params": dec, "weight_decay": 0.01}, {"params": nodec, "weight_decay": 0.0}]
    opt = (torch.optim.AdamW(groups, lr=LR, eps=eps, betas=(0.9, 0.95)) if opt_name == "adam"
           else torch.optim.SGD(groups, lr=0.3, momentum=0.9))
    g = torch.Generator().manual_seed(1)
    t0 = time.time()
    for step in range(STEPS + 1):
        if step % 250 == 0:
            rot, non = bias_rms(m)
            row = {"setting": name, "step": step, "bias_rms_rot": rot, "bias_rms_nonrot": non}
            if step:
                row["loss"] = loss.item()
            with open(OUT, "a") as f:
                f.write(json.dumps(row) + "\n")
            print(f"{name:20s} step {step:5d}  rot {rot:.4f}  non-rot {non:.4f}  "
                  f"loss {row.get('loss', float('nan')):.3f}  ({time.time() - t0:.0f}s)", flush=True)
        if step == STEPS:
            break
        x = X[torch.randint(0, X.shape[0], (BATCH,), generator=g)]
        with torch.autocast("cpu", dtype=amp, enabled=amp is not None):
            loss = m(x, labels=x).loss
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()


if __name__ == "__main__":
    torch.set_num_threads(2)
    tok = AutoTokenizer.from_pretrained("EleutherAI/pythia-70m")
    X = data(tok)
    done = set()
    if os.path.exists(OUT):
        done = {r["setting"] for r in map(json.loads, open(OUT)) if r["step"] == STEPS}
    for name in sys.argv[1:] or SETTINGS:
        if name not in done:
            train(name, X, len(tok))
