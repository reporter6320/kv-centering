"""Does the numerical gradient on Pythia's non-rotary key bias point the way the bias moved?

In exact arithmetic the gradient on the non-rotary part of the key bias is 0
(softmax shift invariance). In floating point it is not. If that leftover
gradient has a consistent sign, Adam (which divides by the gradient's RMS)
turns it into full-size steps, and the bias drifts linearly.

For Pythia-70M at step A we compute the gradient of the LM loss on the key
bias over several batches, at fp32, bf16 and fp16, and compare -mean(grad)
with the bias change from step A to step B.

Usage:  python grad_sign.py [A] [B]      -> results/grad_sign.jsonl
"""
import json
import os
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from kvq import load_calib_tokens

ROOT = os.path.join(os.path.dirname(__file__), "..")
OUT = os.path.join(ROOT, "results", "grad_sign.jsonl")
NAME = "EleutherAI/pythia-70m"
N_BATCH, BS, SEQ = 12, 4, 512


def kbias_views(model):
    c = model.config
    H = c.num_attention_heads
    D = c.hidden_size // H
    r = int(D * 0.25)
    return [layer.attention.query_key_value for layer in model.gpt_neox.layers], H, D, r


def split(t, H, D, r):
    k = t.view(H, 3, D)[:, 1, :]
    return k[:, :r].flatten(), k[:, r:].flatten()


def bias_vec(rev):
    m = AutoModelForCausalLM.from_pretrained(NAME, revision=rev, torch_dtype=torch.float32)
    lins, H, D, r = kbias_views(m)
    rot = torch.cat([split(l.bias.detach(), H, D, r)[0] for l in lins])
    non = torch.cat([split(l.bias.detach(), H, D, r)[1] for l in lins])
    return rot, non


def main(a="step33000", b="step66000"):
    tok = AutoTokenizer.from_pretrained(NAME)
    X = load_calib_tokens(tok, N_BATCH * BS, SEQ)
    rot_a, non_a = bias_vec(a)
    rot_b, non_b = bias_vec(b)
    d_rot, d_non = rot_b - rot_a, non_b - non_a
    for dtype in (torch.float32, torch.bfloat16):  # fp16 backward is impractically slow on CPU
        m = AutoModelForCausalLM.from_pretrained(NAME, revision=a, torch_dtype=dtype,
                                                 attn_implementation="eager")
        m.train(False)
        lins, H, D, r = kbias_views(m)
        g_rot, g_non = [], []
        for i in range(N_BATCH):
            m.zero_grad(set_to_none=True)
            x = X[i * BS:(i + 1) * BS]
            out = m(input_ids=x, labels=x)
            out.loss.float().backward()
            g_rot.append(torch.cat([split(l.bias.grad.float(), H, D, r)[0] for l in lins]))
            g_non.append(torch.cat([split(l.bias.grad.float(), H, D, r)[1] for l in lins]))
        for part, G, d in (("rot", torch.stack(g_rot), d_rot), ("nonrot", torch.stack(g_non), d_non)):
            mg = G.mean(0)
            # Adam-like signal-to-noise per coordinate: |mean| / rms over batches
            snr = (mg.abs() / G.pow(2).mean(0).sqrt().clamp_min(1e-30)).mean()
            big = d.abs() > d.abs().median()
            row = {"model": NAME, "rev_a": a, "rev_b": b, "dtype": str(dtype).split(".")[-1],
                   "part": part, "grad_rms": float(G.pow(2).mean().sqrt()),
                   "cos_negmeangrad_delta": float(torch.nn.functional.cosine_similarity(-mg, d, 0)),
                   "sign_agree": float(((-mg).sign() == d.sign()).float().mean()),
                   "sign_agree_bigdelta": float(((-mg[big]).sign() == d[big].sign()).float().mean()),
                   "batch_sign_consistency": float((G.sign() == mg.sign()).float().mean()),
                   "adam_snr": float(snr), "delta_rms": float(d.pow(2).mean().sqrt())}
            print(json.dumps(row), flush=True)
            with open(OUT, "a") as f:
                f.write(json.dumps(row) + "\n")
        del m


if __name__ == "__main__":
    main(*sys.argv[1:3])
