"""Test the 'bits recovered by centering' model layer by layer.

Prediction: per-token quantization noise scales with the range of the whole key
vector; centering removes the constant part, so the noise on keys shrinks by
about 1/(1 - rho_K), i.e. centering recovers 0.5*log2(1/(1 - rho_K)) bits.
Measured: 0.5*log2(noise_naive / noise_centered) for b-bit per-token keys, where
noise is measured on the informative (centred) component in both cases.
"""
import json
import os
import sys

import torch
from transformers import AutoTokenizer

import kvq

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
torch.set_num_threads(int(os.environ.get("THREADS", "1")))
models = sys.argv[1:] or ["EleutherAI/pythia-70m", "EleutherAI/pythia-160m"]
out = []
for name in models:
    rev = "main"
    if "@" in name:
        name, rev = name.split("@")
    tok = AutoTokenizer.from_pretrained(name)
    toks = kvq.load_eval_tokens(tok, 8, 512)
    m = kvq.load_model(name, rev)
    keys = {}

    def grab(module, query, key, value, attention_mask, **kw):
        keys.setdefault(module.layer_idx, []).append(key[:, :, 1:].float())
        from transformers.integrations.sdpa_attention import sdpa_attention_forward
        return sdpa_attention_forward(module, query, key, value, attention_mask, **kw)

    from transformers import AttentionInterface
    AttentionInterface.register("grab", grab)
    m.config._attn_implementation = "grab"
    with torch.inference_mode():
        for i in range(0, 8, 4):
            m(toks[i:i + 4])
    for li, ks in sorted(keys.items()):
        k = torch.cat(ks, 0)  # [B, H, T, D]
        mu = k.mean(dim=(0, 2), keepdim=True)
        rho = (mu.pow(2).sum() / k.pow(2).mean(dim=(0, 2)).sum()).item()
        kc = k - mu
        row = {"model": name, "rev": rev, "layer": li, "rho": rho,
               "pred_bits": 0.5 * torch.log2(torch.tensor(1 / max(1 - rho, 1e-6))).item()}
        for b in (2, 3, 4, 8):
            n_naive = (kvq.quant_per_token(k, b, 64) - k).pow(2).mean().item()
            n_ctr = (kvq.quant_per_token(kc, b, 64) - kc).pow(2).mean().item()
            row[f"meas_bits_{b}"] = 0.5 * torch.log2(torch.tensor(n_naive / n_ctr)).item()
        out.append(row)
        print(f"{name} L{li:2d} rho={rho:.3f} pred={row['pred_bits']:.2f} "
              f"meas4={row['meas_bits_4']:.2f} meas2={row['meas_bits_2']:.2f}", flush=True)
    del m
with open(os.path.join(ROOT, "results", "bits.jsonl"), "a") as f:
    for r in out:
        f.write(json.dumps(r) + "\n")
