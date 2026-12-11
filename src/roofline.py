"""Analytical roofline model of autoregressive decoding with a quantized KV cache.

Per decode step (batch B, context T) for a dense decoder:
  bytes = weight_bytes + B * T * kv_bytes_per_token
  flops = 2 * P * B + 4 * L * d * T * B            (matmuls + attention)
  time  = max(bytes / BW, flops / PEAK)
Metadata: one fp16 scale and one fp16 zero point per group of G=64 elements
(+0.5 bit/element). Per-channel (KIVI-style) caches additionally keep a
full-precision residual window of R tokens.
"""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Vendor datasheet numbers (dense fp16/bf16 tensor-core peak, HBM bandwidth).
HW = {
    "A100-80GB SXM": {"bw": 2.039e12, "peak": 312e12, "mem": 80e9},
    "H100 SXM": {"bw": 3.35e12, "peak": 989e12, "mem": 80e9},
}
# GPT-NeoX/Pythia shapes (layers, d_model, params).
MODELS = {
    "Pythia-1.4B": {"L": 24, "d": 2048, "P": 1.41e9},
    "Pythia-6.9B": {"L": 32, "d": 4096, "P": 6.86e9},
    "Pythia-12B": {"L": 36, "d": 5120, "P": 11.8e9},
}
G = 64


def kv_bits(scheme, bits, T, R=128):
    """Average stored bits per KV element."""
    if scheme == "fp16":
        return 16.0
    q = bits + 32.0 / G
    if scheme == "per-token":
        return q
    if scheme == "per-channel":  # residual window kept in fp16
        r = min(R, T)
        return ((T - r) * q + r * 16.0) / T
    raise ValueError(scheme)


def step(model, hw, B, T, scheme, bits):
    m, h = MODELS[model], HW[hw]
    kv_bytes = 2 * m["L"] * m["d"] * kv_bits(scheme, bits, T) / 8
    byts = 2 * m["P"] + B * T * kv_bytes
    flops = 2 * m["P"] * B + 4 * m["L"] * m["d"] * T * B
    t = max(byts / h["bw"], flops / h["peak"])
    fits = 2 * m["P"] + B * T * kv_bytes <= h["mem"]
    return {"tok_s": B / t, "kv_share": B * T * kv_bytes / byts, "fits": fits,
            "ai": flops / byts}


def max_batch(model, hw, T, scheme, bits):
    m, h = MODELS[model], HW[hw]
    kv_bytes = 2 * m["L"] * m["d"] * kv_bits(scheme, bits, T) / 8
    return int((h["mem"] - 2 * m["P"]) // (T * kv_bytes))


if __name__ == "__main__":
    out = {"ctx": [], "rows": []}
    ctxs = [512 * 2**i for i in range(9)]  # 512 .. 131072
    out["ctx"] = ctxs
    for model in MODELS:
        for hw in HW:
            for scheme, bits in (("fp16", 16), ("per-token", 4), ("per-channel", 4),
                                 ("per-token", 2), ("per-channel", 2)):
                for B in (1, 16, 64):
                    row = {"model": model, "hw": hw, "scheme": scheme, "bits": bits, "B": B,
                           "tok_s": [], "kv_share": [], "fits": []}
                    for T in ctxs:
                        r = step(model, hw, B, T, scheme, bits)
                        for k in ("tok_s", "kv_share", "fits"):
                            row[k].append(r[k])
                    out["rows"].append(row)
                row = {"model": model, "hw": hw, "scheme": scheme, "bits": bits,
                       "max_batch": [max_batch(model, hw, T, scheme, bits) for T in ctxs]}
                out["rows"].append(row)
    with open(os.path.join(ROOT, "results", "roofline.json"), "w") as f:
        json.dump(out, f)
    # quick printout
    for T in (4096, 32768):
        for scheme, bits in (("fp16", 16), ("per-token", 4), ("per-channel", 4), ("per-token", 2)):
            r = step("Pythia-6.9B", "H100 SXM", 16, T, scheme, bits)
            print(f"6.9B H100 B=16 T={T:6d} {scheme:11s} {bits:2d}b  {r['tok_s']:8.0f} tok/s "
                  f"KV share {r['kv_share']:.2f} fits {r['fits']} "
                  f"maxB {max_batch('Pythia-6.9B', 'H100 SXM', T, scheme, bits)}")
