"""Where does the pre-RoPE key mean come from?

For every attention layer the pre-RoPE key of a token is k = W_k x + b_k, where x is the
attention input (the residual stream after the attention layernorm). Its mean over tokens is

    mu = W_k E[x] + b_k,

so ||mu||^2 = ||b_k||^2 + ||W_k E[x]||^2 + 2 b_k . W_k E[x]. This script measures, per layer:

  * decomposition check: mu from W_k E[x] + b_k against the pre-RoPE key mean measured at
    the KV-cache hook (post-RoPE keys un-rotated exactly, as in kvq.calibrate_pos);
  * bias share: the shares of ||mu||^2 from b_k alone, W_k E[x] alone and the cross term
    (they sum to one; the cross term can be negative);
  * concentration of E[x]: share of ||E[x]||^2 in its top 1, 4 and 16 residual dimensions
    (massive activations), and how much of W_k E[x] those top-16 dimensions reproduce;
  * sink alignment: cosine between mu and the key of the first token (attention sink),
    per KV head and over the whole layer.

Token 0 is left out of every mean, as in kvq's calibration; it is used only as the sink key.
Statistics are accumulated in float64. Calibration data: 16 x 512 WikiText-2 training
tokens (kvq.load_calib_tokens).

  python src/mechanism.py                  # everything below, resumable
  python src/mechanism.py final B70m B410m C fig
  python src/mechanism.py selftest         # random-weight models, no downloads
"""
from __future__ import annotations

import json
import os
import sys
import time

import torch

import kvq

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES, FIG = os.path.join(ROOT, "results"), os.path.join(ROOT, "figures")
OUT = os.path.join(RES, "M_mech.jsonl")
N_CAL, SEQ, BATCH = 16, 512, 4
TOPK = (1, 4, 16)
FINAL_STEP = 143000  # Pythia "main" is step143000
FINALS = ["EleutherAI/pythia-70m", "EleutherAI/pythia-160m", "EleutherAI/pythia-410m",
          "EleutherAI/pythia-1b", "EleutherAI/pythia-2.8b"]
DYN = ["EleutherAI/pythia-70m", "EleutherAI/pythia-410m"]
OTHERS = ["HuggingFaceTB/SmolLM2-135M", "Qwen/Qwen2.5-0.5B"]


def steps_b():
    """STEPS_B from sweep.py, read from source so that importing sweep (and its settings) is avoided."""
    import ast

    src = open(os.path.join(ROOT, "src", "sweep.py")).read()
    for node in ast.parse(src).body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) == "STEPS_B":
            return ast.literal_eval(node.value)
    raise RuntimeError("STEPS_B not found in sweep.py")


# --------------------------------------------------------------------------- #
# Key projection of each layer
# --------------------------------------------------------------------------- #
def key_proj(layer, cfg):
    """(linear module, W_k [Hkv*D, hidden], b_k [Hkv*D], fn: linear output -> keys [..., Hkv*D]).

    GPT-NeoX fuses q, k, v: the output is viewed as [..., H, 3*D] and chunked into q | k | v,
    so the key rows of head h are h*3D + D ... h*3D + 2D - 1.
    """
    if hasattr(layer, "attention") and hasattr(layer.attention, "query_key_value"):
        lin = layer.attention.query_key_value
        H = cfg.num_attention_heads
        D = cfg.hidden_size // H
        W = lin.weight.detach().view(H, 3, D, -1)[:, 1].reshape(H * D, -1)
        b = (lin.bias.detach().view(H, 3, D)[:, 1].reshape(H * D) if lin.bias is not None
             else torch.zeros(H * D, dtype=W.dtype))

        def keys(out):
            return out.view(*out.shape[:-1], H, 3, D)[..., 1, :].reshape(*out.shape[:-1], H * D)

        return lin, W, b, keys
    lin = layer.self_attn.k_proj
    W = lin.weight.detach()
    b = lin.bias.detach() if lin.bias is not None else torch.zeros(W.shape[0], dtype=W.dtype)
    return lin, W, b, lambda out: out


def layers_of(model):
    base = getattr(model, "gpt_neox", None) or model.model
    return base.layers


# --------------------------------------------------------------------------- #
# Measurement
# --------------------------------------------------------------------------- #
@torch.inference_mode()
def measure(model, tokens, batch=BATCH):
    cfg = model.config
    layers = layers_of(model)
    acc, hooks, proj = {}, [], {}
    for li, layer in enumerate(layers):
        lin, W, b, keys = key_proj(layer, cfg)
        proj[li] = (W, b)
        acc[li] = {"sx": 0.0, "sxx": 0.0, "sk": 0.0, "skk": 0.0, "n": 0, "k0": []}

        def hook(mod, inp, out, li=li, keys=keys):
            a = acc[li]
            x = inp[0].double()
            k = keys(out).double()
            a["sx"] = a["sx"] + x[:, 1:].sum((0, 1))
            a["sxx"] += x[:, 1:].pow(2).sum().item()
            a["sk"] = a["sk"] + k[:, 1:].sum((0, 1))
            a["skk"] += k[:, 1:].pow(2).sum().item()
            a["n"] += x.shape[0] * (x.shape[1] - 1)
            a["k0"].append(k[:, 0])

        hooks.append(lin.register_forward_hook(hook))
    # measured pre-RoPE mean at the KV-cache hook (post-RoPE keys, exactly un-rotated)
    kvq.STATE.p_mean, kvq.STATE.calib_pos = {}, 1
    try:
        for i in range(0, tokens.shape[0], batch):
            model(tokens[i: i + batch])
    finally:
        kvq.STATE.calib_pos = 0
        for h in hooks:
            h.remove()
    meas = {li: (a[0] / a[1]).double().flatten() for li, a in kvq.STATE.p_mean.items()}
    kvq.STATE.p_mean = {}

    rows = []
    for li in range(len(layers)):
        a = acc[li]
        W, b = (t.double() for t in proj[li])
        n = a["n"]
        Ex = a["sx"] / n
        wex = W @ Ex
        mu = wex + b
        mu_lin = a["sk"] / n  # mean of the linear's key outputs (same computation, other order)
        m = meas[li]
        tot = mu.pow(2).sum()
        # concentration of E[x]
        e2 = Ex.pow(2)
        order = torch.argsort(e2, descending=True)
        conc = {f"ex_top{k}": (e2[order[:k]].sum() / e2.sum()).item() for k in TOPK}
        mask = torch.zeros_like(Ex)
        mask[order[:16]] = 1
        wex16 = W @ (Ex * mask)
        # sink alignment
        k0 = torch.cat(a["k0"])  # [N, Hkv*D]
        nh = cfg.num_key_value_heads if getattr(cfg, "num_key_value_heads", None) else cfg.num_attention_heads
        D = mu.numel() // nh
        cos_h = torch.nn.functional.cosine_similarity(k0.view(-1, nh, D), mu.view(1, nh, D), dim=-1)
        cos_f = torch.nn.functional.cosine_similarity(k0, mu[None], dim=-1)
        rows.append({
            "layer": li, "n_layers": len(layers), "n_tokens": n, "kv_heads": nh, "head_dim": D,
            "has_bias": bool(b.abs().sum() > 0),
            "mu_sq": tot.item(),
            "dec_relerr": ((mu - m).norm() / m.norm()).item(),
            "dec_relerr_linear": ((mu - mu_lin).norm() / mu_lin.norm()).item(),
            "share_bias": (b.pow(2).sum() / tot).item(),
            "share_wex": (wex.pow(2).sum() / tot).item(),
            "share_cross": (2 * (b @ wex) / tot).item(),
            "offset_share_pre": (tot / (a["skk"] / n)).item(),
            **conc,
            "ex_top4_dims": order[:4].tolist(),
            "ex_meanfrac": (e2.sum() / (a["sxx"] / n)).item(),
            "wex_top16_r2": (1 - (wex - wex16).pow(2).sum() / wex.pow(2).sum()).item(),
            "sink_cos_head": cos_h.mean().item(),
            "sink_cos_layer": cos_f.mean().item(),
            "sink_norm_ratio": (k0.norm(dim=-1) / mu.norm()).mean().item(),
        })
    return rows


# --------------------------------------------------------------------------- #
# Runs
# --------------------------------------------------------------------------- #
def done_keys():
    if not os.path.exists(OUT):
        return set()
    with open(OUT) as f:
        return {(r["model"], r["rev"]) for r in map(json.loads, f)}


def run(model, rev="main", step=None, dtype=torch.float32):
    if (model, rev) in done_keys():
        return
    from transformers import AutoTokenizer

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(model)
    cal = kvq.load_calib_tokens(tok, N_CAL, SEQ)
    m = kvq.load_model(model, rev, dtype)
    rows = measure(m, cal)
    del m
    with open(OUT, "a") as f:
        for r in rows:
            f.write(json.dumps({"model": model, "rev": rev, "step": step,
                                "dtype": str(dtype).replace("torch.", ""), **r}) + "\n")
    mean = lambda k: sum(r[k] for r in rows) / len(rows)  # noqa: E731
    print(f"== {model} {rev}: dec_relerr max {max(r['dec_relerr'] for r in rows):.1e}  "
          f"bias {mean('share_bias'):.2f} wex {mean('share_wex'):.2f} cross {mean('share_cross'):.2f}  "
          f"top1/4/16 {mean('ex_top1'):.2f}/{mean('ex_top4'):.2f}/{mean('ex_top16'):.2f}  "
          f"sink cos {mean('sink_cos_head'):.2f}  ({time.time() - t0:.0f}s)", flush=True)


def _drop_cache(model):
    import shutil

    from huggingface_hub.constants import HF_HUB_CACHE

    shutil.rmtree(os.path.join(HF_HUB_CACHE, "models--" + model.replace("/", "--")), ignore_errors=True)


def plan_final():
    for name in FINALS:
        if name.endswith("2.8b"):
            continue  # own process: see plan_28b
        run(name, "main", FINAL_STEP)
        _drop_cache(name)


def plan_28b(dtype="float32"):
    """Pythia-2.8B in fp32 needs ~11 GB; pass bf16 to load bf16 weights (statistics stay float64)."""
    run("EleutherAI/pythia-2.8b", "main", FINAL_STEP, getattr(torch, dtype))
    _drop_cache("EleutherAI/pythia-2.8b")


def plan_dyn(name):
    for st in steps_b():
        if st == FINAL_STEP:
            run(name, "main", st)  # same weights as step143000
        else:
            run(name, f"step{st}", st)
    _drop_cache(name)


def plan_others():
    for name in OTHERS:
        run(name, "main", None)
        _drop_cache(name)


# --------------------------------------------------------------------------- #
# Figure: bias share and top-k concentration against training step
# --------------------------------------------------------------------------- #
def figure():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    C1, C2, C3, INK, INK2, GRID = "#257de0", "#f47230", "#00b894", "#1a1a1a", "#666666", "#e6e6e6"
    plt.rcParams.update({
        "font.family": "serif", "font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK,
        "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
        "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "lines.linewidth": 1.6, "lines.markersize": 4.0, "legend.frameon": False,
        "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    })
    with open(OUT) as f:
        rows = [json.loads(line) for line in f]
    fig, axes = plt.subplots(2, 3, figsize=(7.0, 4.3),
                             gridspec_kw={"width_ratios": [1, 1, 0.8]})
    for ax in axes[:, :2].flat:
        ax.sharex(axes[0, 0])
    for r_i, name in enumerate(DYN):
        rs = [r for r in rows if r["model"] == name and r["step"] is not None]
        steps = sorted({r["step"] for r in rs})
        if not steps:
            continue
        x = [max(s, 1) for s in steps]

        def band(key):
            per = [[r[key] for r in rs if r["step"] == s] for s in steps]
            return ([sum(p) / len(p) for p in per], [min(p) for p in per], [max(p) for p in per])

        short = name.split("/")[-1].replace("pythia", "Pythia")
        ax = axes[r_i, 0]
        for key, col, mk, lab in (("share_bias", C1, "o", r"$\|b_k\|^2$"),
                                  ("share_wex", C2, "s", r"$\|W_k\,\mathbb{E}[x]\|^2$"),
                                  ("share_cross", C3, "^", r"$2\,b_k\cdot W_k\,\mathbb{E}[x]$")):
            mean, lo, hi = band(key)
            ax.plot(x, mean, color=col, marker=mk, label=lab)
            ax.fill_between(x, lo, hi, color=col, alpha=0.12, lw=0)
        ax.axhline(0, color=INK2, lw=0.8)
        ax.set_ylabel(r"share of $\|\mu\|^2$")
        ax.set_title(f"({'ac'[r_i]}) {short}: sources of $\\mu$", loc="left", fontsize=8)
        ax = axes[r_i, 1]
        for k, col, mk in zip(TOPK, (C1, C2, C3), "os^"):
            mean, lo, hi = band(f"ex_top{k}")
            ax.plot(x, mean, color=col, marker=mk, label=f"top {k}")
            ax.fill_between(x, lo, hi, color=col, alpha=0.12, lw=0)
        ax.set_ylim(0, 1.02)
        ax.set_ylabel(r"share of $\|\mathbb{E}[x]\|^2$")
        ax.set_title(f"({'bd'[r_i]}) {short}: top-$k$ dims of $\\mathbb{{E}}[x]$",
                     loc="left", fontsize=8)
    for ax in axes[:, :2].flat:
        ax.set_xscale("log")
    for ax in axes[1, :2]:
        ax.set_xlabel("training step (step 0 plotted at 1)")
    _bias_location_panels(axes[0, 2], axes[1, 2], (C1, C2, INK2))
    axes[0, 0].legend(fontsize=6.5, loc="best")
    axes[0, 1].legend(fontsize=6.5, loc="best")
    fig.text(0.01, -0.01, "Lines: mean over layers; bands: min to max over layers.", fontsize=6.5,
             color=INK2)
    fig.tight_layout(h_pad=1.0, w_pad=1.2)
    os.makedirs(FIG, exist_ok=True)
    fig.savefig(os.path.join(FIG, "mechanism.png"), dpi=200)
    fig.savefig(os.path.join(FIG, "mechanism.pdf"))
    plt.close(fig)


def adam_bound(steps, lr=1e-3, total=143000, warmup=0.01, min_ratio=0.1):
    """Sum of the learning rate up to each step (Pythia schedule): the largest
    distance Adam can move one coordinate, since |update| <= lr per step."""
    import math
    w = int(total * warmup)
    out, acc, s_i = [], 0.0, 0
    for t in range(1, max(steps) + 1):
        if t <= w:
            acc += lr * t / w
        else:
            prog = (t - w) / (total - w)
            acc += lr * (min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * prog)))
        while s_i < len(steps) and steps[s_i] == t:
            out.append(acc)
            s_i += 1
    return out


def _bias_location_panels(ax_t, ax_b, cols):
    path = os.path.join(os.path.dirname(OUT), "bias_location.jsonl")
    if not os.path.exists(path):
        return
    with open(path) as f:
        rows = [json.loads(line) for line in f]
    c_rot, c_non, c_ref = cols
    dyn = sorted((r for r in rows if r["model"].endswith("pythia-70m") and r["step"] > 0),
                 key=lambda r: r["step"])
    st = [r["step"] for r in dyn]
    ax_t.plot(st, [r["rms_nonrot"] for r in dyn], color=c_non, marker="s", label="non-rotary")
    ax_t.plot(st, [r["rms_rot"] for r in dyn], color=c_rot, marker="o", label="rotary")
    ax_t.plot(st, adam_bound(st), color=c_ref, ls="--", lw=1.0, label=r"$\sum_t \eta_t$ (Adam max)")
    ax_t.set_xscale("log")
    ax_t.set_yscale("log")
    ax_t.set_xlabel("training step")
    ax_t.set_ylabel("key-bias RMS")
    ax_t.set_title("(e) Pythia-70m key bias", loc="left", fontsize=8)
    ax_t.legend(fontsize=6, loc="lower right")
    fin = [r for r in rows if r["rev"] == "main"]
    fin.sort(key=lambda r: ["70m", "160m", "410m", "1b", "2.8b"].index(r["model"].split("-")[-1]))
    names = [r["model"].split("-")[-1].upper().replace("M", "M") for r in fin]
    ax_b.bar(range(len(fin)), [r["energy_share_rot"] for r in fin], color=c_rot, width=0.6)
    for i, r in enumerate(fin):
        v = r["energy_share_rot"]
        ax_b.text(i, v + 0.015, f"{v:.3f}" if v < 0.1 else f"{v:.2f}", ha="center", fontsize=5.5)
    ax_b.axhline(0.25, color=c_ref, ls="--", lw=1.0)
    ax_b.text(-0.4, 0.27, "25% of channels", fontsize=6, color=c_ref, ha="left")
    ax_b.set_xticks(range(len(fin)), names, fontsize=6.5)
    ax_b.set_ylim(0, 0.6)
    ax_b.set_ylabel("rotary share of bias energy")
    ax_b.set_xlabel("Pythia, final checkpoint")
    ax_b.set_title("(f) where the bias sits", loc="left", fontsize=8)


# --------------------------------------------------------------------------- #
# Self-test on small random-weight models (no downloads)
# --------------------------------------------------------------------------- #
def selftest():
    from transformers import (AutoModelForCausalLM, GPTNeoXConfig, LlamaConfig, Qwen2Config)

    torch.manual_seed(0)
    cfgs = {
        "neox": GPTNeoXConfig(vocab_size=512, hidden_size=128, num_hidden_layers=3,
                              num_attention_heads=4, intermediate_size=256, rotary_pct=0.25),
        "llama-gqa": LlamaConfig(vocab_size=512, hidden_size=128, num_hidden_layers=3,
                                 num_attention_heads=4, num_key_value_heads=2, intermediate_size=256),
        "qwen2-gqa": Qwen2Config(vocab_size=512, hidden_size=128, num_hidden_layers=3,
                                 num_attention_heads=4, num_key_value_heads=2, intermediate_size=256,
                                 rope_theta=1e6),
    }
    for name, c in cfgs.items():
        m = AutoModelForCausalLM.from_config(c, attn_implementation="kvq").eval()
        with torch.no_grad():  # give the key biases and residual a visible mean
            for layer in layers_of(m):
                lin, *_ = key_proj(layer, c)
                if lin.bias is not None:
                    lin.bias.normal_(0, 0.5)
        toks = torch.randint(0, c.vocab_size, (6, 64))
        rows = measure(m, toks, batch=4)
        for r in rows:
            s = r["share_bias"] + r["share_wex"] + r["share_cross"]
            assert abs(s - 1) < 1e-9, (name, s)
            assert r["dec_relerr"] < 1e-4, (name, r["layer"], r["dec_relerr"])
            assert r["dec_relerr_linear"] < 1e-6, (name, r["dec_relerr_linear"])
        print(f"{name:10s} ok  max dec_relerr {max(r['dec_relerr'] for r in rows):.1e}  "
              f"bias share {rows[0]['share_bias']:.2f}  has_bias {rows[0]['has_bias']}  "
              f"sink cos {rows[0]['sink_cos_head']:+.2f}")


if __name__ == "__main__":
    torch.set_num_threads(os.cpu_count())
    os.makedirs(RES, exist_ok=True)
    for p in sys.argv[1:] or ["final", "B70m", "B410m", "C", "28b", "fig"]:
        if p == "selftest":
            selftest()
        elif p == "final":
            plan_final()
        elif p in ("28b", "28b-bf16"):
            plan_28b("bfloat16" if p.endswith("bf16") else "float32")
        elif p.startswith("B"):
            plan_dyn(f"EleutherAI/pythia-{p[1:]}")
        elif p == "C":
            plan_others()
        elif p == "fig":
            figure()
        else:
            raise SystemExit(f"unknown plan item {p!r}")
