"""Fig. 1: one head's cached keys (tokens x channels) before/after centering."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from transformers import AutoTokenizer, AttentionInterface
from transformers.integrations.sdpa_attention import sdpa_attention_forward
import kvq
import analyze  # noqa: F401  (rcParams)

torch.set_num_threads(1)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
name, layer = "EleutherAI/pythia-410m", 12
tok = AutoTokenizer.from_pretrained(name)
toks = kvq.load_eval_tokens(tok, 1, 512)
m = kvq.load_model(name)
grab = {}


def hook(module, q, k, v, mask, **kw):
    if module.layer_idx == layer:
        grab["k"] = k[0].float()
    return sdpa_attention_forward(module, q, k, v, mask, **kw)


AttentionInterface.register("teaser", hook)
m.config._attn_implementation = "teaser"
with torch.inference_mode():
    m(toks)
K = grab["k"]  # [H, T, D]
mu = K[:, 1:].mean(1, keepdim=True)
rho = (mu.pow(2).sum(-1) / K[:, 1:].pow(2).sum(-1).mean(1, keepdim=True)).squeeze()
h = int(rho.argmax())
k = K[h, 1:257].numpy()
kc = (K[h, 1:257] - mu[h]).numpy()
vmax = abs(k).max()
fig = plt.figure(figsize=(7.0, 2.3))
gs = fig.add_gridspec(1, 5, width_ratios=[1, 1, 0.05, 0.28, 1.25], wspace=0.12)
axes = [fig.add_subplot(gs[0]), fig.add_subplot(gs[1]), fig.add_subplot(gs[4])]
cax = fig.add_subplot(gs[2])
for ax, x, t in ((axes[0], k, "(a) cached keys $k_t$"),
                 (axes[1], kc, r"(b) centred $k_t-\mu$")):
    im = ax.imshow(x, aspect="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax, interpolation="nearest")
    ax.set_xlabel("channel")
    ax.set_title(t, loc="left", fontsize=8)
    ax.grid(False)
axes[0].set_ylabel("token")
axes[1].set_yticklabels([])
fig.colorbar(im, cax=cax)
# (c) one token: range used by a per-token 4-bit quantizer
ax = axes[2]
t0 = 100
ax.plot(k[t0], color=analyze.C2, lw=1.0, label="raw")
ax.plot(kc[t0], color=analyze.C1, lw=1.0, label="centred")
for x, c in ((k[t0], analyze.C2), (kc[t0], analyze.C1)):
    lo, hi = x.min(), x.max()
    step = (hi - lo) / 15
    ax.axhspan(lo, hi, color=c, alpha=0.08, lw=0)
    ax.text(31, hi + 0.6, f"4-bit step {step:.2f}", color=analyze.INK, fontsize=6, va="bottom", ha="center", bbox=dict(fc="white", ec="none", pad=0.6, alpha=0.9), zorder=5)
ax.set_xlabel("channel")
ax.set_title(f"(c) one token, per-token range", loc="left", fontsize=8)
ax.set_ylim(min(k[t0].min(), -vmax) - 2, k[t0].max() + 5)
ax.legend(fontsize=6, loc="lower left")
fig.savefig(os.path.join(ROOT, "figures", "teaser.pdf"), bbox_inches="tight")
fig.savefig(os.path.join(ROOT, "figures", "teaser.png"), dpi=200)
print("head", h, "rho", float(rho[h]), "mean rho", float(rho.mean()))
