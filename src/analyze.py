"""Make every figure and LaTeX table of the paper from results/*.jsonl."""
import json
import os
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES, FIG, PAP = (os.path.join(ROOT, d) for d in ("results", "figures", "paper"))
os.makedirs(FIG, exist_ok=True)

# Categorical palette (validated: CVD-separated, fixed order). Text stays black.
C1, C2, C3, C4 = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, INK2, GRID = "#1a1a1a", "#666666", "#e6e6e6"
SIZES = ["70m", "160m", "410m", "1b", "1.4b", "2.8b"]
PARAMS = {"70m": 70e6, "160m": 160e6, "410m": 410e6, "1b": 1.0e9, "1.4b": 1.4e9, "2.8b": 2.8e9}

plt.rcParams.update({
    "font.family": "serif", "font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "lines.linewidth": 1.6, "lines.markersize": 4.5, "legend.frameon": False,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "pdf.fonttype": 42,
})


def load(name):
    p = os.path.join(RES, name)
    if not os.path.exists(p):
        return []
    with open(p) as f:
        return [json.loads(line) for line in f]


def size_of(model):
    return model.split("-")[-1]


def ppl_table(rows):
    t = defaultdict(dict)
    for r in rows:
        t[(size_of(r["model"]), r["rev"])][r["cfg"]] = r["ppl"]
    return t


def layer_mean(layers, key):
    v = [d[key] for d in layers.values()]
    return sum(v) / len(v)


def step_num(rev):
    return int(rev.replace("step", "")) if rev.startswith("step") else 143000


# --------------------------------------------------------------------------- #
def fig_dynamics(B, Bs):
    """Fig. 2: key offset energy and quantization sensitivity over training."""
    if not B:
        return
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.15))
    cols = {"70m": C1, "160m": C2, "410m": C3, "1b": C4, "2.8b": INK}
    marks = {"70m": "o", "160m": "s", "410m": "^", "1b": "D", "2.8b": "v"}
    # (a) key mean-energy fraction
    ax = axes[0]
    for sz in cols:
        pts = sorted((step_num(r["rev"]), layer_mean(r["layers"], "k_meanfrac"),
                      layer_mean(r["layers"], "v_meanfrac"))
                     for r in Bs if size_of(r["model"]) == sz)
        if not pts:
            continue
        x = [max(p[0], 1) for p in pts]
        ax.plot(x, [p[1] for p in pts], color=cols[sz], marker=marks[sz], label=f"{sz} keys")
        if sz not in ("1b", "2.8b"):  # keep panel (a) readable: their values behave like the others
            ax.plot(x, [p[2] for p in pts], color=cols[sz], marker=marks[sz], ls=":", mfc="white",
                    label=f"{sz} values")
    ax.set_xscale("log")
    ax.set_xlabel("training step (step 0 plotted at 1)")
    ax.set_ylabel("energy in per-channel mean")
    ax.set_ylim(0, 1.02)
    ax.set_title("(a) offset share of K/V energy", loc="left", fontsize=8)
    ax.legend(fontsize=5.5, ncol=1, loc="upper left", handlelength=2.2)
    # (b,c) ppl ratio for K-tok4 naive vs centred+smoothed vs per-channel
    t = ppl_table(B)
    for ax, sz in zip(axes[1:], ["160m", "410m"]):
        steps = sorted({step_num(rev) for (s, rev) in t if s == sz and step_num(rev) >= 128})
        if not steps:
            continue
        for cfg, col, mk, lab in (("K-tok4", C2, "o", "per-token"),
                                  ("K-tok4+ctr+sm1", C1, "s", "per-token + ctr + smooth"),
                                  ("K-ch4", C3, "^", "per-channel")):
            ys = []
            for st in steps:
                row = t[(sz, f"step{st}")]
                ys.append(row.get(cfg, float("nan")) / row["fp"])
            ax.plot(steps, ys, color=col, marker=mk, label=lab)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.axhline(1, color=INK2, lw=0.8)
        from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
        ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_xlabel("training step")
        ax.set_ylabel("PPL / PPL$_{fp}$ (4-bit keys)")
        ax.set_title(f"({'bc'[['160m', '410m'].index(sz)]}) Pythia-{sz}", loc="left", fontsize=8)
    axes[1].legend(fontsize=6, loc="upper left")
    fig.tight_layout(w_pad=1.2)
    fig.savefig(os.path.join(FIG, "dynamics.pdf"))
    fig.savefig(os.path.join(FIG, "dynamics.png"), dpi=200)
    plt.close(fig)


def olmo_tokens(rev):
    import re
    return float(re.search(r"tokens(\d+)B", rev).group(1)) * 1e9


def fig_olmo(Bs, Op, Os):
    """Offset share and 4-bit damage over training for OLMo-1B and OLMo-2-1B, Pythia for reference."""
    if not Os:
        return {}
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.2))
    ax = axes[0]
    for sz in ("70m", "160m", "410m", "1b", "2.8b"):
        pts = sorted((max(step_num(r["rev"]), 1) * 2.097e6, layer_mean(r["layers"], "k_meanfrac"))
                     for r in Bs if size_of(r["model"]) == sz)
        if pts:
            ax.plot([p[0] for p in pts], [p[1] for p in pts], color=INK2, lw=0.8, alpha=0.6,
                    label="Pythia (each size)" if sz == "70m" else None)
    fams = {"OLMo-1B-hf": ("OLMo-1B", C1, "o"), "OLMo-2-0425-1B": ("OLMo-2-1B (QK-norm)", C2, "s")}
    out = {}
    for key, (lab, col, mk) in fams.items():
        pts = sorted((max(olmo_tokens(r["rev"]), 1e8), layer_mean(r["layers"], "k_meanfrac"))
                     for r in Os if r["model"].endswith(key))
        if pts:
            ax.plot([p[0] for p in pts], [p[1] for p in pts], color=col, marker=mk, label=lab)
            out[lab] = pts
    ax.set_xscale("log")
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("training tokens (0 plotted at $10^8$)")
    ax.set_ylabel(r"key offset share $\rho_K$")
    ax.set_title("(a) offset share over training", loc="left", fontsize=8)
    ax.legend(fontsize=5.5, loc="upper left")
    t = defaultdict(dict)
    for r in Op:
        t[(r["model"], r["rev"])][r["cfg"]] = r["ppl"]
    # (b) 4-bit excess over fp16 in percent, (c) 2-bit ratio; both models, linear y
    for ax, cfgs, ylab, title in (
            (axes[1], (("K-tok4", "per-token"), ("K-ch4", "per-channel")),
             r"excess PPL over fp16 (\%), 4-bit keys", "(b) 4-bit keys"),
            (axes[2], (("K-tok2+ctr", "per-token + ctr"), ("K-ch2", "per-channel")),
             r"PPL / PPL$_{fp}$, 2-bit keys", "(c) 2-bit keys")):
        for key, (lab, col, mk) in fams.items():
            revs = sorted({rev for (m, rev) in t if m.endswith(key) and olmo_tokens(rev) >= 1e9},
                          key=olmo_tokens)
            if not revs:
                continue
            x = [olmo_tokens(r) for r in revs]
            for (cfg, cl), ls in zip(cfgs, ("-", "--")):
                y = [t[(f"allenai/{key}", r)][cfg] / t[(f"allenai/{key}", r)]["fp"] for r in revs]
                if ax is axes[1]:
                    y = [100 * (v - 1) for v in y]
                ax.plot(x, y, color=col, marker=mk, ls=ls, ms=3, label=f"{lab.split(' ')[0]}, {cl}")
        ax.set_xscale("log")
        ax.set_xlabel("training tokens")
        ax.set_ylabel(ylab, fontsize=7)
        ax.set_title(title, loc="left", fontsize=8)
        ax.legend(fontsize=5, loc="upper left")
    axes[1].set_ylim(bottom=0)
    fig.tight_layout(w_pad=1.2)
    fig.savefig(os.path.join(FIG, "olmo.pdf"))
    fig.savefig(os.path.join(FIG, "olmo.png"), dpi=200)
    plt.close(fig)
    return out


def fig_layers(As):
    """Fig. 1: per-layer key/value offset share at the final checkpoint."""
    if not As:
        return
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.0), sharey=True)
    cols = [C1, C2, C3, C4, "#ee7fac", "#008a17"]
    for i, sz in enumerate(SIZES):
        r = next((r for r in As if size_of(r["model"]) == sz), None)
        if r is None:
            continue
        L = len(r["layers"])
        x = [(int(k) + 0.5) / L for k in r["layers"]]
        for ax, kv in zip(axes, ("k", "v")):
            ax.plot(x, [d[f"{kv}_meanfrac"] for d in r["layers"].values()], color=cols[i],
                    marker="os^Dvp"[i], label=f"Pythia-{sz}")
    axes[0].set_title("(a) keys", loc="left", fontsize=8)
    axes[1].set_title("(b) values", loc="left", fontsize=8)
    axes[0].set_ylabel("energy in per-channel mean")
    for ax in axes:
        ax.set_xlabel("relative layer depth")
        ax.set_ylim(0, 1.02)
    axes[1].legend(fontsize=6, loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "layers.pdf"))
    fig.savefig(os.path.join(FIG, "layers.png"), dpi=200)
    plt.close(fig)


def fig_roofline():
    p = os.path.join(RES, "roofline.json")
    if not os.path.exists(p):
        return
    R = json.load(open(p))
    ctx = R["ctx"]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.1))
    sel = [("fp16", 16, INK2, "o", "fp16 KV"), ("per-token", 4, C1, "s", "4-bit per-token"),
           ("per-channel", 4, C3, "^", "4-bit per-channel (R=128)"),
           ("per-token", 2, C2, "D", "2-bit per-token")]
    for sch, b, col, mk, lab in sel:
        r = next(r for r in R["rows"] if r["model"] == "Pythia-6.9B" and r["hw"] == "H100 SXM"
                 and r["scheme"] == sch and r["bits"] == b and r.get("B") == 16)
        xs = [c for c, f in zip(ctx, r["fits"]) if f]
        ys = [v for v, f in zip(r["tok_s"], r["fits"]) if f]
        axes[0].plot(xs, ys, color=col, marker=mk, label=lab)
        m = next(r for r in R["rows"] if r["model"] == "Pythia-6.9B" and r["hw"] == "H100 SXM"
                 and r["scheme"] == sch and r["bits"] == b and "max_batch" in r)
        pts = [(c, v) for c, v in zip(ctx, m["max_batch"]) if v >= 1]
        axes[1].plot([p[0] for p in pts], [p[1] for p in pts], color=col, marker=mk, label=lab)
    for ax in axes:
        ax.set_xscale("log", base=2)
        ax.set_xlabel("context length (tokens)")
    axes[0].set_ylabel("decode tokens/s (batch 16)")
    axes[0].set_title("(a) modelled throughput, 6.9B on H100", loc="left", fontsize=8)
    axes[1].set_yscale("log", base=2)
    axes[1].set_ylabel("max batch in 80 GB")
    axes[1].set_title("(b) KV capacity", loc="left", fontsize=8)
    axes[1].legend(fontsize=6, loc="lower left")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "roofline.pdf"))
    fig.savefig(os.path.join(FIG, "roofline.png"), dpi=200)
    plt.close(fig)


def fig_dose(A, As, B, Bs, Cp, Cs):
    """Fig. 3: naive per-token damage vs key offset share, every model/checkpoint."""
    pts = []  # (rho, naive ratio, fixed ratio, family)
    for P, S, fam in ((B, Bs, "Pythia (training)"), (A, As, "Pythia (final)"),
                      (Cp, Cs, "SmolLM2 / Qwen2.5")):
        t = defaultdict(dict)
        for r in P:
            t[(r["model"], r["rev"])][r["cfg"]] = r["ppl"]
        for r in S:
            row = t.get((r["model"], r["rev"]))
            if not row or "fp" not in row or "K-tok4" not in row:
                continue
            if r["rev"].startswith("step") and step_num(r["rev"]) < 512:
                continue  # untrained models: perplexity is not meaningful
            rho = layer_mean(r["layers"], "k_meanfrac")
            pts.append((rho, row["K-tok4"] / row["fp"],
                        row.get("K-tok4+ctr+sm1", float("nan")) / row["fp"], fam,
                        r["model"].split("/")[-1]))
    if not pts:
        return
    fig, ax = plt.subplots(figsize=(3.4, 3.0))
    style = {"Pythia (training)": (C1, "o"), "Pythia (final)": (C2, "s"),
             "SmolLM2 / Qwen2.5": (C3, "D")}
    for fam, (col, mk) in style.items():
        q = [p for p in pts if p[3] == fam]
        if not q:
            continue
        ax.scatter([p[0] for p in q], [p[1] for p in q], color=col, marker=mk, s=18,
                   edgecolor="white", linewidth=0.6, zorder=3, label=f"{fam}: per-token")
        ax.scatter([p[0] for p in q], [p[2] for p in q], facecolor="white", edgecolor=col,
                   marker=mk, s=16, linewidth=1.0, zorder=3, label=f"{fam}: + ctr + smooth")
    for p in pts:
        if p[4] in ("Qwen2.5-0.5B", "pythia-1.4b") and p[3] != "Pythia (training)":
            ax.annotate(p[4].replace("pythia", "Pythia"), (p[0], p[1]), textcoords="offset points",
                        xytext=(6, -2), ha="left", fontsize=6, color=INK)
    ax.set_yscale("log")
    ax.axhline(1, color=INK2, lw=0.8)
    ax.set_xlabel(r"key offset share $\rho_K$ (mean over layers)")
    ax.set_ylabel("PPL / PPL$_{fp}$, 4-bit keys")
    ax.legend(fontsize=5.5, loc="upper center", bbox_to_anchor=(0.45, -0.22), ncol=2,
              columnspacing=0.8, handletextpad=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "dose.pdf"))
    fig.savefig(os.path.join(FIG, "dose.png"), dpi=200)
    plt.close(fig)
    return pts


def fig_bits():
    rows = load("bits.jsonl")
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    fams = [("pythia", C1, "o", "Pythia"), ("SmolLM2", C3, "D", "SmolLM2"), ("Qwen", C2, "s", "Qwen2.5")]
    for key, col, mk, lab in fams:
        q = [r for r in rows if key in r["model"]]
        if q:
            ax.scatter([r["pred_bits"] for r in q], [r["meas_bits_4"] for r in q], color=col,
                       marker=mk, s=14, edgecolor="white", linewidth=0.5, zorder=3, label=lab)
    hi = max(max(r["pred_bits"] for r in rows), max(r["meas_bits_4"] for r in rows)) * 1.05
    ax.plot([0, hi], [0, hi], color=INK2, lw=0.8, ls="--")
    ax.text(hi * 0.62, hi * 0.70, "$y=x$", color=INK2, fontsize=7)
    ax.set_xlabel(r"predicted $\frac{1}{2}\log_2\frac{1}{1-\rho_K}$ (bits)")
    ax.set_ylabel("measured bits recovered (4-bit)")
    ax.legend(fontsize=6, loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "bits.pdf"))
    fig.savefig(os.path.join(FIG, "bits.png"), dpi=200)
    plt.close(fig)
    import math
    xs = [r["pred_bits"] for r in rows]
    ys = [r["meas_bits_4"] for r in rows]
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    print(f"bits: n={len(rows)} pearson={sxy / math.sqrt(sxx * syy):.3f} "
          f"slope(through 0)={sum(x * y for x, y in zip(xs, ys)) / sum(x * x for x in xs):.3f}")


def table_general(Cp, Cs):
    if not Cp:
        return
    t = defaultdict(dict)
    for r in Cp:
        t[r["model"].split("/")[-1]][r["cfg"]] = r["ppl"]
    rho = {r["model"].split("/")[-1]: layer_mean(r["layers"], "k_meanfrac") for r in Cs}
    models = [m.split("/")[-1] for m in ("HuggingFaceTB/SmolLM2-135M", "HuggingFaceTB/SmolLM2-360M",
                                         "Qwen/Qwen2.5-0.5B") if m.split("/")[-1] in t]
    rows = [("$\\rho_K$", None), ("fp16", "fp")]
    for b in (4, 3, 2):
        rows += [(f"\\midrule per-token {b}b", f"K-tok{b}"), ("\\quad + centering", f"K-tok{b}+ctr"),
                 ("\\quad + center + smooth", f"K-tok{b}+ctr+sm1"), (f"per-channel {b}b", f"K-ch{b}")]
    out = []
    for lab, cfg in rows:
        if cfg is None:
            cells = [f"{rho.get(m, float('nan')):.2f}" for m in models]
        else:
            cells = [fmt(t[m].get(cfg)) for m in models]
        pre = "\\midrule\n" if lab.startswith("\\midrule") else ""
        out.append(pre + lab.replace("\\midrule ", "") + " & " + " & ".join(cells) + r" \\")
    tex = ("\\begin{tabular}{l" + "r" * len(models) + "}\n\\toprule\n & "
           + " & ".join(models) + " \\\\\n\\midrule\n" + "\n".join(out)
           + "\n\\bottomrule\n\\end{tabular}\n")
    open(os.path.join(PAP, "tab_general.tex"), "w").write(tex)


# --------------------------------------------------------------------------- #
SURVEY_ORDER = ["Qwen/Qwen2.5-0.5B", "Qwen/Qwen2.5-1.5B", "Qwen/Qwen2.5-3B", "Qwen/Qwen3-0.6B",
                "Qwen/Qwen3-1.7B", "microsoft/phi-1_5", "microsoft/phi-2",
                "stabilityai/stablelm-2-1_6b", "HuggingFaceTB/SmolLM2-1.7B",
                "TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T"]
SURVEY_NAME = {"TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T": "TinyLlama-1.1B",
               "stabilityai/stablelm-2-1_6b": "StableLM-2-1.6B", "microsoft/phi-1_5": "Phi-1.5",
               "microsoft/phi-2": "Phi-2"}


def survey(allp):
    """Architecture survey (plan S): table, within-survey and pooled rank correlations."""
    Sp, Ss = load("S_ppl.jsonl"), load("S_stats.jsonl")
    fa = os.path.join(RES, "S_arch.json")
    if not Sp or not os.path.exists(fa):
        return
    arch = json.load(open(fa))
    t = defaultdict(dict)
    for q in Sp:
        t[q["model"]][q["cfg"]] = q["ppl"]
    st = {q["model"]: q["layers"] for q in Ss}
    models = [m for m in SURVEY_ORDER if m in st and "K-tok4" in t[m]]

    def ranks(v):
        o = sorted(range(len(v)), key=lambda i: v[i])
        rk = [0] * len(v)
        for j, i in enumerate(o):
            rk[i] = j
        return rk

    def spear(xs, ys):
        a, b = ranks(xs), ranks(ys)
        m = len(xs)
        return 1 - 6 * sum((i - j) ** 2 for i, j in zip(a, b)) / (m * (m * m - 1))

    rho = {m: layer_mean(st[m], "k_meanfrac") for m in models}
    ratio = {m: layer_mean(st[m], "k_ratio") for m in models}
    dmg = {m: t[m]["K-tok4"] / t[m]["fp"] for m in models}
    lines = []
    for m in models:
        a = arch[m]
        name = SURVEY_NAME.get(m, m.split("/")[-1])
        r = lambda c: t[m].get(c, float("nan")) / t[m]["fp"]
        lines.append(f"{name} & {'yes' if a['qkv_bias'] else 'no'} & {'yes' if a['qk_norm'] else 'no'} & "
                     f"{a['rotary_fraction']:.2f} & {rho[m]:.2f} & {ratio[m]:.1f} & {t[m]['fp']:.2f} & "
                     f"{fmt_ratio(r('K-tok4'))} & {fmt_ratio(r('K-tok4+ctr'))} & {fmt_ratio(r('K-ch4'))} & "
                     f"{fmt_ratio(r('K-tok2+ctr'))} & {fmt_ratio(r('K-ch2'))} \\\\")
    tex = ("\\begin{tabular}{lccrrrrrrrrr}\n\\toprule\n"
           "& key & QK & rot. & & max/ & & \\multicolumn{3}{c}{4 bit} & \\multicolumn{2}{c}{2 bit} \\\\\n"
           "\\cmidrule(lr){8-10}\\cmidrule(lr){11-12}\n"
           "Model & bias & norm & frac. & $\\rho_K$ & med. & fp16 & naive & ctr. & ch. & ctr. & ch. \\\\\n"
           "\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
    open(os.path.join(PAP, "tab_survey.tex"), "w").write(tex)
    # pooled with the earlier points (Qwen2.5-0.5B is already among them)
    new = [(rho[m], dmg[m]) for m in models if m != "Qwen/Qwen2.5-0.5B"]
    pooled = list(allp) + new
    out = {"n": len(models), "spearman_rho": spear([rho[m] for m in models], [dmg[m] for m in models]),
           "spearman_ratio": spear([ratio[m] for m in models], [dmg[m] for m in models]),
           "rho_min": min(rho.values()), "rho_max": max(rho.values()),
           "dmg_min": min(dmg.values()), "dmg_max": max(dmg.values()),
           "n_pooled": len(pooled), "spearman_pooled": spear([x for x, _ in pooled], [y for _, y in pooled])}
    print("survey:", out)
    json.dump(out, open(os.path.join(RES, "survey.json"), "w"), indent=1)


def fmt_ratio(v):
    if v != v:
        return "--"
    return f"{v:.0f}" if v >= 100 else (f"{v:.1f}" if v >= 10 else f"{v:.2f}")


# --------------------------------------------------------------------------- #
def fmt(v, base=None, best=False):
    if v is None:
        return "--"
    s = f"{v:.1f}" if v < 1000 else (f"{v/1000:.1f}k")
    return f"\\textbf{{{s}}}" if best else s


def table_keys(A):
    t = ppl_table(A)
    sizes = [s for s in SIZES if (s, "main") in t]
    rows = [
        ("fp16", "fp"),
        (r"\midrule per-token", "K-tok{b}"),
        ("\\quad + smoothing", "K-tok{b}+sm1"),
        ("\\quad + rotation", "K-tok{b}+rot"),
        ("\\quad + centering", "K-tok{b}+ctr"),
        ("\\quad + center + rotate", "K-tok{b}+ctr+rot"),
        ("\\quad + center + smooth ($\\alpha{=}0.5$)", "K-tok{b}+ctr+sm0.5"),
        ("\\quad + center + smooth ($\\alpha{=}1$)", "K-tok{b}+ctr+sm1"),
        ("\\quad + center + smooth ($\\alpha{=}0.5$) + rotate", "K-tok{b}+ctr+sm0.5+rot"),
        ("per-channel (KIVI-style)", "K-ch{b}"),
    ]
    out = []
    for b in (4, 3, 2):
        out.append(f"\\midrule\\multicolumn{{{len(sizes)+1}}}{{l}}{{\\textit{{{b}-bit keys, fp16 values}}}}\\\\")
        cand = {}
        for lab, pat in rows[1:]:
            cfg = pat.format(b=b)
            cand[cfg] = [t[(s, "main")].get(cfg) for s in sizes]
        bestpt = [min((v[i] for c, v in cand.items() if c.startswith("K-tok") and v[i]), default=None)
                  for i in range(len(sizes))]
        for lab, pat in rows[1:]:
            cfg = pat.format(b=b)
            if b == 3 and cfg == "K-tok3+sm1" and cfg not in t[(sizes[0], "main")]:
                continue
            vals = cand[cfg]
            if all(v is None for v in vals):
                continue
            cells = [fmt(v, best=(v is not None and v == bestpt[i])) for i, v in enumerate(vals)]
            out.append(lab.replace(r"\midrule ", "") + " & " + " & ".join(cells) + r" \\")
    head = " & ".join(f"{s.upper().replace('M', 'M')}" for s in sizes)
    fp = " & ".join(fmt(t[(s, "main")].get("fp")) for s in sizes)
    body = "\n".join(out)
    tex = (
        "\\begin{tabular}{l" + "r" * len(sizes) + "}\n\\toprule\n"
        f"Pythia & {head} \\\\\n\\midrule\nfp16 KV cache & {fp} \\\\\n{body}\n\\bottomrule\n\\end{{tabular}}\n"
    )
    open(os.path.join(PAP, "tab_keys.tex"), "w").write(tex)
    return t, sizes


def table_values_joint(A):
    t = ppl_table(A)
    sizes = [s for s in SIZES if (s, "main") in t]
    rows = [
        ("V per-token 4b", "V-tok4"), ("\\quad + V centering", "V-tok4+vctr"),
        ("V per-token 3b", "V-tok3"), ("\\quad + V centering", "V-tok3+vctr"),
        ("V per-token 2b", "V-tok2"), ("\\quad + V centering", "V-tok2+vctr"),
        ("V per-channel 4b", "V-ch4"), ("V per-channel 2b", "V-ch2"),
        ("\\midrule K/V per-token 4b", "K-tok4+V-tok4"),
        ("\\quad + K center + smooth", "K-tok4+V-tok4+ctr+sm1"),
        ("\\quad + K center + rotate", "K-tok4+V-tok4+ctr+rot"),
        ("K/V per-token 3b + K center + smooth", "K-tok3+V-tok3+ctr+sm1"),
        ("K/V per-token 3b + K center + rotate", "K-tok3+V-tok3+ctr+rot"),
        ("K/V per-token 2b + K center + rotate", "K-tok2+V-tok2+ctr+rot"),
        ("K per-channel 4b / V per-token 4b", "K-ch4+V-tok4"),
        ("K per-channel 2b / V per-token 2b (KIVI)", "K-ch2+V-tok2"),
    ]
    out = []
    for lab, cfg in rows:
        vals = [t[(s, "main")].get(cfg) for s in sizes]
        pre = "\\midrule\n" if lab.startswith("\\midrule") else ""
        out.append(pre + lab.replace("\\midrule ", "") + " & " + " & ".join(fmt(v) for v in vals) + r" \\")
    head = " & ".join(s.upper() for s in sizes)
    fp = " & ".join(fmt(t[(s, "main")].get("fp")) for s in sizes)
    tex = ("\\begin{tabular}{l" + "r" * len(sizes) + "}\n\\toprule\n"
           f"Pythia & {head} \\\\\n\\midrule\nfp16 KV cache & {fp} \\\\\n\\midrule\n"
           + "\n".join(out) + "\n\\bottomrule\n\\end{tabular}\n")
    open(os.path.join(PAP, "tab_values.tex"), "w").write(tex)


def table_ratio(B, Bs):
    t = ppl_table(B)
    rows = []
    for r in sorted((r for r in Bs if size_of(r["model"]) == "70m"), key=lambda r: step_num(r["rev"])):
        st = step_num(r["rev"])
        if st < 512:
            continue
        row = t[("70m", r["rev"])]
        rows.append(f"{st:,} & {layer_mean(r['layers'], 'k_ratio'):.1f} & "
                    f"{layer_mean(r['layers'], 'k_meanfrac'):.2f} & "
                    f"{row['K-tok4'] / row['fp']:.2f} \\\\")
    tex = ("\\begin{tabular}{rrrr}\n\\toprule\nstep & max/median & $\\rho_K$ & "
           "PPL ratio (4-bit per-token) \\\\\n\\midrule\n" + "\n".join(rows)
           + "\n\\bottomrule\n\\end{tabular}\n")
    open(os.path.join(PAP, "tab_ratio.tex"), "w").write(tex)


def table_calib():
    rows = load("calib.jsonl")
    if not rows:
        return
    t = defaultdict(dict)
    for r in rows:
        t[(r["model"].split("/")[-1], r["calib"])][r["cfg"]] = r["ppl"]
    models = [m for m in ("pythia-410m", "Qwen2.5-0.5B") if (m, "wiki") in t]
    srcs = [("wiki", "wiki 8k"), ("code", "code 8k"),
            ("wiki512", "wiki 512"), ("wiki64", "wiki 64")]
    cfgs = [("K-tok4+ctr", "4b, center"), ("K-tok4+ctr+sm1", "4b, center + smooth"),
            ("K-tok2+ctr", "2b, center"), ("K-tok2+ctr+sm0.5+rot", "2b, center + smooth + rotate")]
    head = " & ".join(f"\\multicolumn{{{len(srcs)}}}{{c}}{{{m}}}" for m in models)
    sub = " & ".join(lab for _ in models for _, lab in srcs)
    out = [f"Keys & {head} \\\\", f" & {sub} \\\\", "\\midrule"]
    for cfg, lab in cfgs:
        out.append(lab + " & " + " & ".join(fmt(t[(m, src)].get(cfg)) for m in models for src, _ in srcs) + r" \\")
    out.append("\\midrule")
    out.append("rel.\\ distance of mean & " + " & ".join(
        ("--" if src == "wiki" else f"{t[(m, src)].get('mean_rel_diff', float('nan')):.2f}")
        for m in models for src, _ in srcs) + r" \\")
    tex = ("\\begin{tabular}{l" + "r" * (len(models) * len(srcs)) + "}\n\\toprule\n"
           + "\n".join(out) + "\n\\bottomrule\n\\end{tabular}\n")
    open(os.path.join(PAP, "tab_calib.tex"), "w").write(tex)


def table_ctx():
    rows = load("F_ppl.jsonl")
    if not rows:
        return
    t = defaultdict(dict)
    for r in rows:
        t[size_of(r["model"])][r["cfg"]] = r["ppl"]
    a = ppl_table(load("A_ppl.jsonl"))
    sizes = [s for s in ("410m", "1.4b", "2.8b") if s in t]
    cfgs = [("fp", "fp16"), ("K-tok4", "per-token 4b"), ("K-tok4+ctr", "\\quad + center"),
            ("K-tok4+ctr+sm1", "\\quad + center + smooth"), ("K-tok4+ctr+rot", "\\quad + center + rotate"),
            ("K-ch4", "per-channel 4b"), ("K-tok2+ctr+sm0.5+rot", "per-token 2b + c.\\,+\\,s.\\,+\\,r."),
            ("K-ch2", "per-channel 2b")]
    head = " & ".join(f"\\multicolumn{{2}}{{c}}{{{s.upper()}}}" for s in sizes)
    out = [f"Pythia & {head} \\\\", "context & " + " & ".join("512 & 2048" for _ in sizes) + r" \\", "\\midrule"]
    for cfg, lab in cfgs:
        cells = []
        for s in sizes:
            cells += [fmt(a[(s, "main")].get(cfg)), fmt(t[s].get(cfg))]
        out.append(lab + " & " + " & ".join(cells) + r" \\")
    tex = ("\\begin{tabular}{l" + "rr" * len(sizes) + "}\n\\toprule\n" + "\n".join(out)
           + "\n\\bottomrule\n\\end{tabular}\n")
    open(os.path.join(PAP, "tab_ctx.tex"), "w").write(tex)


def pctr_grid():
    G = {}
    for r in load("G_ppl.jsonl"):
        G[(r["model"].split("/")[-1], r["seq"], r["cfg"])] = r["ppl"]
    return G


def pctr_cell(G, m, seq, b, kind):
    """kind: ch / const / pos. 4 and 3 bits use smoothing alpha=1; 2 bits the better of alpha 0.5 and 1."""
    if kind == "ch":
        return G.get((m, seq, f"K-ch{b}"))
    alphas = ("sm1",) if b > 2 else ("sm1", "sm0.5")
    names = [f"K-tok{b}+ctr+{a}+rot" if kind == "const" else f"K-tok{b}+{a}+pctr+rot" for a in alphas]
    vals = [G[(m, seq, n)] for n in names if (m, seq, n) in G]
    return min(vals) if len(vals) == len(names) else None


PCTR_PYTHIA = [f"pythia-{s}" for s in SIZES]
PCTR_OTHER = ["SmolLM2-135M", "SmolLM2-360M", "Qwen2.5-0.5B"]


def table_pctr(models=PCTR_PYTHIA, fname="tab_pctr.tex", label=lambda m: m.split("-")[-1].upper()):
    """Constant vs position-aware centering at 512 and 2048 tokens."""
    G = pctr_grid()
    if not G:
        return

    def f(v, bold=False):
        if v is None:
            return "--"
        x = f"{v:.2f}" if v < 30 else (f"{v:.1f}" if v < 1000 else f"{v/1000:.1f}k")
        return f"\\textbf{{{x}}}" if bold else x

    out = ["& & & \\multicolumn{3}{c}{4 bit} & \\multicolumn{3}{c}{3 bit} & \\multicolumn{3}{c}{2 bit} \\\\",
           "\\cmidrule(lr){4-6}\\cmidrule(lr){7-9}\\cmidrule(lr){10-12}",
           "Model & ctx & fp16 & " + " & ".join(["ch.", "const.", "pos."] * 3) + " \\\\", "\\midrule"]
    for m in models:
        for seq in (512, 2048):
            if (m, seq, "fp") not in G:
                continue
            cells = [f(G[(m, seq, "fp")])]
            for b in (4, 3, 2):
                vals = [pctr_cell(G, m, seq, b, k) for k in ("ch", "const", "pos")]
                best = min((v for v in vals if v is not None), default=None)
                cells += [f(v, v is not None and v == best) for v in vals]
            out.append((label(m) if seq == 512 else "") + f" & {seq} & " + " & ".join(cells) + " \\\\")
        if m != models[-1]:
            out.append("\\addlinespace[2pt]")
    tex = "\\begin{tabular}{lrr" + "rrr" * 3 + "}\n\\toprule\n" + "\n".join(out) + "\n\\bottomrule\n\\end{tabular}\n"
    open(os.path.join(PAP, fname), "w").write(tex)


def mcnemar_p(a, b):
    """Exact two-sided McNemar test on paired 0/1 strings."""
    from math import comb
    n01 = sum(1 for x, y in zip(a, b) if x == "0" and y == "1")
    n10 = sum(1 for x, y in zip(a, b) if x == "1" and y == "0")
    n = n01 + n10
    if n == 0:
        return 1.0
    k = min(n01, n10)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


LAMBADA_MODELS = ["pythia-410m", "pythia-1b", "pythia-1.4b", "pythia-2.8b", "SmolLM2-360M", "Qwen2.5-0.5B"]
LAMBADA_COLS = [("fp", "fp16"), ("K-tok4", "naive"), ("K-tok4+ctr+sm1+rot", "const."),
                ("K-tok4+sm1+pctr+rot", "pos."), ("K-ch4", "ch."),
                ("K-tok2+ctr+sm0.5+rot", "const."), ("K-tok2+sm0.5+pctr+rot", "pos."), ("K-ch2", "ch.")]


def lambada_grid():
    """Full 5,153-passage results where every config of a model is merged, else the first 1,000."""
    H = {(r["model"].split("/")[-1], r["cfg"]): r for r in load("H_lambada.jsonl")}
    full = {}
    for r in load("H_lambada_full.jsonl") if os.path.exists(os.path.join(RES, "H_lambada_full.jsonl")) else []:
        full.setdefault(r["model"].split("/")[-1], {})[r["cfg"]] = r
    for m, rows in full.items():
        if all((m, c) not in H or c in rows for c in [k[1] for k in H if k[0] == m]):
            H.update({(m, c): r for c, r in rows.items()})
    return H


def table_lambada():
    H = lambada_grid()
    if not H:
        return
    out = ["& & \\multicolumn{4}{c}{4-bit keys} & \\multicolumn{3}{c}{2-bit keys} \\\\",
           "\\cmidrule(lr){3-6}\\cmidrule(lr){7-9}",
           "Model & " + " & ".join(lab for _, lab in LAMBADA_COLS) + " \\\\", "\\midrule"]
    for m in LAMBADA_MODELS:
        if (m, "fp") not in H:
            continue
        cells = []
        for bits, cols in (("fp", LAMBADA_COLS[:1]), (4, LAMBADA_COLS[1:5]), (2, LAMBADA_COLS[5:])):
            vals = [H[(m, c)]["acc"] * 100 if (m, c) in H else None for c, _ in cols]
            best = max((v for v in vals if v is not None), default=None) if bits != "fp" else None
            for (c, _), v in zip(cols, vals):
                if v is None:
                    cells.append("--")
                    continue
                x = f"{v:.1f}"
                if c.endswith("pctr+rot"):
                    cc = c.replace("+sm1+pctr+rot", "+ctr+sm1+rot").replace("+sm0.5+pctr+rot", "+ctr+sm0.5+rot")
                    mk = ""
                    if (m, cc) in H and mcnemar_p(H[(m, cc)]["hits"], H[(m, c)]["hits"]) < 0.05:
                        mk += "*"
                    ch = "K-ch4" if c.startswith("K-tok4") else "K-ch2"
                    if (m, ch) in H and mcnemar_p(H[(m, ch)]["hits"], H[(m, c)]["hits"]) < 0.05:
                        mk += "\\dagger"
                    x += f"$^{{{mk}}}$" if mk else ""
                cells.append(f"\\textbf{{{x}}}" if v == best else x)
        lab = "Pythia-" + m.split("-")[1].upper() if m.startswith("pythia") else m
        out.append(lab + " & " + " & ".join(cells) + " \\\\")
    tex = "\\begin{tabular}{l" + "r" * len(LAMBADA_COLS) + "}\n\\toprule\n" + "\n".join(out) + "\n\\bottomrule\n\\end{tabular}\n"
    open(os.path.join(PAP, "tab_lambada.tex"), "w").write(tex)


LONG_MODELS = ["SmolLM2-135M", "SmolLM2-360M", "Qwen2.5-0.5B"]
LONG_COLS = [("fp", "fp16"), ("K-ch4", "ch."), ("K-tok4+ctr+rot", "c.+r."), ("K-tok4+pctr+rot", "p.+r."),
             ("K-tok4+ctr+sm1+rot", "c.+s.+r."), ("K-tok4+sm1+pctr+rot", "p.+s.+r."),
             ("K-ch2", "ch."), ("K-tok2+ctr+sm0.5+rot", "const."), ("K-tok2+sm0.5+pctr+rot", "pos.")]


def table_long():
    G = pctr_grid()
    out = ["& & & \\multicolumn{5}{c}{4-bit keys} & \\multicolumn{3}{c}{2-bit keys} \\\\",
           "\\cmidrule(lr){4-8}\\cmidrule(lr){9-11}",
           "Model & ctx & " + " & ".join(l for _, l in LONG_COLS) + " \\\\", "\\midrule"]
    any_row = False
    for m in LONG_MODELS:
        for seq in (2048, 4096, 8192):
            if (m, seq, "fp") not in G:
                continue
            any_row = True
            vals = [G.get((m, seq, c)) for c, _ in LONG_COLS]
            cells = []
            for k, v in enumerate(vals):
                grp = range(1, 6) if 1 <= k <= 5 else (range(6, 9) if k >= 6 else [])
                best = min((vals[j] for j in grp if vals[j] is not None), default=None)
                if v is None:
                    cells.append("--")
                    continue
                x = f"{v:.2f}" if v < 100 else f"{v:.0f}"
                cells.append(f"\\textbf{{{x}}}" if k and v == best else x)
            out.append((m if seq == 2048 else "") + f" & {seq} & " + " & ".join(cells) + " \\\\")
        if m != LONG_MODELS[-1]:
            out.append("\\addlinespace[2pt]")
    if not any_row:
        return
    tex = "\\begin{tabular}{lr" + "r" * len(LONG_COLS) + "}\n\\toprule\n" + "\n".join(out) + "\n\\bottomrule\n\\end{tabular}\n"
    open(os.path.join(PAP, "tab_long.tex"), "w").write(tex)


def fig_long():
    """2-bit keys vs context length: constant vs position-aware centering vs per-channel."""
    G = pctr_grid()
    models = [m for m in LONG_MODELS if (m, 8192, "K-ch2") in G]
    if not models:
        return
    series = [("K-tok2+ctr+sm0.5+rot", "per-token, constant centering", C2, "o", "-"),
              ("K-tok2+sm0.5+pctr+rot", "per-token, position-aware", C1, "s", "-"),
              ("K-ch2", "per-channel", C3, "^", "--")]
    fig, axes = plt.subplots(1, len(models), figsize=(6.9, 2.3), sharey=True)
    for ax, m in zip(axes, models):
        seqs = [q for q in (512, 2048, 4096, 8192) if (m, q, "fp") in G]
        for cfg, lab, col, mk, ls in series:
            xs = [q for q in seqs if (m, q, cfg) in G]
            ax.plot(xs, [G[(m, q, cfg)] / G[(m, q, "fp")] for q in xs], color=col, marker=mk, ls=ls, label=lab)
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xticks(seqs)
        ax.set_xticklabels([str(q) for q in seqs])
        ax.minorticks_off()
        ax.set_title(m, fontsize=8, color=INK)
        ax.set_xlabel("context length (tokens)")
    axes[0].set_ylabel("2-bit perplexity / fp16")
    yt = [1, 1.5, 2, 3, 5, 8, 13, 20]
    axes[0].set_yticks(yt)
    axes[0].set_yticklabels([f"{t:g}" for t in yt])
    axes[0].legend(loc="upper left", fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "long.pdf"))
    fig.savefig(os.path.join(FIG, "long.png"), dpi=200)
    plt.close(fig)


def summary(A, As, B, Bs):
    """Numbers quoted in the text, written to results/summary.json."""
    s = {}
    t = ppl_table(A)
    for (sz, rev), row in t.items():
        s[f"A/{sz}"] = {k: round(v, 3) for k, v in row.items()}
    for r in As:
        L = r["layers"]
        s[f"Astats/{size_of(r['model'])}"] = {
            k: round(layer_mean(L, k), 4)
            for k in ("k_meanfrac", "v_meanfrac", "k_ratio", "v_ratio", "k_kurt", "v_kurt",
                      "k_rotshare", "k_err_tok4", "k_err_ch4", "v_err_tok4")
        }
        s[f"Astats/{size_of(r['model'])}"]["k_meanfrac_min_layer"] = round(
            min(d["k_meanfrac"] for d in L.values()), 4)
    for r in Bs:
        s[f"Bstats/{size_of(r['model'])}/{r['rev']}"] = {
            k: round(layer_mean(r["layers"], k), 4) for k in ("k_meanfrac", "v_meanfrac", "k_ratio")}
    tb = ppl_table(B)
    for (sz, rev), row in tb.items():
        s[f"B/{sz}/{rev}"] = {k: round(v, 3) for k, v in row.items()}
    json.dump(s, open(os.path.join(RES, "summary.json"), "w"), indent=1, sort_keys=True)
    return s


def rng(vals, f="{:.2f}"):
    if not vals:
        return "?"
    lo, hi = f.format(min(vals)), f.format(max(vals))
    return lo if lo == hi else f"{lo}--{hi}"


def macros(A, As, B, Bs, Cp, Cs):
    """Every number quoted in the prose, computed from the result files."""
    import math
    M = {}
    t = ppl_table(A)
    sizes = [s for s in SIZES if (s, "main") in t]
    rk = [layer_mean(r["layers"], "k_meanfrac") for r in As]
    rv = [layer_mean(r["layers"], "v_meanfrac") for r in As]
    M["KEYRHO"] = f"{min(rk):.2f}--{max(rk):.2f}" if rk else "?"
    big = [layer_mean(r["layers"], "k_meanfrac") for r in As if size_of(r["model"]) != "1b"]
    oneb = [r for r in As if size_of(r["model"]) == "1b"]
    M["KEYRHOBIG"] = rng(big)
    if oneb:
        v = [d["k_meanfrac"] for d in oneb[0]["layers"].values()]
        M["KEYRHOONEB"] = f"{min(v):.2f}--{max(v):.2f}"
    M["VALRHO"] = f"{min(rv):.2f}--{max(rv):.2f}" if rv else "?"
    hi = [s for s in sizes if s != "1b"]  # high-offset models
    nf = [t[(s, "main")]["K-tok4"] / t[(s, "main")]["fp"] for s in hi if "K-tok4" in t[(s, "main")]]
    M["NAIVEFOUR"] = f"{min(nf):.1f}--{max(nf):.1f}" if nf else "?"
    if ("1b", "main") in t:
        r1 = t[("1b", "main")]
        M["NAIVEONEB"] = f"{100 * (r1['K-tok4'] / r1['fp'] - 1):.0f}"
    # share of the log-perplexity gap closed by centering alone
    g = []
    for s in hi:
        r = t[(s, "main")]
        if "K-tok4+ctr" in r and "K-tok4" in r:
            g.append(1 - math.log(r["K-tok4+ctr"] / r["fp"]) / math.log(r["K-tok4"] / r["fp"]))
    M["CTRGAIN"] = f"{100 * min(g):.0f}--{100 * max(g):.0f}\\% (in log perplexity)" if g else "?"
    c = []
    for s in sizes:
        r = t[(s, "main")]
        cand = [v for k, v in r.items() if k.startswith("K-tok4+ctr") and "V-" not in k]
        if cand and "K-ch4" in r:
            c.append(min(cand) / r["K-ch4"] - 1)
    M["CLOSEFOUR"] = f"{100 * min(c):.0f}--{100 * max(c):.0f}\\% perplexity" if c else "?"
    early = [r for r in Bs if step_num(r["rev"]) == 0]
    late = [r for r in Bs if step_num(r["rev"]) == 143000]
    M["RHOINIT"] = rng([layer_mean(r["layers"], "k_meanfrac") for r in early])
    M["RHOEND"] = rng([layer_mean(r["layers"], "k_meanfrac") for r in late])
    d = json.load(open(os.path.join(RES, "dose.json"))) if os.path.exists(os.path.join(RES, "dose.json")) else {}
    M["DOSESP"] = f"{d.get('spearman', float('nan')):.2f}"
    fo = os.path.join(RES, "olmo_dose.json")
    if os.path.exists(fo):
        o = json.load(open(fo))
        M["DOSESPALL"] = f"{o['spearman_all']:.2f}"
        M["DOSENALL"] = str(o["n_all"])
        M["DOSENOLMO"] = str(o["n_olmo"])
        M["OLMORHOMAX"] = f"{o['rho_max_olmo']:.2f}"
        M["OLMODMGMAX"] = f"{100 * (o['ratio_max_olmo'] - 1):.1f}\\%"
    fs = os.path.join(RES, "survey.json")
    if os.path.exists(fs):
        o = json.load(open(fs))
        M["SURVN"] = str(o["n"])
        M["SURVSPRHO"] = f"{o['spearman_rho']:.2f}"
        M["SURVSPRATIO"] = f"{o['spearman_ratio']:.2f}"
        M["SURVRHO"] = f"{o['rho_min']:.2f}--{o['rho_max']:.2f}"
        M["SURVDMG"] = f"{o['dmg_min']:.2f}$\\times$ to {o['dmg_max']:.0f}$\\times$"
        M["DOSESPSURV"] = f"{o['spearman_pooled']:.2f}"
        M["DOSENSURV"] = str(o["n_pooled"])
    rows = load("bits.jsonl")
    if rows:
        xs = [r["pred_bits"] for r in rows]
        ys = [r["meas_bits_4"] for r in rows]
        mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
        sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
        r_ = sxy / math.sqrt(sum((x - mx) ** 2 for x in xs) * sum((y - my) ** 2 for y in ys))
        M["BITSR"] = f"{r_:.2f}"
        M["BITSN"] = str(len(rows))
        M["BITSSLOPE"] = f"{sum(x * y for x, y in zip(xs, ys)) / sum(x * x for x in xs):.2f}"
    R = json.load(open(os.path.join(RES, "roofline.json")))
    fp = next(r for r in R["rows"] if r["model"] == "Pythia-6.9B" and r["hw"] == "H100 SXM"
              and r["scheme"] == "fp16" and r.get("B") == 16)
    i4, i32 = R["ctx"].index(4096), R["ctx"].index(32768)
    M["ROOFSHARE"] = (f"for the 6.9B model at batch 16 on an H100 it is {100 * fp['kv_share'][i4]:.0f}\\% "
                      f"of the bytes at 4k tokens and {100 * fp['kv_share'][i32]:.0f}\\% at 32k")
    M.setdefault("GENERALTEXT", "")
    M.setdefault("JOINTTEXT", "")
    M["CODEURL"] = "https://github.com/reporter6320/kv-centering"
    # position-aware centering (results/G_ppl.jsonl)
    G = pctr_grid()
    if G:
        cells, ex = 0, {2: [], 3: [], 4: []}
        for m in PCTR_PYTHIA + PCTR_OTHER:
            for seq in (512, 2048):
                fp = G.get((m, seq, "fp"))
                for b in (2, 3, 4):
                    c, p = pctr_cell(G, m, seq, b, "const"), pctr_cell(G, m, seq, b, "pos")
                    if None in (fp, c, p):
                        continue
                    assert p < c, (m, seq, b)
                    cells += 1
                    if m in PCTR_PYTHIA:
                        ex[b].append((c - fp) / (p - fp))
        M["PCTRCELLS"] = str(cells)
        M["PCTRTWO"] = f"{min(ex[2]):.1f}--{max(ex[2]):.1f}$\\times$"
        M["PCTRTHREE"] = f"{min(ex[3]):.1f}--{max(ex[3]):.1f}$\\times$"
        gaps = [pctr_cell(G, f"pythia-{sz}", q, 4, "pos") / G[(f"pythia-{sz}", q, "K-ch4")] - 1
                for sz in ("1b", "1.4b", "2.8b") for q in (512, 2048)]
        M["PCTRFOURBIG"] = f"{100 * max(gaps):.1f}"
        p, c = pctr_cell(G, "pythia-2.8b", 2048, 2, "pos"), G.get(("pythia-2.8b", 2048, "K-ch2"))
        M["PCTRTWOBIGL"] = f"{100 * (p / c - 1):.1f}\\%" if None not in (p, c) else "--"
    with open(os.path.join(PAP, "macros.tex"), "w") as f:
        for k, v in M.items():
            f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
    return M


def sync_paper_figures():
    """Copy figure PDFs into paper/figures so the LaTeX folder is self-contained."""
    import shutil
    dst = os.path.join(PAP, "figures")
    os.makedirs(dst, exist_ok=True)
    for f in os.listdir(FIG):
        if f.endswith(".pdf"):
            shutil.copy(os.path.join(FIG, f), dst)


if __name__ == "__main__":
    A, As, B, Bs, Cp, Cs = (load(f) for f in ("A_ppl.jsonl", "A_stats.jsonl", "B_ppl.jsonl",
                                              "B_stats.jsonl", "C_ppl.jsonl", "C_stats.jsonl"))
    Dp, Ds = load("D_ppl.jsonl"), load("D_stats.jsonl")
    B, Bs = B + Dp, Bs + Ds  # Pythia-1B training checkpoints join the training sweep
    fig_dynamics(B, Bs)
    Op, Os = load("O_ppl.jsonl"), load("O_stats.jsonl")
    fig_olmo(Bs, Op, Os)
    pts = fig_dose(A, As, B, Bs, Cp, Cs)
    table_general(Cp, Cs)
    fig_bits()
    if pts:
        import math
        xs = [p[0] for p in pts]
        ys = [math.log(p[1]) for p in pts]
        mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
        cov = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
        r = cov / math.sqrt(sum((x - mx) ** 2 for x in xs) * sum((y - my) ** 2 for y in ys))
        def ranks(v):
            o = sorted(range(len(v)), key=lambda i: v[i])
            rk = [0] * len(v)
            for j, i in enumerate(o):
                rk[i] = j
            return rk
        rx, ry = ranks(xs), ranks(ys)
        n = len(xs)
        sp = 1 - 6 * sum((a - b) ** 2 for a, b in zip(rx, ry)) / (n * (n * n - 1))
        print(f"dose: n={len(pts)} pearson(rho, log ratio)={r:.3f} spearman={sp:.3f}")
        json.dump({"n": len(pts), "pearson": r, "spearman": sp, "pts": pts},
                  open(os.path.join(RES, "dose.json"), "w"), indent=1)
        # OLMo checkpoints (>= 1B tokens) added to the same rank correlation
        t = defaultdict(dict)
        for q in Op:
            t[(q["model"], q["rev"])][q["cfg"]] = q["ppl"]
        op = [(layer_mean(q["layers"], "k_meanfrac"),
               t[(q["model"], q["rev"])]["K-tok4"] / t[(q["model"], q["rev"])]["fp"])
              for q in Os if olmo_tokens(q["rev"]) >= 1e9 and "K-tok4" in t[(q["model"], q["rev"])]]
        def spear(v):
            a, b = ranks([x for x, _ in v]), ranks([y for _, y in v])
            m = len(v)
            return 1 - 6 * sum((i - j) ** 2 for i, j in zip(a, b)) / (m * (m * m - 1))
        allp = [(p[0], p[1]) for p in pts] + op
        if op:
            json.dump({"n_olmo": len(op), "spearman_olmo": spear(op), "n_all": len(allp),
                       "spearman_all": spear(allp), "rho_max_olmo": max(x for x, _ in op),
                       "ratio_max_olmo": max(y for _, y in op)},
                      open(os.path.join(RES, "olmo_dose.json"), "w"), indent=1)
        survey(allp)
    fig_layers(As)
    fig_roofline()
    if A:
        table_keys(A)
        table_values_joint(A)
    if B:
        table_ratio(B, Bs)
    summary(A, As, B, Bs)
    if A:
        for k, v in macros(A, As, B, Bs, Cp, Cs).items():
            print(f"  {k} = {v}")
    table_calib()
    table_ctx()
    table_pctr()
    table_pctr(PCTR_OTHER, "tab_pctr_other.tex", lambda m: m)
    table_lambada()
    table_long()
    fig_long()
    sync_paper_figures()
    print("ok", len(A), len(As), len(B), len(Bs))
