"""Simulated KV-cache quantization and KV statistics for GPT-NeoX (Pythia) models.

The hook sits exactly where the KV cache is written: after RoPE has been applied
to the keys. Keys/values are fake-quantized (quantize -> dequantize) before the
attention product, which is numerically what a quantized cache returns to the
attention kernel.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch
from transformers import AttentionInterface
from transformers.integrations.sdpa_attention import sdpa_attention_forward


# --------------------------------------------------------------------------- #
# Quantizers
# --------------------------------------------------------------------------- #
def _fake_quant(x: torch.Tensor, bits: int, dim: int) -> torch.Tensor:
    """Asymmetric min-max round-to-nearest fake quantization along `dim` (computed in fp32)."""
    dt = x.dtype
    x = x.float()
    xmin = x.amin(dim=dim, keepdim=True)
    xmax = x.amax(dim=dim, keepdim=True)
    levels = 2**bits - 1
    scale = (xmax - xmin).clamp(min=1e-8) / levels
    q = torch.round((x - xmin) / scale).clamp(0, levels)
    return (q * scale + xmin).to(dt)


def quant_per_token(x: torch.Tensor, bits: int, group: int) -> torch.Tensor:
    """x: [B, H, T, D]. One scale/zero per (token, group of `group` channels)."""
    B, H, T, D = x.shape
    g = min(group, D)
    if D % g:  # e.g. head dim 80: one group per head
        g = D
    xg = x.reshape(B, H, T, D // g, g)
    return _fake_quant(xg, bits, dim=-1).reshape(B, H, T, D)


def quant_per_channel(x: torch.Tensor, bits: int, group: int) -> torch.Tensor:
    """x: [B, H, T, D]. One scale/zero per (channel, block of `group` tokens).

    Trailing tokens that do not fill a block are kept in full precision, which is
    how KIVI-style caches hold the residual window.
    """
    B, H, T, D = x.shape
    nb = T // group
    if nb == 0:
        return x
    head = x[:, :, : nb * group].reshape(B, H, nb, group, D)
    head = _fake_quant(head, bits, dim=3).reshape(B, H, nb * group, D)
    return torch.cat([head, x[:, :, nb * group :]], dim=2)


QUANTIZERS = {"tok": quant_per_token, "ch": quant_per_channel}


@dataclass
class KVConfig:
    k_mode: str | None = None  # "tok" | "ch" | None
    k_bits: int = 16
    v_mode: str | None = None
    v_bits: int = 16
    group: int = 64
    keep_sink: int = 0  # number of leading tokens kept in full precision
    center_k: bool = False  # subtract calibrated per-(layer, head, channel) key mean
    smooth_k: float = 0.0  # alpha: divide key channels by std^alpha, multiply queries
    center_v: bool = False  # subtract calibrated value mean, add it back after attention
    rotate_k: bool = False  # random-sign Hadamard rotation of keys and queries (exact)
    center_pos: bool = False  # position-aware centering: subtract R_t mu (rotary part added back)
    collect_stats: bool = False

    def name(self) -> str:
        parts = []
        if self.k_mode:
            parts.append(f"K-{self.k_mode}{self.k_bits}")
        if self.v_mode:
            parts.append(f"V-{self.v_mode}{self.v_bits}")
        name = "+".join(parts) or "fp"
        if self.center_k:
            name += "+ctr"
        if self.smooth_k:
            name += f"+sm{self.smooth_k:g}"
        if self.center_pos:
            name += "+pctr"
        if self.rotate_k:
            name += "+rot"
        if self.center_v:
            name += "+vctr"
        if self.keep_sink and name != "fp":
            name += f"+sink{self.keep_sink}"
        return name


@dataclass
class _State:
    cfg: KVConfig = field(default_factory=KVConfig)
    stats: dict = field(default_factory=dict)
    k_center: dict = field(default_factory=dict)  # layer -> [H, D]
    k_scale: dict = field(default_factory=dict)  # layer -> [H, D] channel std
    v_center: dict = field(default_factory=dict)  # layer -> [H, D]
    p_mean: dict = field(default_factory=dict)  # layer -> [H, D] mean of un-rotated keys
    p_scale: dict = field(default_factory=dict)  # layer -> [H, D] std of position-centred keys
    calib_pos: int = 0  # 1: accumulate p_mean, 2: accumulate residual variance
    calib: bool = False


STATE = _State()


_HAD = {}


def hadamard(d: int, device=None) -> torch.Tensor:
    """Orthonormal random-sign Hadamard matrix (fixed seed), d a power of two."""
    if d not in _HAD and d & (d - 1):
        # not a power of two (e.g. 80): use a fixed random orthogonal matrix instead
        g = torch.Generator().manual_seed(1234)
        q, r = torch.linalg.qr(torch.randn(d, d, generator=g))
        _HAD[d] = q * torch.sign(torch.diagonal(r))[None, :]
    if d not in _HAD:
        H = torch.ones(1, 1)
        while H.shape[0] < d:
            H = torch.cat([torch.cat([H, H], 1), torch.cat([H, -H], 1)], 0)
        g = torch.Generator().manual_seed(1234)
        sign = torch.randint(0, 2, (d,), generator=g).float() * 2 - 1
        _HAD[d] = (H * sign[None, :]) / d**0.5
    return _HAD[d]


def _rope(module, T, device):
    """cos/sin [T, rot] of the default (rotate-half) rotary embedding, positions 0..T-1.

    GPT-NeoX rotates the first `rotary_ndims` channels; Llama/Qwen2 rotate the whole head.
    """
    rot = getattr(module, "rotary_ndims", None) or module.head_dim
    rp = getattr(module.config, "rope_parameters", None) or {}
    theta = rp.get("rope_theta", getattr(module.config, "rope_theta", 10000.0))
    inv = 1.0 / (theta ** (torch.arange(0, rot, 2, device=device).float() / rot))
    f = torch.outer(torch.arange(T, device=device).float(), inv)
    emb = torch.cat([f, f], -1)
    return emb.cos(), emb.sin(), rot


def _rotate(x, cos, sin, inverse=False):
    h = x.shape[-1] // 2
    rh = torch.cat([-x[..., h:], x[..., :h]], -1)
    return x * cos - rh * sin if inverse else x * cos + rh * sin


def _pos_offset(module, mu, T, device):
    """Offset of every position: R_t mu on rotary channels, mu elsewhere. [1, H, T, D]."""
    cos, sin, rot = _rope(module, T, device)
    H, D = mu.shape
    off = mu[None, :, None, :].expand(1, H, T, D).clone()
    off[..., :rot] = _rotate(off[..., :rot], cos, sin)
    return off, rot


# --------------------------------------------------------------------------- #
# Statistics
# --------------------------------------------------------------------------- #
def _rel_err(x: torch.Tensor, xq: torch.Tensor) -> float:
    return ((x - xq).pow(2).sum() / x.pow(2).sum().clamp(min=1e-12)).item()


def _collect(module, key: torch.Tensor, value: torch.Tensor) -> None:
    """Accumulate per-layer channel statistics of the cached K and V.

    Token 0 is excluded: it carries the well-known 'attention sink' massive
    activations, which would otherwise dominate every channel statistic.
    """
    li = module.layer_idx
    rot = getattr(module, "rotary_ndims", key.shape[-1])
    d = STATE.stats.setdefault(li, {"n": 0})
    k = key[:, :, 1:].float()
    v = value[:, :, 1:].float()
    for name, x in (("k", k), ("v", v)):
        ch = x.abs().mean(dim=(0, 2))  # [H, D] mean |x| per channel
        med = ch.median(dim=-1).values.clamp(min=1e-8)
        ratio = (ch.max(dim=-1).values / med).mean().item()
        mu = x.mean(dim=(0, 2))  # [H, D] per-channel mean over tokens
        mean_frac = (mu.pow(2).sum() / x.pow(2).mean(dim=(0, 2)).sum()).item()
        d[f"{name}_meanfrac"] = d.get(f"{name}_meanfrac", 0.0) + mean_frac
        rms = x.pow(2).mean(dim=(0, 2)).sqrt()  # [H, D]
        z = (rms - rms.mean(-1, keepdim=True)) / rms.std(-1, keepdim=True).clamp(min=1e-8)
        kurt = z.pow(4).mean(-1).mean().item()
        # share of total energy carried by rotary dims (they are rot/D of dims)
        energy = x.pow(2).sum(dim=(0, 2))  # [H, D]
        rot_share = (energy[:, :rot].sum() / energy.sum()).item()
        # mean |x| per channel normalised by head median, kept for plots
        prof = (ch / med[:, None]).mean(0).cpu()
        for qn, fn in (("tok", quant_per_token), ("ch", quant_per_channel)):
            for b in (2, 4):
                e = _rel_err(x, fn(x, b, 64))
                d[f"{name}_err_{qn}{b}"] = d.get(f"{name}_err_{qn}{b}", 0.0) + e
        d[f"{name}_ratio"] = d.get(f"{name}_ratio", 0.0) + ratio
        d[f"{name}_kurt"] = d.get(f"{name}_kurt", 0.0) + kurt
        d[f"{name}_rotshare"] = d.get(f"{name}_rotshare", 0.0) + rot_share
        d[f"{name}_prof"] = d.get(f"{name}_prof", 0) + prof
    d["rot_frac"] = rot / key.shape[-1]
    d["n"] += 1


def reset_stats() -> None:
    STATE.stats = {}


def finalize_stats() -> dict:
    out = {}
    for li, d in sorted(STATE.stats.items()):
        n = d["n"]
        out[li] = {
            k: (v / n if not torch.is_tensor(v) else (v / n).tolist())
            for k, v in d.items()
            if k not in ("n", "rot_frac")
        }
        out[li]["rot_frac"] = d["rot_frac"]
    return out


# --------------------------------------------------------------------------- #
# Attention hook
# --------------------------------------------------------------------------- #
def kvq_attention(module, query, key, value, attention_mask, **kwargs):
    cfg = STATE.cfg
    li = module.layer_idx
    if STATE.calib:
        acc = STATE.k_center.setdefault(li, [0.0, 0])
        acc[0] = acc[0] + key[:, :, 1:].float().sum(dim=(0, 2))
        acc[1] += key.shape[0] * (key.shape[2] - 1)
        STATE.v_center[li] = STATE.v_center.get(li, 0.0) + value[:, :, 1:].float().sum(dim=(0, 2))
        acc2 = STATE.k_scale.setdefault(li, 0.0)
        STATE.k_scale[li] = acc2 + key[:, :, 1:].float().pow(2).sum(dim=(0, 2))
    if STATE.calib_pos == 1:
        cos, sin, rot = _rope(module, key.shape[2], key.device)
        u = key.float().clone()
        u[..., :rot] = _rotate(u[..., :rot], cos, sin, inverse=True)
        a = STATE.p_mean.setdefault(li, [0.0, 0])
        a[0] = a[0] + u[:, :, 1:].sum(dim=(0, 2))
        a[1] += key.shape[0] * (key.shape[2] - 1)
    elif STATE.calib_pos == 2:
        off, _ = _pos_offset(module, STATE.p_mean[li], key.shape[2], key.device)
        r = (key.float() - off)[:, :, 1:]
        a = STATE.p_scale.setdefault(li, [0.0, 0])
        a[0] = a[0] + r.pow(2).sum(dim=(0, 2))
        a[1] += r.shape[0] * r.shape[2]
    if cfg.collect_stats:
        _collect(module, key, value)
    addback = None
    if cfg.center_pos:
        # Subtract the position-dependent offset R_t mu. The non-rotary part is
        # dropped for free (softmax shift invariance); the rotary part depends on
        # t, so it is added back after dequantization. It is computed from the
        # position alone: nothing is stored per token.
        off, rot = _pos_offset(module, STATE.p_mean[li].to(key.device), key.shape[2], key.device)
        # fp32 throughout so that subtract/add-back is exact also for bf16 models
        orig = key.dtype
        key, query = key.float(), query.float()
        key = key - off
        addback = torch.zeros_like(off)
        addback[..., :rot] = off[..., :rot]
    if cfg.center_k:
        # Softmax is invariant to adding a vector c to every key: q.(k - c)
        # shifts all logits of a query by the same q.c. Nothing is added back.
        key = key - STATE.k_center[li][None, :, None, :].to(key.dtype)
    if cfg.smooth_k:
        # q.k = (q*s).(k/s): per-channel rescaling folded into the (uncached) query.
        base = STATE.p_scale[li] if cfg.center_pos else STATE.k_scale[li]
        sc = base.pow(cfg.smooth_k)[None, :, None, :].to(key.dtype)
        key = key / sc
        if addback is not None:
            addback = addback / sc
        rep = query.shape[1] // key.shape[1]  # grouped-query attention
        query = query * (sc.repeat_interleave(rep, dim=1) if rep > 1 else sc)
    if cfg.rotate_k:
        # q.k = (qR).(kR) for orthogonal R; R acts on the head dimension.
        R = hadamard(key.shape[-1]).to(key.dtype)
        key = key @ R
        query = query @ R
        if addback is not None:
            addback = addback @ R
    if cfg.center_v:
        # attention weights sum to one, so sum_t a_t (v_t - c) + c is exact;
        # in deployment "+ c" folds into the output-projection bias.
        vc = STATE.v_center[li][None, :, None, :].to(value.dtype)
        value = value - vc
    s = cfg.keep_sink
    if cfg.k_mode:
        kq = QUANTIZERS[cfg.k_mode](key[:, :, s:], cfg.k_bits, cfg.group).to(key.dtype)
        key = torch.cat([key[:, :, :s], kq], dim=2) if s else kq
    if addback is not None:
        key = (key + addback).to(orig)
        query = query.to(orig)
    if cfg.v_mode:
        vq = QUANTIZERS[cfg.v_mode](value[:, :, s:], cfg.v_bits, cfg.group).to(value.dtype)
        value = torch.cat([value[:, :, :s], vq], dim=2) if s else vq
    out, w = sdpa_attention_forward(module, query, key, value, attention_mask, **kwargs)
    if cfg.center_v:
        vc = STATE.v_center[li]
        rep = out.shape[2] // vc.shape[0]  # grouped-query attention
        if rep > 1:
            vc = vc.repeat_interleave(rep, dim=0)
        out = out + vc[None, None, :, :].to(out.dtype)  # out: [B, T, H, D]
    return out, w


AttentionInterface.register("kvq", kvq_attention)


# --------------------------------------------------------------------------- #
# Evaluation helpers
# --------------------------------------------------------------------------- #
def load_eval_tokens(tokenizer, n_seq: int, seq_len: int) -> torch.Tensor:
    from datasets import load_dataset

    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    text = "\n\n".join(ds["text"])
    ids = tokenizer(text, return_tensors="pt").input_ids[0]
    need = n_seq * seq_len
    assert ids.numel() >= need, (ids.numel(), need)
    return ids[:need].view(n_seq, seq_len)


@torch.inference_mode()
def perplexity(model, tokens: torch.Tensor, cfg: KVConfig, batch: int = 8) -> float:
    STATE.cfg = cfg
    nll, cnt = 0.0, 0
    for i in range(0, tokens.shape[0], batch):
        x = tokens[i : i + batch]
        logits = model(x).logits[:, :-1].float()
        tgt = x[:, 1:]
        loss = torch.nn.functional.cross_entropy(
            logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1), reduction="sum"
        )
        nll += loss.item()
        cnt += tgt.numel()
    STATE.cfg = KVConfig()
    return math.exp(nll / cnt)


@torch.inference_mode()
def collect_stats(model, tokens: torch.Tensor, batch: int = 8) -> dict:
    reset_stats()
    STATE.cfg = KVConfig(collect_stats=True)
    for i in range(0, tokens.shape[0], batch):
        model(tokens[i : i + batch])
    STATE.cfg = KVConfig()
    return finalize_stats()


@torch.inference_mode()
def calibrate_center(model, tokens: torch.Tensor, batch: int = 8) -> None:
    STATE.k_center = {}
    STATE.k_scale = {}
    STATE.v_center = {}
    STATE.calib = True
    for i in range(0, tokens.shape[0], batch):
        model(tokens[i : i + batch])
    STATE.calib = False
    n = {li: a[1] for li, a in STATE.k_center.items()}
    STATE.k_center = {li: a[0] / a[1] for li, a in STATE.k_center.items()}
    STATE.v_center = {li: v / n[li] for li, v in STATE.v_center.items()}
    # channel std around the calibrated mean, normalised to geometric mean 1 per head
    sc = {}
    for li, sq in STATE.k_scale.items():
        var = (sq / n[li] - STATE.k_center[li].pow(2)).clamp(min=1e-6)
        std = var.sqrt()
        sc[li] = std / std.log().mean(-1, keepdim=True).exp()
    STATE.k_scale = sc


@torch.inference_mode()
def calibrate_pos(model, tokens: torch.Tensor, batch: int = 4) -> None:
    """Two passes: mean of un-rotated keys, then std of position-centred keys."""
    STATE.p_mean, STATE.p_scale = {}, {}
    for phase in (1, 2):
        STATE.calib_pos = phase
        for i in range(0, tokens.shape[0], batch):
            model(tokens[i : i + batch])
        if phase == 1:
            STATE.p_mean = {li: a[0] / a[1] for li, a in STATE.p_mean.items()}
    STATE.calib_pos = 0
    sc = {}
    for li, (sq, n) in STATE.p_scale.items():
        std = (sq / n).clamp(min=1e-12).sqrt()
        sc[li] = std / std.log().mean(-1, keepdim=True).exp()
    STATE.p_scale = sc


def load_calib_tokens(tokenizer, n_seq: int, seq_len: int) -> torch.Tensor:
    """Calibration text from the WikiText-2 *train* split (disjoint from eval)."""
    from datasets import load_dataset

    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    text = "\n\n".join(ds["text"][:4000])
    ids = tokenizer(text, return_tensors="pt").input_ids[0]
    return ids[: n_seq * seq_len].view(n_seq, seq_len)


def load_model(name: str, revision: str = "main", dtype=torch.float32):
    from transformers import AutoModelForCausalLM

    src, extra = name, {}
    if revision != "main" and name.startswith("EleutherAI/pythia"):
        # Some Pythia checkpoint branches (e.g. pythia-2.8b stepN) carry the FINAL model's
        # model.safetensors (same hash as on main) next to the real checkpoint, which is
        # either sharded safetensors or pytorch_model.bin; transformers would pick the
        # single safetensors file. Detect that and load the real checkpoint instead.
        import os
        from huggingface_hub import HfApi, snapshot_download
        api = HfApi()

        def st_hash(rev):
            info = api.model_info(name, revision=rev, files_metadata=True)
            return {s.rfilename: (s.lfs.sha256 if s.lfs else None) for s in info.siblings}

        here, main = st_hash(revision), st_hash("main")
        bogus = here.get("model.safetensors") and here.get("model.safetensors") == main.get("model.safetensors")
        if bogus and "model.safetensors.index.json" in here:
            src = snapshot_download(name, revision=revision,
                                    allow_patterns=["*.json", "model-*-of-*.safetensors"])
            for f in ("model.safetensors", "pytorch_model.bin"):  # may be cached from a plain load
                if os.path.lexists(os.path.join(src, f)):
                    os.remove(os.path.join(src, f))
            revision = None
        elif bogus:
            extra = {"use_safetensors": False}
    m = AutoModelForCausalLM.from_pretrained(
        src, revision=revision, attn_implementation="kvq", dtype=dtype, **extra
    )
    m.eval()
    return m
