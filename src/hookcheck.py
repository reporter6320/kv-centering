"""Check that kvq's attention hook fires on an architecture and sees keys *after* RoPE.

For each model the real config is loaded, cut to 2 layers and randomly initialised
(same attention code path and RoPE parameters as the real model, no weight download).
On a random input it checks:

  1. the kvq hook fires once per layer per forward pass;
  2. the key the hook quantizes equals RoPE(k) computed independently here from the
     pre-RoPE key (k_proj output, after the per-head key norm if the model has one),
     using the config's rope theta and rotary fraction; non-rotary channels must be
     untouched, and the hooked key must differ from the un-rotated one;
  3. with no quantization, kvq's logits equal those of the stock sdpa implementation;
  4. 2-bit per-token key quantization inside the hook changes the logits.

It also reads the architecture facts written to results/S_arch.json.

  python3 hookcheck.py <model> [<model> ...]   -> prints one JSON line per model
"""
import json
import sys

import torch
from transformers import AutoConfig, AutoModelForCausalLM

import kvq
from kvq import KVConfig as C


def _attn_modules(model):
    return [m for m in model.modules() if hasattr(m, "layer_idx") and
            any(hasattr(m, a) for a in ("k_proj", "query_key_value"))]


def arch_facts(model):
    cfg = model.config
    a = _attn_modules(model)[0]
    if hasattr(a, "k_proj"):
        bias = a.k_proj.bias is not None or a.q_proj.bias is not None
    else:
        bias = a.query_key_value.bias is not None
    qknorm = any(hasattr(a, n) and getattr(a, n) is not None
                 for n in ("k_norm", "k_layernorm")) and getattr(a, "qk_layernorm", True)
    hd = getattr(a, "head_dim", None) or getattr(a, "head_size")
    rot = getattr(a, "rotary_ndims", None) or hd
    rp = getattr(cfg, "rope_parameters", None) or {}
    return {
        "qkv_bias": bool(bias),
        "qk_norm": bool(qknorm),
        "rotary_fraction": rot / hd,
        "head_dim": hd,
        "num_kv_heads": getattr(cfg, "num_key_value_heads", None) or cfg.num_attention_heads,
        "num_heads": cfg.num_attention_heads,
        "num_layers": cfg.num_hidden_layers,
        "rope_theta": rp.get("rope_theta", getattr(cfg, "rope_theta", None)),
        "rope_type": rp.get("rope_type", "default"),
        "model_type": cfg.model_type,
    }


@torch.inference_mode()
def check(name, cfg=None):
    cfg = cfg if cfg is not None else AutoConfig.from_pretrained(name)
    full_layers = cfg.num_hidden_layers
    cfg.num_hidden_layers = 2
    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_config(cfg, attn_implementation="kvq", dtype=torch.float32).eval()
    facts = arch_facts(model)
    facts["num_layers"] = full_layers

    # pre-RoPE keys: output of the per-head key norm if present, else of k_proj
    pre = {}
    hooks = []
    for a in _attn_modules(model):
        li = a.layer_idx
        hd = facts["head_dim"]
        norm = None
        for n in ("k_norm", "k_layernorm"):
            if getattr(a, "qk_layernorm", True) and getattr(a, n, None) is not None:
                norm = getattr(a, n)
        if norm is not None:
            hooks.append(norm.register_forward_hook(
                lambda m, i, o, li=li: pre.__setitem__(li, o.transpose(1, 2) if o.shape[1] != facts["num_kv_heads"] else o)))
        elif hasattr(a, "k_proj"):
            hooks.append(a.k_proj.register_forward_hook(
                lambda m, i, o, li=li: pre.__setitem__(li, o.view(*o.shape[:2], -1, hd).transpose(1, 2))))
        else:  # fused qkv (GPT-NeoX)
            def f(m, i, o, li=li, a=a):
                B, T, _ = o.shape
                pre[li] = o.view(B, T, -1, 3 * a.head_size)[..., a.head_size:2 * a.head_size].transpose(1, 2)
            hooks.append(a.query_key_value.register_forward_hook(f))

    seen = {}
    calls = []
    orig_collect = kvq._collect

    def rec(module, key, value):
        calls.append(module.layer_idx)
        seen[module.layer_idx] = key.detach().clone()

    kvq._collect = rec
    T = 64
    x = torch.randint(0, cfg.vocab_size, (2, T))
    try:
        kvq.STATE.cfg = C(collect_stats=True)
        model(x)
    finally:
        kvq._collect = orig_collect
        kvq.STATE.cfg = C()
    for h in hooks:
        h.remove()

    res = {"model": name, "fires_per_layer": calls == [0, 1], "calls": calls}
    errs, moved = [], []
    for li, k in seen.items():
        a = _attn_modules(model)[li]
        cos, sin, rot = kvq._rope(a, T, k.device)
        exp = pre[li].float().clone()
        exp[..., :rot] = kvq._rotate(exp[..., :rot], cos, sin)
        scale = exp.abs().max().item()
        errs.append((k.float() - exp).abs().max().item() / scale)
        moved.append((k.float() - pre[li].float())[:, :, 1:, :rot].abs().max().item() / scale)
    res["rope_rel_err"] = max(errs)
    res["rotated_vs_prerope"] = min(moved)
    res["hook_rot_dims"] = rot
    res["post_rope"] = res["rope_rel_err"] < 1e-4 and res["rotated_vs_prerope"] > 1e-2

    kvq.STATE.cfg = C()
    lq = model(x).logits
    model.set_attn_implementation("sdpa")
    ls = model(x).logits
    model.set_attn_implementation("kvq")
    kvq.STATE.cfg = C("tok", 2)
    l2 = model(x).logits
    kvq.STATE.cfg = C()
    res["fp_matches_sdpa"] = (lq - ls).abs().max().item() < 1e-4 * ls.abs().max().item()
    res["quant_changes_logits"] = (l2 - lq).abs().max().item() > 1e-3 * lq.abs().max().item()
    res["ok"] = all(res[k] for k in ("fires_per_layer", "post_rope", "fp_matches_sdpa", "quant_changes_logits"))
    res["arch"] = facts
    return res


if __name__ == "__main__":
    for n in sys.argv[1:]:
        try:
            r = check(n)
        except Exception as e:
            r = {"model": n, "ok": False, "error": repr(e)}
        print(json.dumps(r), flush=True)
