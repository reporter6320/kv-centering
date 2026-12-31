"""Run all experiments. Resumable: finished (model, revision, config) rows are skipped.

  A: scale sweep, final checkpoints of Pythia-70m ... 1.4b, many quantization configs
  B: training-dynamics sweep over Pythia checkpoints for 70m / 160m / 410m
"""
import json
import os
import shutil
import sys
import time

import torch
from transformers import AutoTokenizer

import kvq
from kvq import KVConfig as C

torch.manual_seed(0)
torch.set_num_threads(os.cpu_count())
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
N_EVAL, N_CAL, SEQ = 32, 16, 512

CONFIGS_A = (
    [C()]
    + [C("tok", b) for b in (2, 3, 4, 8)]
    + [C("tok", b, center_k=True) for b in (2, 3, 4)]
    + [C("tok", b, smooth_k=1) for b in (3, 4)]
    + [C("tok", b, center_k=True, smooth_k=1) for b in (2, 3, 4)]
    + [C("tok", b, center_k=True, smooth_k=0.5) for b in (2, 3, 4)]
    + [C("ch", b) for b in (2, 3, 4)]
    + [C(None, 16, "tok", b) for b in (2, 3, 4)]
    + [C(None, 16, "tok", b, center_v=True) for b in (2, 3, 4)]
    + [C(None, 16, "ch", b) for b in (2, 4)]
    + [
        C("tok", 4, "tok", 4),
        C("tok", 4, "tok", 4, center_k=True, smooth_k=1),
        C("tok", 3, "tok", 3, center_k=True, smooth_k=1),
        C("ch", 4, "tok", 4),
        C("ch", 2, "tok", 2),
    ]
    + [C("tok", b, rotate_k=True) for b in (2, 3, 4)]
    + [C("tok", b, center_k=True, rotate_k=True) for b in (2, 3, 4)]
    + [C("tok", b, center_k=True, smooth_k=0.5, rotate_k=True) for b in (2, 3, 4)]
    + [C("tok", 4, center_k=True, smooth_k=1, rotate_k=True)]
    + [C("tok", 4, "tok", 4, center_k=True, rotate_k=True),
       C("tok", 3, "tok", 3, center_k=True, rotate_k=True),
       C("tok", 2, "tok", 2, center_k=True, rotate_k=True)]
)
CONFIGS_B = [
    C(),
    C("tok", 4),
    C("tok", 4, center_k=True),
    C("tok", 4, smooth_k=1),
    C("tok", 4, center_k=True, smooth_k=1),
    C("tok", 2, center_k=True, smooth_k=1),
    C("ch", 4),
    C("ch", 2),
    C(None, 16, "tok", 4),
    C(None, 16, "tok", 2),
]
CONFIGS_C = (
    [C()]
    + [C("tok", b) for b in (2, 3, 4)]
    + [C("tok", b, center_k=True) for b in (2, 3, 4)]
    + [C("tok", 4, smooth_k=1)]
    + [C("tok", b, center_k=True, smooth_k=1) for b in (2, 3, 4)]
    + [C("ch", b) for b in (2, 3, 4)]
    + [C(None, 16, "tok", b) for b in (2, 4)]
    + [C(None, 16, "tok", 4, center_v=True)]
    + [C("tok", b, rotate_k=True) for b in (2, 3, 4)]
    + [C("tok", b, center_k=True, rotate_k=True) for b in (2, 3, 4)]
    + [C("tok", b, center_k=True, smooth_k=0.5, rotate_k=True) for b in (2, 3, 4)]
    + [C("tok", b, center_k=True, smooth_k=0.5) for b in (2, 3, 4)]
)
MODELS_C = ["HuggingFaceTB/SmolLM2-135M", "HuggingFaceTB/SmolLM2-360M", "Qwen/Qwen2.5-0.5B"]
STEPS_B = [0, 128, 512, 1000, 2000, 4000, 8000, 16000, 33000, 66000, 143000]


def done_keys(path):
    if not os.path.exists(path):
        return set()
    with open(path) as f:
        return {(r["model"], r["rev"], r["cfg"]) for r in map(json.loads, f)}


def append(path, row):
    with open(path, "a") as f:
        f.write(json.dumps(row) + "\n")


def drop_cache(model):
    from huggingface_hub.constants import HF_HUB_CACHE

    d = os.path.join(HF_HUB_CACHE, "models--" + model.replace("/", "--"))
    shutil.rmtree(d, ignore_errors=True)
    # newer hub versions keep blobs in a shared folder: remove unreferenced ones too
    shutil.rmtree(os.path.join(HF_HUB_CACHE, "blobs"), ignore_errors=True)


def run(model, rev, configs, out, stats_out, dtype=torch.float32, batch=8):
    done = done_keys(out)
    need = [c for c in configs if (model, rev, c.name()) not in done]
    need_stats = (model, rev, "stats") not in done_keys(stats_out)
    if not need and not need_stats:
        return
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(model)
    toks = kvq.load_eval_tokens(tok, N_EVAL, SEQ)
    cal = kvq.load_calib_tokens(tok, N_CAL, SEQ)
    m = kvq.load_model(model, rev, dtype)
    kvq.calibrate_center(m, cal, batch)
    for c in need:
        t = time.time()
        p = kvq.perplexity(m, toks, c, batch)
        append(out, {"model": model, "rev": rev, "cfg": c.name(), "ppl": p, "sec": time.time() - t})
        print(f"{model} {rev} {c.name():32s} {p:10.3f}", flush=True)
    if need_stats:
        s = kvq.collect_stats(m, toks, batch)
        append(stats_out, {"model": model, "rev": rev, "cfg": "stats", "layers": s})
    del m
    print(f"== {model} {rev} done in {time.time() - t0:.0f}s", flush=True)


def sweep_b(size):
    model = f"EleutherAI/pythia-{size}"
    for st in STEPS_B:
        run(model, f"step{st}", CONFIGS_B, f"{RES}/B_ppl.jsonl", f"{RES}/B_stats.jsonl")
        drop_cache(model)


def sweep_a():
    for size in ("70m", "160m", "410m", "1b", "1.4b"):
        model = f"EleutherAI/pythia-{size}"
        cfgs = CONFIGS_A
        if size == "1.4b":  # largest model: only the configurations the paper reports
            core = {"fp", "K-tok2", "K-tok3", "K-tok4", "K-tok2+ctr", "K-tok3+ctr", "K-tok4+ctr",
                    "K-tok4+sm1", "K-tok4+rot", "K-tok2+ctr+sm1", "K-tok3+ctr+sm1",
                    "K-tok4+ctr+sm1", "K-tok2+ctr+sm0.5", "K-tok4+ctr+sm0.5", "K-tok4+ctr+rot",
                    "K-tok2+ctr+sm0.5+rot", "K-ch2", "K-ch3", "K-ch4", "V-tok2", "V-tok4",
                    "V-tok4+vctr", "K-tok4+V-tok4+ctr+sm1", "K-ch4+V-tok4", "K-ch2+V-tok2",
                    "K-tok2+V-tok2+ctr+rot"}
            cfgs = [c for c in CONFIGS_A if c.name() in core]
        run(model, "main", cfgs, f"{RES}/A_ppl.jsonl", f"{RES}/A_stats.jsonl")
        drop_cache(model)


CONFIGS_D = [C(), C("tok", 4), C("tok", 4, center_k=True), C("tok", 2), C("tok", 2, center_k=True),
             C("tok", 2, center_k=True, smooth_k=0.5, rotate_k=True), C("ch", 4), C("ch", 2)]
STEPS_D = [512, 1000, 2000, 4000, 8000, 16000, 33000, 66000, 143000]


def sweep_d():
    """Training dynamics of Pythia-1B, the low-offset outlier."""
    model = "EleutherAI/pythia-1b"
    for st in STEPS_D:
        run(model, f"step{st}", CONFIGS_D, f"{RES}/D_ppl.jsonl", f"{RES}/D_stats.jsonl")
        drop_cache(model)


CONFIGS_D28 = [C(), C("tok", 4), C("tok", 4, center_k=True), C("ch", 4)]
STEPS_D28 = [512, 2000, 8000, 16000, 33000, 66000, 143000]


def sweep_d28():
    """Training dynamics of Pythia-2.8B (bf16 weights): offset share and 4-bit damage."""
    model = "EleutherAI/pythia-2.8b"
    for st in STEPS_D28:
        run(model, f"step{st}", CONFIGS_D28, f"{RES}/D_ppl.jsonl", f"{RES}/D_stats.jsonl", dtype=torch.bfloat16)
        drop_cache(model)


CORE_E = {"fp", "K-tok2", "K-tok3", "K-tok4", "K-tok2+ctr", "K-tok4+ctr", "K-tok4+sm1",
          "K-tok4+rot", "K-tok4+ctr+sm1", "K-tok2+ctr+sm0.5", "K-tok4+ctr+rot",
          "K-tok2+ctr+sm0.5+rot", "K-ch2", "K-ch4", "K-ch4+V-tok4", "K-tok4+V-tok4+ctr+sm1"}


def sweep_e():
    """Pythia-2.8B, final checkpoint, bf16 weights (fp32 quantizers and statistics)."""
    model = "EleutherAI/pythia-2.8b"
    cfgs = [c for c in CONFIGS_A if c.name() in CORE_E]
    run(model, "main", cfgs, f"{RES}/A_ppl.jsonl", f"{RES}/A_stats.jsonl", dtype=torch.bfloat16)
    drop_cache(model)


def sweep_c():
    for model in MODELS_C:
        run(model, "main", CONFIGS_C, f"{RES}/C_ppl.jsonl", f"{RES}/C_stats.jsonl")
        drop_cache(model)


CONFIGS_O = [C(), C("tok", 4), C("tok", 4, center_k=True), C("ch", 4),
             C("tok", 2, center_k=True), C("ch", 2)]
REVS_O = {
    "allenai/OLMo-1B-hf": ["step1000-tokens4B", "step2000-tokens8B", "step4000-tokens16B",
                           "step10000-tokens41B", "step16000-tokens67B", "step30000-tokens125B",
                           "step66000-tokens276B", "step117850-tokens494B", "step330000-tokens1383B",
                           "step738020-tokens3094B"],
    "allenai/OLMo-2-0425-1B": ["stage1-step0-tokens0B", "stage1-step300-tokens1B",
                               "stage1-step10000-tokens21B", "stage1-step20000-tokens42B",
                               "stage1-step40000-tokens84B", "stage1-step80000-tokens168B",
                               "stage1-step160000-tokens336B", "stage1-step330000-tokens693B",
                               "stage1-step660000-tokens1385B", "stage1-step1300000-tokens2727B",
                               "stage1-step1907359-tokens4001B"],
}


def sweep_o(model):
    """Training dynamics of a second family: OLMo-1B and OLMo-2-1B (QK-norm) checkpoints."""
    for rev in REVS_O[model]:
        run(model, rev, CONFIGS_O, f"{RES}/O_ppl.jsonl", f"{RES}/O_stats.jsonl")
        drop_cache(model)


# Plan S: survey of small open models at SEQ=512, final checkpoints ("main"), CONFIGS_O.
# fp32 up to 1.7B parameters, bf16 above (fp32 quantizers and statistics either way).
# Before a model runs, hookcheck.check() verifies on its real config (2 layers, random
# weights) that kvq's hook fires in every layer, quantizes the key *after* RoPE
# (matched against an independent RoPE of the pre-RoPE key), leaves fp logits equal to
# stock sdpa and changes them when quantizing. A model that fails is dropped.
# Dropped models: decided by that check at run time. A failing model is kept in
# S_arch.json with "dropped": true and the reason, and gets no perplexity rows.
MODELS_S = [
    ("Qwen/Qwen2.5-0.5B", torch.float32),
    ("Qwen/Qwen2.5-1.5B", torch.float32),
    ("Qwen/Qwen2.5-3B", torch.bfloat16),
    ("Qwen/Qwen3-0.6B", torch.float32),
    ("Qwen/Qwen3-1.7B", torch.float32),
    ("HuggingFaceTB/SmolLM2-1.7B", torch.float32),
    ("TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T", torch.float32),
    ("stabilityai/stablelm-2-1_6b", torch.float32),
    ("microsoft/phi-1_5", torch.float32),
    ("microsoft/phi-2", torch.bfloat16),
]


def sweep_s():
    import hookcheck

    arch_path = f"{RES}/S_arch.json"
    arch = json.load(open(arch_path)) if os.path.exists(arch_path) else {}
    for model, dtype in MODELS_S:
        if model not in arch:
            r = hookcheck.check(model)
            arch[model] = dict(r["arch"], dtype=str(dtype).replace("torch.", ""), hook_check={
                k: r[k] for k in ("fires_per_layer", "rope_rel_err", "rotated_vs_prerope",
                                  "fp_matches_sdpa", "quant_changes_logits")})
            if not r["ok"]:
                arch[model].update(dropped=True, reason="kvq hook check failed")
            with open(arch_path, "w") as f:
                json.dump(arch, f, indent=1)
        if arch[model].get("dropped"):
            print(f"!! {model}: dropped ({arch[model]['reason']})", flush=True)
            continue
        # batch 4: the 150k-token vocabularies make batch-8 logits too large for 16 GB
        run(model, "main", CONFIGS_O, f"{RES}/S_ppl.jsonl", f"{RES}/S_stats.jsonl", dtype=dtype, batch=4)
        drop_cache(model)


def with_retry(fn, *a, tries=5):
    for i in range(tries):
        try:
            return fn(*a)
        except Exception as e:  # network / rate-limit errors: back off and resume
            print(f"!! {fn.__name__}{a} failed ({e!r}); retry {i + 1}/{tries}", flush=True)
            time.sleep(120 * (i + 1))


if __name__ == "__main__":
    plan = sys.argv[1:] or ["B70m", "A", "B160m", "B410m", "C"]
    for p in plan:
        if p == "A":
            with_retry(sweep_a)
        elif p == "C":
            with_retry(sweep_c)
        elif p == "D":
            with_retry(sweep_d)
        elif p == "D28":
            with_retry(sweep_d28)
        elif p == "E":
            with_retry(sweep_e)
        elif p == "O1":
            with_retry(sweep_o, "allenai/OLMo-1B-hf")
        elif p == "S":
            with_retry(sweep_s)
        elif p == "O2":
            with_retry(sweep_o, "allenai/OLMo-2-0425-1B")
        else:
            with_retry(sweep_b, p[1:])
