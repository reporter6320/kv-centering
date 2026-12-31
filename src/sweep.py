"""Run all experiments. Resumable: finished (model, revision, config) rows are skipped.

  A: scale sweep, final checkpoints of Pythia-70m ... 1.4b, many quantization configs
  B: training-dynamics sweep over Pythia checkpoints for 70m / 160m / 410m
  L: 7B models (Qwen2.5-7B, OLMo-2-1124-7B), CONFIGS_O + position-aware centring, 512 and 2048 tokens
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
    """(model, rev, cfg, seq) of finished rows; seq is None for rows written without a "seq" tag."""
    if not os.path.exists(path):
        return set()
    with open(path) as f:
        return {(r["model"], r["rev"], r["cfg"], r.get("seq")) for r in map(json.loads, f)}


def append(path, row):
    with open(path, "a") as f:
        f.write(json.dumps(row) + "\n")


def drop_cache(model):
    from huggingface_hub.constants import HF_HUB_CACHE

    d = os.path.join(HF_HUB_CACHE, "models--" + model.replace("/", "--"))
    shutil.rmtree(d, ignore_errors=True)
    # newer hub versions keep blobs in a shared folder: remove unreferenced ones too
    shutil.rmtree(os.path.join(HF_HUB_CACHE, "blobs"), ignore_errors=True)


def run(model, rev, configs, out, stats_out, dtype=torch.float32, seqs=None, device="cpu"):
    """Evaluate `configs` on one checkpoint and append ppl rows to `out`, KV stats to `stats_out`.

    seqs: None keeps the original single evaluation (N_EVAL x SEQ, untagged rows). A dict
    {seq_len: (n_seq, batch)} evaluates every window from one load and calibration and tags
    each row with "seq". Calibration is always N_CAL x SEQ train tokens, as in pctr.py.
    Position-aware centring (center_pos) configs also get calibrate_pos.
    """
    windows = seqs or {None: (N_EVAL, 8)}
    done, done_s = done_keys(out), done_keys(stats_out)
    need = {s: [c for c in configs if (model, rev, c.name(), s) not in done] for s in windows}
    need_stats = {s for s in windows if (model, rev, "stats", s) not in done_s}
    if not any(need.values()) and not need_stats:
        return
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(model)
    cal = kvq.load_calib_tokens(tok, N_CAL, SEQ).to(device)
    m = kvq.load_model(model, rev, dtype).to(device)
    if device != "cpu":
        # kvq.hadamard builds and caches its matrix on the CPU; cache it on the model's device
        hd = getattr(m.config, "head_dim", None) or m.config.hidden_size // m.config.num_attention_heads
        kvq._HAD[hd] = kvq.hadamard(hd).to(device)
    kvq.calibrate_center(m, cal)
    if any(c.center_pos for c in configs):
        kvq.calibrate_pos(m, cal)
    for s, (n, batch) in windows.items():
        if not need[s] and s not in need_stats:
            continue
        toks = kvq.load_eval_tokens(tok, n, s or SEQ).to(device)
        tag = {} if s is None else {"seq": s}
        for c in need[s]:
            t = time.time()
            p = kvq.perplexity(m, toks, c, batch=batch)
            append(out, {"model": model, "rev": rev, "cfg": c.name(), **tag, "ppl": p, "sec": time.time() - t})
            print(f"{model} {rev} {f'{s} ' if s else ''}{c.name():32s} {p:10.3f}", flush=True)
        if s in need_stats:
            st = kvq.collect_stats(m, toks, batch=batch)
            append(stats_out, {"model": model, "rev": rev, "cfg": "stats", **tag, "layers": st})
    del m
    if device != "cpu":
        torch.cuda.empty_cache()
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


# position-aware centring configs of pctr.py (its matched constant-centring baselines are
# covered by CONFIGS_O)
CONFIGS_PCTR = [C(center_pos=True),
                C("tok", 4, center_pos=True), C("tok", 4, center_pos=True, smooth_k=1),
                C("tok", 4, center_pos=True, smooth_k=1, rotate_k=True),
                C("tok", 4, center_pos=True, rotate_k=True),
                C("tok", 3, center_pos=True, smooth_k=1, rotate_k=True),
                C("tok", 2, center_pos=True, smooth_k=0.5, rotate_k=True),
                C("tok", 2, center_pos=True, smooth_k=1, rotate_k=True)]
CONFIGS_L = CONFIGS_O + CONFIGS_PCTR
MODELS_L = ["Qwen/Qwen2.5-7B", "allenai/OLMo-2-1124-7B"]
# same 16k WikiText-2 test tokens in both windows (as pctr.py): {seq: (n_seq, batch)}
SEQS_L = {512: (32, 8), 2048: (8, 2)}


def sweep_l():
    """7B models, final checkpoints: bf16 weights (on GPU if available), fp32 fake quantizers."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    for model in MODELS_L:
        run(model, "main", CONFIGS_L, f"{RES}/L_ppl.jsonl", f"{RES}/L_stats.jsonl",
            dtype=torch.bfloat16, seqs=SEQS_L, device=device)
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
        elif p == "O2":
            with_retry(sweep_o, "allenai/OLMo-2-0425-1B")
        elif p == "L":
            with_retry(sweep_l)
        else:
            with_retry(sweep_b, p[1:])
