"""Zero the non-rotary part of Pythia's key bias (invisible to softmax) and re-measure rho_K and quantized perplexity.

  python3 zero_bias.py EleutherAI/pythia-70m ... > results/zero_bias.jsonl
"""
import sys, torch, json
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import kvq
from kvq import KVConfig as C
from transformers import AutoTokenizer
import os
torch.set_num_threads(int(os.environ.get("THREADS", 2)))
QUICK = os.environ.get("QUICK") == "1"  # fp, naive and centred 4-bit only (large models)
for name in sys.argv[1:]:
    tok = AutoTokenizer.from_pretrained(name)
    ev = kvq.load_eval_tokens(tok, 32, 512); cal = kvq.load_calib_tokens(tok, 16, 512)
    for zero in (False, True):
        m = kvq.load_model(name, "main", getattr(torch, os.environ.get("DTYPE", "float32")))
        c = m.config; H = c.num_attention_heads; D = c.hidden_size // H; r = int(D * 0.25)
        if zero:
            with torch.no_grad():
                for L in m.gpt_neox.layers:
                    L.attention.query_key_value.bias.view(H, 3, D)[:, 1, r:] = 0
        kvq.calibrate_center(m, cal)
        st = kvq.collect_stats(m, ev)
        rho = sum(d["k_meanfrac"] for d in st.values()) / len(st)
        res = {cfg.name(): kvq.perplexity(m, ev, cfg) for cfg in ((C(), C("tok", 4), C("tok", 4, center_k=True)) if QUICK else (C(), C("tok", 4), C("tok", 4, center_k=True), C("tok", 2, center_k=True), C("ch", 4), C("ch", 2)))}
        fp = res["fp"]
        print(json.dumps({"model": name, "dtype": os.environ.get("DTYPE", "float32"), "zero_nonrot_kbias": zero, "rho_K": round(rho, 3), "fp": round(fp, 3), **{k: round(v / fp, 3) for k, v in res.items() if k != "fp"}}), flush=True)
        del m
