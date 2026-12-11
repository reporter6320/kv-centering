# Most of the Key Cache Is a Constant

**Exact key centering makes per-token KV-cache quantization work.**
Saumya Roy, KTH Royal Institute of Technology. Preprint, December 2026.

📄 **Paper:** [`paper/main.pdf`](paper/main.pdf) · LaTeX source in [`paper/`](paper/)

## Summary

In trained Pythia models, most of the energy of the cached keys (80–96% averaged over layers)
is a single constant vector per attention head: the per-channel mean of the keys. Softmax
attention ignores it (`q·(k − c)` shifts every logit of a query by the same amount), but a
per-token quantizer spends its whole range on it.

- The **key offset share** ρ_K predicts when per-token key quantization fails, across model
  sizes, training checkpoints and model families; the usual max/median outlier ratio does not.
- Over Pythia's training checkpoints ρ_K grows from ~0.2 to >0.95, and 4-bit per-token keys
  break only late in training.
- Centering recovers about ½·log₂(1/(1−ρ_K)) bits of precision, which matches per-layer measurements.
- Subtracting a calibrated key mean is exact and free. Smoothing and Hadamard rotation *hurt* on
  uncentered keys and help after centering.
- A roofline model (A100/H100 datasheet numbers) shows the KV cache dominates decode traffic at long context.

## Reproduce

Runs on a 4-core CPU with 16 GB RAM (about six hours for everything).

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install transformers datasets matplotlib
cd src
python3 sweep.py        # all perplexity runs -> results/*.jsonl (resumable)
python3 bits.py         # per-layer bits-recovered test -> results/bits.jsonl
python3 roofline.py     # analytical cost model -> results/roofline.json
python3 teaser.py       # Figure 1
python3 analyze.py      # all other figures, tables and quoted numbers
cd ../paper && latexmk -pdf main.tex
```

## Layout

| Path | Contents |
|---|---|
| `src/kvq.py` | Simulated KV-cache quantization hook (per-token / per-channel), centering, smoothing, rotation, statistics |
| `src/sweep.py` | Experiment driver: scale sweep (A), training dynamics (B), other families (C) |
| `src/bits.py` | Test of the ½·log₂(1/(1−ρ)) model |
| `src/roofline.py` | Decode roofline model |
| `src/analyze.py`, `src/teaser.py` | Figures, LaTeX tables and macros |
| `results/` | Raw results (JSONL) and logs |
| `figures/` | PDF/PNG figures |
| `paper/` | LaTeX source and compiled PDF |

## License

Code: MIT. Paper and figures: CC BY 4.0.
