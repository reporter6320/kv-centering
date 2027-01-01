# The Key Cache Learns a Constant

**How the key offset grows during training, and what it costs per-token KV-cache quantization.**
Saumya Roy, KTH Royal Institute of Technology. Preprint, December 2026.

📄 **Paper:** [`paper/main.pdf`](paper/main.pdf) · LaTeX source in [`paper/`](paper/)

**Prior work.** Subtracting a shared key mean before quantizing is not new: SageAttention (ICLR 2025)
subtracts it after RoPE, NSNQuant (NeurIPS 2025) per 64-token chunk, and
[CarrierKV](https://arxiv.org/abs/2611.26857) (Nov 2026) and [PRO-KV](https://arxiv.org/abs/2612.19709)
(Dec 2026) independently subtract one mean per head *before* RoPE and add its rotated contribution back.
[FlagRot](https://arxiv.org/abs/2611.03992) (Nov 2026) centres per-token keys with a calibrated post-RoPE
mean, and FlagRot and [Local Affine Quantization](https://arxiv.org/abs/2612.03029) (Dec 2026) already compare
centred per-token keys with per-channel keys (per-channel wins at 2 bits); [Song et al.](https://arxiv.org/abs/2612.38796)
(Dec 2026) tie the same offset to FP8 key failures. The "position-aware centering" below is the pre-RoPE
correction. This repository's contribution is the training-dynamics analysis and the per-channel comparison
with a fitted pre-RoPE mean.

## Summary

In trained Pythia models, most of the energy of the cached keys (79–96% averaged over layers, in five
of six sizes from 70M to 2.8B) is a single constant vector per attention head: the per-channel mean of the keys.
Softmax attention ignores it (`q·(k − c)` shifts every logit of a query by the same amount), but a
per-token quantizer spends its whole range on it.

- The **key offset share** ρ_K predicts per-token key-quantization damage across 6 Pythia sizes,
  49 training checkpoints, SmolLM2, Qwen2.5 and 20 OLMo checkpoints (Spearman 0.92 over 72 points). Pythia-1B, the only size with a small
  offset (ρ_K = 0.49), is also the only Pythia size whose keys quantize well per token.
- Over Pythia's training ρ_K grows to 0.80–0.96 (in Pythia-1B it levels off near 0.5), and 4-bit per-token keys break only late in
  training (up to 17× the fp16 perplexity); the usual max/median outlier ratio falls meanwhile.
- In OLMo-1B and OLMo-2-1B (public checkpoints up to 3–4T tokens), ρ_K instead levels off at 0.37–0.43 and
  4-bit per-token keys stay within 1.4% of fp16 throughout: a large offset is not universal. 2-bit damage
  still grows late in training with ρ_K flat.
- **Architecture survey (10 models, 0.5–3B): the limit of ρ_K.** All have ρ_K 0.50–0.67, yet naive 4-bit damage
  spans 1.02× to 608×. It follows architecture: Qwen2.5 (QKV bias, full RoPE) and Qwen3 (QK-norm) break; Phi-1.5/2,
  StableLM-2 (bias, partial RoPE), SmolLM2-1.7B and TinyLlama don't. Within the survey ρ_K barely ranks the damage
  (Spearman 0.33) and the max/median ratio ranks it well (0.92); pooled over 81 points ρ_K still gives 0.89.
  Per-channel 4-bit keys stay within 1% of fp16 on all ten; centred 2-bit per-token keys break Qwen3 (586–1147×).
- **Where the offset comes from.** Before RoPE the key mean is W_K·E[x] + b_K. Early in Pythia training it is all
  input mean (concentrated in a few massive residual dimensions); later, in the three smallest sizes, a learned key bias takes
  over (95% of the mean in Pythia-70M, 64% in 410M; only 14% in 2.8B, where the input mean still dominates). That bias sits almost entirely (99.7–99.9% of its energy) in the 75% of channels
  RoPE does not rotate, where the softmax cancels it and its exact gradient is zero; Adam still moves it by 28–42% of
  the largest distance it can move any coordinate. Zeroing the non-rotary key bias leaves the model unchanged and cuts
  naive 4-bit per-token damage 1.8–3.2× on Pythia-70M/160M/410M with no data; on 2.8B only 1.48× → 1.34× (`src/zero_bias.py`).
- Centering recovers about ½·log₂(1/(1−ρ_K)) bits (PRO-KV's 1/(1−ρ) error reduction in bit units); measured on 168 layers, r = 0.88.
- Subtracting a calibrated key mean is exact and free. On high-offset Pythia models, smoothing and
  Hadamard rotation *hurt* uncentered keys; after centering they help. With center + smooth + rotate,
  4-bit per-token keys are within ~1% of per-channel perplexity on Pythia-1.4B/2.8B, Qwen2.5-0.5B and SmolLM2
  (about 2% at 2048-token context).
- **Position-aware (pre-RoPE) centering**, the correction of CarrierKV and PRO-KV. RoPE rotates part of the offset, so subtract it as an exact function of
  position (`R_t·μ̃`, added back after dequantization; nothing stored per token). Better than constant
  centering in all 54 matched settings (9 models × 512/2048 tokens × 4/3/2 bits). 4-bit per-token keys come
  within 0.7% of per-channel on Pythia-1B/1.4B/2.8B at both lengths; on Qwen2.5 it cuts the 4-bit gap from
  21.8 to 16.4 perplexity (per-channel 16.1). At 2 bits, per-token keys beat per-channel in only 7 of
  18 model/context settings (3 of 9 models at 2048 tokens; both lengths only for Pythia-1B and SmolLM2-135M);
  per-channel wins the rest, including all Qwen2.5, Pythia-160M/410M and Pythia-2.8B settings.
- **Downstream (LAMBADA, all 5153 passages, paired McNemar tests).** Naive 4-bit per-token keys: Pythia-410M
  51.6% → 4.5%, Qwen2.5 52.5% → 9.5%, Pythia-2.8B 63.8% → 39.1%. Centred 4-bit per-token keys stay within 1.3
  points of fp16 on five of six models; position-aware keys are indistinguishable from per-channel on Pythia-1B/1.4B/2.8B
  and Qwen2.5 but 1–2 points behind on SmolLM2-360M and Pythia-410M. At 2 bits position-aware centering beats
  constant centering on all six models (+2.5 to +17.6 points) and beats per-channel on Pythia-1B and SmolLM2-360M;
  per-channel stays ahead on Pythia-410M/2.8B and Qwen2.5.
- **Up to 8192 tokens (SmolLM2, Qwen2.5).** With constant centering, 2-bit per-token keys degrade steadily with
  context (8× fp16 perplexity on SmolLM2, 23× on Qwen2.5 at 8192). Position-aware centering stays flat on
  SmolLM2-360M and matches per-channel there at every length; at 4 bits it is within 0.2–1.2% of per-channel at 8192.
- A roofline model (A100/H100 datasheet numbers): at 32k context the KV cache is 95% of decode traffic,
  and a 4-bit cache roughly triples throughput.

- The calibrated mean is robust: computing it on Python code instead of Wikipedia, or from a single 512-token window, barely changes results.

Limitations: models up to 2.8B, WikiText-2 perplexity (512 and 2048 tokens) plus LAMBADA (5153 passages), simulated quantization, analytical cost model.

## Reproduce

Runs on a 4-core CPU with 16 GB RAM (about forty hours for everything).

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install transformers datasets matplotlib
cd src
python3 sweep.py        # all perplexity runs -> results/*.jsonl (resumable)
python3 sweep.py D E    # Pythia-1B training run, Pythia-2.8B
python3 bits.py         # per-layer bits-recovered test -> results/bits.jsonl
python3 calib.py        # calibration-data robustness -> results/calib.jsonl
python3 ctx.py && python3 ctx_recal.py   # 2048-token context -> results/F_ppl.jsonl
python3 pctr.py                          # position-aware (RoPE-aware) centering -> results/G_ppl.jsonl
LONG=1 SEQS=4096,8192 python3 pctr.py HuggingFaceTB/SmolLM2-135M HuggingFaceTB/SmolLM2-360M Qwen/Qwen2.5-0.5B   # 4k/8k context
python3 lambada.py                       # LAMBADA, first 1000 passages -> results/H_lambada.jsonl
SHARD=1000:5153 LAMBADA_OUT=H_lambada_shard_x.jsonl python3 lambada.py <model>   # remaining passages
python3 merge_lambada.py                 # -> results/H_lambada_full.jsonl (all 5153)
python3 roofline.py     # analytical cost model -> results/roofline.json
python3 teaser.py       # Figure 1
python3 analyze.py      # all other figures, tables and quoted numbers
cd ../paper && latexmk -pdf main.tex
```

## Layout

| Path | Contents |
|---|---|
| `src/kvq.py` | Simulated KV-cache quantization hook (per-token / per-channel), centering, smoothing, rotation, statistics |
| `src/sweep.py` | Experiment driver: scale sweep (A), training dynamics (B), other families (C), OLMo checkpoints (O1, O2) |
| `src/mechanism.py` | Key-mean decomposition (bias vs input mean), massive dimensions, sink alignment |
| `src/bias_location.py`, `src/grad_sign.py`, `src/bias_drift.py` | Where the key bias sits (rotary or not), its gradient direction, a toy drift run |
| `src/zero_bias.py` | Zero the non-rotary key bias and re-run the quantization configs |
| `src/bits.py` | Test of the ½·log₂(1/(1−ρ)) model |
| `src/roofline.py` | Decode roofline model |
| `src/analyze.py`, `src/teaser.py` | Figures, LaTeX tables and macros |
| `results/` | Raw results (JSONL) and logs |
| `figures/` | PDF/PNG figures |
| `paper/` | LaTeX source and compiled PDF |

## License

Code: MIT. Paper and figures: CC BY 4.0.
