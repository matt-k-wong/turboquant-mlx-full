<div align="center">

# turboquant-mlx-full

**MLX implementation of TurboQuant covering both model weights and the KV cache.**

Designed to reduce memory footprint for 9B–32B models on 16 GB Apple Silicon Macs.

[![CI](https://github.com/matt-k-wong/turboquant-mlx-full/actions/workflows/ci.yml/badge.svg)](https://github.com/matt-k-wong/turboquant-mlx-full/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://python.org)
[![MLX](https://img.shields.io/badge/MLX-Apple%20Silicon-lightgrey.svg)](https://github.com/ml-explore/mlx)

</div>

---

## What is this?

**turboquant-mlx-full** brings [TurboQuant](https://arxiv.org/abs/2504.19874) to Apple
Silicon via [MLX](https://github.com/ml-explore/mlx), covering **both** model weights
and the KV cache. This is the first open-source project to implement both natively in MLX.

### Estimated memory footprint on 16 GB Apple Silicon

*(Measured M4 16 GB tok/s numbers for 9B and 14B are in the [Benchmarks](#benchmarks) section below; 27B/32B entries are theoretical weight + KV footprint estimates.)*

| Model | Standard 4-bit mlx | TurboQuant (4-bit W + 3-bit KV) |
|-------|-------------------|----------------------------------|
| Qwen2.5-14B | 9.5 GB + 0.8 GB KV | 8.2 GB + 0.3 GB KV = **8.5 GB** |
| Qwen2.5-27B | ~14 GB (marginal) | **11 GB + 0.4 GB KV = 11.4 GB ✓** |
| Qwen2.5-32B | ~18 GB (too large) | **13 GB + 0.5 GB KV = 13.5 GB ✓** |

---

## Quick start

### Option A: KV-cache only (zero offline work)

```bash
pip install -e ".[dev]"

python examples/qwen_chat.py \
    --model mlx-community/Qwen2.5-14B-Instruct-4bit \
    --kv-bits 3
```

### Option B: Full mode (weights + KV — enables 32B on 16 GB)

```bash
# Step 1: quantise weights offline (~5-10 min)
bash scripts/quantize_qwen.sh \
    mlx-community/Qwen2.5-14B-Instruct-4bit \
    ~/tq_models/Qwen2.5-14B-tq4bit

# Step 2: chat
python examples/qwen_chat.py \
    --model ~/tq_models/Qwen2.5-14B-tq4bit \
    --tq-weights --kv-bits 3
```

### Option C: Python API

```python
from mlx_lm import load
from turboquant_mlx_full import make_turboquant_cache, tq_generate, print_memory_usage

model, tokenizer = load("mlx-community/Qwen2.5-14B-Instruct-4bit")
cache    = make_turboquant_cache(model, kv_bits=3)
response = tq_generate(model, tokenizer, "Explain GQA attention.", cache=cache)
print(response)
print_memory_usage()
```

---

## Installation

```bash
git clone https://github.com/matt-k-wong/turboquant-mlx-full
cd turboquant-mlx-full
pip install -e ".[dev]"

# Verify:
python scripts/benchmark.py --quick
pytest
```

---

## Algorithm

TurboQuant achieves better quality than plain group-quantisation by:

1. **Row normalisation** — separates per-row scale from direction.
2. **Randomised Hadamard rotation** — applies `R = D·H` (random ±1 diagonal ×
   normalised Walsh-Hadamard). `O(n log n)`. Orthonormal. Exactly invertible.
   Spreads kurtosis so the distribution becomes approximately Gaussian.
3. **Lloyd-Max scalar quantisation** — assigns each element to the optimal
   centroid for N(0,1). 3-5 dB better SNR than uniform quantisation.
4. **Bit-packing** — 4-bit: 2 codes/byte. 3-bit: 8 codes/3 bytes.

---

## Benchmarks

```bash
python scripts/benchmark.py --quick
```

| Test | Expected result |
|------|----------------|
| 4-bit weight SNR (Gaussian Lloyd-Max) | ~20.2 dB (measured: 20.27 dB) |
| 3-bit KV cache SNR (Gaussian Lloyd-Max) | ~14.6 dB (measured: 14.71 dB) |
| Hadamard kurtosis reduction | 3.0 → 0.2 |
| 14B generation (TQ KV) | ~10.8 tok/s (M4 16GB) |
| 9B Qwen3.5 generation (TQ KV) | ~15.4 tok/s (M4 16GB) |
| Memory saving vs mlx 4-bit | ~1-4 GB depending on model |

### Perplexity evaluation

Measure sliding-window perplexity on WikiText-2 (requires `pip install datasets`) or any local `.txt` corpus, comparing standard MLX against TurboQuant KV cache and/or weights and exporting structured JSON + Markdown summaries:

```bash
# Standard MLX vs. TurboQuant 3-bit KV cache on WikiText-2 test
python scripts/eval_perplexity.py \
    --model mlx-community/Qwen2.5-14B-Instruct-4bit \
    --kv-bits 3 \
    --window-size 1024 --stride 512 \
    --output-json results/ppl_qwen14b.json \
    --output-md results/ppl_qwen14b.md

# Standard MLX vs. offline-quantised TurboQuant weights + 3-bit KV on a local corpus
python scripts/eval_perplexity.py \
    --model mlx-community/Qwen2.5-14B-Instruct-4bit \
    --tq-model ~/tq_models/Qwen2.5-14B-tq4bit \
    --kv-bits 3 \
    --dataset path/to/corpus.txt
```

Measured on Apple M4 (`mlx-community/Qwen2.5-1.5B-Instruct-4bit`, sliding-window `512` / stride `256`, `2,047` scored tokens on a local technical markdown corpus):

| Configuration | Perplexity | Δ PPL vs Baseline | Mean NLL (nats) | Bits/Token | Peak Mem (GB) |
|---|---:|---:|---:|---:|---:|
| Standard MLX (baseline) | 17.4496 | — | 2.8593 | 4.1251 | 1.60 |
| TurboQuant (TQ 4-bit KV) | 18.0189 | +0.5693 (+3.26%) | 2.8914 | 4.1714 | 1.51 |
| TurboQuant (TQ 3-bit KV) | 18.8354 | +1.3858 (+7.94%) | 2.9357 | 4.2354 | 1.51 |

---

## Supported models

| Model | Status |
|-------|--------|
| Qwen2.5-7B/14B/32B-Instruct | ✓ Tested |
| Qwen2.5-27B-Instruct | ✓ Expected (same arch) |
| Qwen2.5-Coder-* | ✓ Expected |
| Qwen3-* | ✓ Tested |
| LLaMA 3.x / Mistral | ⚠ Untested |

---

## Roadmap

- [ ] Fused Metal kernel for 4-bit dequant + GEMV (~+30% decode speed)
- [x] Per-channel key centering in `TurboQuantKVCache` (eliminates Layer-0 static `k_proj.bias` perplexity blowup on Qwen2.5)
- [ ] 1-bit QJL inner-product residual for further 3-bit KV perplexity reduction
- [ ] 2-bit weights with 2+2 residual mode
- [ ] Persistent disk-backed KV cache for very long contexts
- [x] Sliding-window perplexity evaluation harness (`scripts/eval_perplexity.py` for WikiText-2 / local `.txt` corpora)

---

## References

- Zandieh et al., ["TurboQuant: Online Vector Quantization with Near-optimal Distortion Rate"](https://arxiv.org/abs/2504.19874), 2025
- [arozanov/turboquant-mlx](https://github.com/arozanov/turboquant-mlx) — KV cache reference
- [cksac/turboquant-model](https://github.com/cksac/turboquant-model) — weight algorithm reference
- [ml-explore/mlx](https://github.com/ml-explore/mlx) and [mlx-lm](https://github.com/ml-explore/mlx-lm)

---

## License

MIT. See [LICENSE](LICENSE).
