# Bayaan (Urdu-English LLM Family)

**Open Bilingual Urdu-English (`4B` & `3B`) Language Models Built for Canonical Nastaliq Fluency, Classical Literature, and Fast Local Inference.**

- **Training Corpus:** [`Asadbuilds/GanjinaUrdu`](https://huggingface.co/datasets/Asadbuilds/GanjinaUrdu) (`v2.5.0`: `1,672,598` canonical documents, `894.5M` words, `24,649` classical literature docs, `250,000` gold docs)
- **Bayaan-4B (Flagship, Qwen3-4B-Instruct-2507):** [`Asadbuilds/Bayaan-4B`](https://huggingface.co/Asadbuilds/Bayaan-4B) | [`Asadbuilds/Bayaan-4B-GGUF`](https://huggingface.co/Asadbuilds/Bayaan-4B-GGUF) (`IQ4_XS`, `Q4_K_M`, `Q5_K_M`, `Q8_0` + Ollama `Modelfile`)
- **Bayaan-3B (Lightweight, Qwen2.5-3B):** [`Asadbuilds/Bayaan-3B`](https://huggingface.co/Asadbuilds/Bayaan-3B) | [`Asadbuilds/Bayaan-3B-GGUF`](https://huggingface.co/Asadbuilds/Bayaan-3B-GGUF) (`IQ4_XS`, `Q4_K_M`, `Q5_K_M`, `Q8_0` + Ollama `Modelfile`)

---

## Why Bayaan-3B Is Different

1. **Embedding Warmup + Weight-Tied rsLoRA Pretraining:** Runs a dedicated embedding-only warmup phase before rank-stabilized LoRA (`use_rslora=True`, `ensure_weight_tying=True`) continued pretraining (~82M tokens across Stage 1A CPT and Stage 1B annealing) so Urdu fluency improves without logit instability or English forgetting.
2. **WSD Classical Literature Annealing:** Ends pretraining with a focused cosine-decay annealing phase over `24,649` Tier 1 classical Urdu literature documents (`99.93%` script purity) and `250,000` gold-tier documents.
3. **Anti-Loop & Script-Purity Guardrails:** Enforces explicit `<|endoftext|>` document boundaries, NEFTune SFT (`alpha=5.0`), single-pass Script-Purity ORPO alignment, and anti-loop decoding defaults (`repetition_penalty=1.15`, dual stop tokens) verified by a 25-prompt generation stress suite.
4. **Urdu-Calibrated `imatrix` GGUF:** Computes an importance matrix on Nastaliq Urdu + English calibration text (100 chunks) before quantization so `IQ4_XS` (`1.65 GB`), `Q4_K_M`, `Q5_K_M`, and `Q8_0` run cleanly in Ollama and LM Studio.

---

## Verified Benchmarks

### Bayaan-4B (`Qwen/Qwen3-4B-Instruct-2507` Base)

| Metric | Qwen3-4B-Instruct-2507 | Bayaan-4B | Change |
|---|---:|---:|---:|
| Urdu Perplexity (100 docs) | 74.02 | 45.72 | -38.23% |
| Bits per Byte (BPB) | 2.6310 | 2.3365 | -11.19% |
| 25-Prompt Stress Suite Pass Rate | 36.0% (9/25) | 76.0% (19/25) | 2.1x |
| Clean EOS Stop Rate | 36.0% | 80.0% | 2.2x |
| Loop Rate | 0.0% | 0.0% | Clean |
| Broken UTF-8 Count | 0 | 0 | Clean |
| Mean Urdu Script Purity | 0.9913 | 0.9948 | +0.0035 |
| Belebele Urdu (200q) | 38.0% | 36.5% | -1.5% |

### Bayaan-3B (`Qwen/Qwen2.5-3B` Base)

| Metric | Qwen2.5-3B-Instruct | Bayaan-3B | Change |
|---|---:|---:|---:|
| Urdu Perplexity (100 docs) | 71.49 | 43.42 | -39.27% |
| Bits per Byte (BPB) | 2.6097 | 2.3049 | -11.68% |
| Belebele Urdu (200q) | 32.5% | 35.0% | +2.5% |
| 25-Prompt Stress Suite Pass Rate | 16.0% (4/25) | 32.0% (8/25) | 2.0x |
| Clean EOS Stop Rate | 20.0% | 40.0% | 2.0x |
| Broken UTF-8 Count | 0 | 0 | Clean |
| Mean Urdu Script Purity | 0.9466 | 0.9392 | -0.0074 |
| Loop Rate | 0.0% | 20.0% | Use `repetition_penalty=1.15` |

---

## Repository Layout

```text
Bayaan/
├── .gitignore
├── LICENSE
├── README.md
├── colab/
│   ├── bayaan-3b-guide.md
│   └── bayaan-4b-guide.md
├── docs/
│   ├── architecture-and-uniqueness-plan.md
│   ├── performance-and-safety-plan.md
│   └── test-plan.md
├── space/
│   └── app.py
├── src/
│   ├── normalizer.py
│   ├── guardrails.py
│   ├── vocabexpand.py
│   ├── datasetbuilder.py
│   ├── pretrain.py
│   ├── instruct.py
│   ├── evaluate.py
│   └── exportgguf.py
└── tests/
    └── tests.py
```

---

## Quick Start

Run the local test suite:

```bash
python3 -B -m unittest discover -s tests -v
```

Run the Colab Pro training pipeline following [bayaan-4b-guide.md](colab/bayaan-4b-guide.md) (flagship) or [bayaan-3b-guide.md](colab/bayaan-3b-guide.md).

---

## Licensing

Apache License 2.0 (see [LICENSE](LICENSE)).
