# Bayaan-3B

**An Open Bilingual Urdu-English (`3B`) Language Model Built for Canonical Nastaliq Fluency, Classical Literature, and Fast Local Inference.**

- **Training Corpus:** `https://huggingface.co/datasets/Asadbuilds/GanjinaUrdu` (`v2.5.0`: `1,672,598` canonical documents, `894.5M` words, `24,649` classical literature docs, `250,000` gold docs)
- **Base Architecture:** `Qwen/Qwen2.5-3B` (`Apache-2.0`)
- **Target Releases:** `Asadbuilds/Bayaan-3B` (merged `bf16` weights) and `Asadbuilds/Bayaan-3B-GGUF` (`IQ4_XS`, `Q4_K_M`, `Q5_K_M`, `Q8_0` + Ollama `Modelfile`)

---

## Why Bayaan-3B Is Different

1. **Surgical `+8k` Nastaliq Vocabulary Expansion:** Adds up to `8,000` pure Nastaliq Urdu subwords from `Asadbuilds/GanjinaUrdu/tokenizer/` using norm-matched subword mean-initialization and a dedicated embedding-only warmup phase so generation is faster without logit instability or English forgetting.
2. **DoRA + rsLoRA + WSD Heritage Annealing:** Combines weight-decomposed LoRA (`use_dora=True`), rank-stabilized scaling (`use_rslora=True`), and Warmup-Stable-Decay training ending in a focused decay phase over `24,649` Tier 1 classical Urdu literature documents (`99.93%` script purity).
3. **Anti-Loop & Script-Purity Guardrails:** Enforces explicit `<|endoftext|>` document boundaries, NEFTune SFT (`alpha=5.0`), single-pass Script-Purity ORPO, and anti-loop decoding defaults (`repetition_penalty=1.10`, dual stop tokens) verified by a 25-prompt generation stress suite.
4. **Urdu-Calibrated `imatrix` GGUF:** Computes an importance matrix on Nastaliq Urdu + English calibration text before 4-bit quantization so `Q4_K_M` (`~1.9 GB`) runs cleanly in Ollama and LM Studio.

---

## Repository Layout

```text
Bayaan/
├── .gitignore
├── LICENSE
├── README.md
├── colab/
│   └── bayaan-3b-guide.md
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

Run the Colab Pro training pipeline following [bayaan-3b-guide.md](colab/bayaan-3b-guide.md).

---

## Licensing

Apache License 2.0 (see [LICENSE](LICENSE)).
