# Bayaan-3B Performance, Anti-Loop, and Safety Plan

Vocabulary expansion and domain pretraining can introduce repetition loops, runaway EOS failures, or UTF-8 corruption if done carelessly. Every stage enforces explicit safeguards.

## 1. Training-Time Anti-Loop & Stability Controls
1. **Norm-Matched Mean Initialization (`vocabexpand.py` & `guardrails.py`):**
   - Naive random initialization or unscaled sums inflate embedding norms and trigger immediate logit collapse/loops. Every new token embedding is scaled to the mean L2 norm of existing embeddings.
2. **Round-Trip Tokenization Gate (`verify_roundtrip_tokens`):**
   - Before Stage 1A begins, `vocabexpand.py` asserts lossless `decode(encode(t)) == t` across Urdu prose, poetry with *aerab*, ZWNJ joins, digits, and English/code strings, plus zero `NaN`/`Inf` weights.
3. **150-Step Embedding Warmup (`pretrain.py`):**
   - Aligns new token embeddings and `lm_head` rows before updating transformer attention weights.
4. **Explicit Document & Turn Boundaries (`datasetbuilder.py`):**
   - Every Stage 1A/1B packed sequence terminates with `<|endoftext|>`.
   - Every Stage 2 SFT example uses ChatML `<|im_start|>...<|im_end|>` termination so the model learns clean stopping behavior.

## 2. Inference-Time Anti-Loop Defaults
Baked into `generation_config.json` (`instruct.py`), Ollama `Modelfile` (`exportgguf.py`), and `space/app.py`:
- `repetition_penalty = 1.10`
- `temperature = 0.6`
- `top_p = 0.9`
- Dual stop tokens: `<|im_end|>` and `<|endoftext|>`

## 3. Quantitative Release Gates (`src/guardrails.py` & `src/evaluate.py`)
`Bayaan-3B` must pass all thresholds on the 25-prompt stress suite and held-out evals before publishing:
- **4-Gram Repeat Ratio:** `< 0.08` per generation (`0` phrase loops)
- **Line Repeat Ratio:** `< 0.15` per generation
- **Clean EOS Stop Rate:** `>= 95%` (must not hit `max_new_tokens` endlessly)
- **Broken UTF-8 (`\ufffd`):** `0` occurrences across all outputs
- **Mean Nastaliq Output Purity:** `>= 0.98` on Urdu prompts
- **English / Code Retention:** English & Python prompts must remain fluent and syntactically valid
- **Quantization Drift (`imatrix` Q4_K_M vs bf16):** Perplexity drift `<= 3%`
