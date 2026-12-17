# Bayaan-3B Architecture and Uniqueness Plan

## 1. Core Problem with Existing 3B Urdu Models
Stock multilingual `3B` models (`Qwen2.5-3B`, `Llama-3.2-3B`) tokenize Nastaliq Urdu at `~3.1` tokens per word, mix Arabic (`U+0643`, `U+064A`, `U+0647`) and Urdu codepoints, and sound like literal English translations. Community LoRA fine-tunes rarely fix tokenization efficiency, rarely include classical literature annealing, and often skip quantization calibration.

## 2. Five Differentiating Techniques

1. **Surgical `+8k` Nastaliq Vocabulary Expansion (`src/vocabexpand.py`)**
   - Extracts up to `8,000` pure Nastaliq Urdu subwords from `Asadbuilds/GanjinaUrdu/tokenizer/` that are absent from `Qwen/Qwen2.5-3B`.
   - Keeps all `151,665` original English/code/STEM tokens untouched.
   - Initializes each added token's `embed_tokens` and `lm_head` row using the **norm-matched mean** of its constituent `Qwen2.5` subwords (`compute_norm_matched_mean`), preventing initial logit spikes.
   - Expected effect: cuts Urdu tokens/word from `~3.1` toward `~1.6` to `1.9` (`~1.6x to 1.9x` faster Urdu generation and longer effective context) without degrading English.

2. **Two-Phase Embedding Warmup + DoRA + rsLoRA (`src/pretrain.py`)**
   - Phase 1 (`150` steps): freezes transformer blocks and trains only `embed_tokens` + `lm_head` so new Urdu subword vectors align smoothly before full adaptation.
   - Phase 2: runs `DoRA` (`use_dora=True`) + `rsLoRA` (`use_rslora=True`, `r=64`, `alpha=128`) across all attention and MLP projections.

3. **WSD Schedule with Tier 1 Heritage Annealing (`src/pretrain.py`)**
   - Stage 1A (Stable Phase): constant LR (`1e-4`) on `70%` Ganjina `gold` + `15%` `knowledge` + `15%` English STEM replay (`HuggingFaceFW/fineweb-edu`).
   - Stage 1B (Decay / Annealing Phase): cosine LR decay (`3e-5` -> `0`) over `75%` Ganjina `heritage` (`24,649` Wikisource, pre-1950 PD books, poetry, idioms at `99.93%` purity) + `20%` `knowledge` + `5%` English replay.

4. **NEFTune SFT + Single-Pass Script-Purity ORPO (`src/instruct.py`)**
   - Stage 2: multi-task ChatML SFT with `neftune_noise_alpha=5.0` combining native Urdu `CohereLabs/aya_dataset`, English retention, Ganjina Q&A/literature tasks, and `normalizer.py` script-repair pairs.
   - Stage 3: single-pass `ORPO` (`beta=0.1`) pairing canonical Nastaliq answers (`chosen`) against Arabic-codepoint-mixed and repetitive answers (`rejected`).

5. **Urdu-Calibrated `imatrix` GGUF Quantization (`src/exportgguf.py`)**
   - Computes `imatrix.dat` on a 50/50 Nastaliq Urdu + English calibration file (`imatrix-calibration.txt`) before quantizing to `IQ4_XS`, `Q4_K_M`, `Q5_K_M`, and `Q8_0`, preserving Urdu quality at `~1.7 to 1.9 GB` for Ollama and LM Studio.
