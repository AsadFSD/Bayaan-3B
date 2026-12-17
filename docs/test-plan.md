# Bayaan-3B Test Plan

## 1. Automated Local Unit Tests (`tests/tests.py`, 12 Tests)
Run with `python3 -B -m unittest discover -s tests -v`:
1. `test_select_new_urdu_tokens_filters_noise_and_duplicates`: verifies Latin, short, control, and existing tokens are excluded during vocab expansion.
2. `test_norm_matched_mean_prevents_embedding_norm_spike`: verifies output vector norm matches target L2 norm.
3. `test_roundtrip_token_verifier_catches_corruption`: verifies `verify_roundtrip_tokens` passes lossless encode/decode and flags corrupted round-trips.
4. `test_loop_detector_catches_ngram_and_line_loops`: verifies `compute_ngram_repeat_ratio` and `compute_line_repeat_ratio` catch repeated phrases and lines.
5. `test_generation_health_flags_utf8_eos_and_script_drift`: verifies `\ufffd`, runaway max-token stops, and low Nastaliq purity are flagged.
6. `test_generation_suite_aggregation_metrics`: verifies batch pass rate, EOS rate, loop rate, and purity aggregation.
7. `test_orpo_corruption_and_script_repair_pairs`: verifies Arabic-codepoint degradation and ChatML script-repair formatting.
8. `test_weighted_interleave_preserves_ratios`: verifies exact CPT/anneal/SFT sampling ratios.
9. `test_gpu_profile_selection_a100_l4_t4`: verifies A100 (`40GB`), L4 (`22.5GB`), and T4 (`15GB`) config selection.
10. `test_format_model_comparison_metrics`: verifies PPL and BPB reduction percentages.
11. `test_ollama_modelfile_includes_anti_loop_and_stops`: verifies ChatML template and `<|im_end|>` stop parameters.
12. `test_normalizer_bundled_standalone_works`: verifies bundled `src/normalizer.py` works with zero external repo dependencies.

## 2. Colab Pre-Training & Post-Stage Verification Gates
- **Gate 0 (After `vocabexpand.py`):** 100% round-trip pass, zero `NaN`/`Inf` in `embed_tokens`/`lm_head`, and measured Urdu fertility drop (`tokens_per_word`).
- **Gate 1 (After Stage 1A + 1B):** Held-out `heritage` and `knowledge` PPL lower than stock `Qwen/Qwen2.5-3B`.
- **Gate 2 (After Stage 2 + Stage 3 ORPO + Merge):** Full `evaluate.py` run on 25 stress prompts + 100 held-out Ganjina docs + 200 `facebook/belebele` (`urd_Arab`) questions.
- **Gate 3 (After `exportgguf.py`):** Smoke test `Q4_K_M` GGUF generation in `llama-cli` / Ollama to verify zero loops and clean Urdu output.
