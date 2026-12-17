from __future__ import annotations

import math
from pathlib import Path
import sys
import unittest

TESTS_DIR = Path(__file__).resolve().parent
ROOT_DIR = TESTS_DIR.parent
SRC_DIR = ROOT_DIR / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from datasetbuilder import (
    build_orpo_pair,
    build_script_repair_example,
    corrupt_urdu_for_preference,
    interleave_weighted,
)
from evaluate import format_model_comparison
from exportgguf import build_ollama_modelfile
from guardrails import (
    check_generation_health,
    compute_line_repeat_ratio,
    compute_ngram_repeat_ratio,
    compute_norm_matched_mean,
    evaluate_generation_suite,
    verify_roundtrip_tokens,
)
from normalizer import STANDARD_VERSION, normalize_urdu_text
from pretrain import select_gpu_training_profile
from vocabexpand import select_new_urdu_tokens


class TestBayaan3BSuite(unittest.TestCase):
    def test_select_new_urdu_tokens_filters_noise_and_duplicates(self) -> None:
        candidates = [
            "پاکستان",
            "hello",
            "ا",
            "پاک\ufffd",
            "اردو",
            "پاکستان",
            "خوشگوار",
        ]
        existing = {"اردو"}
        selected = select_new_urdu_tokens(candidates, existing, max_new_tokens=5)
        self.assertEqual(selected, ["پاکستان", "خوشگوار"])

    def test_norm_matched_mean_prevents_embedding_norm_spike(self) -> None:
        vecs = [[3.0, 0.0, 0.0], [1.0, 2.0, 2.0]]
        matched = compute_norm_matched_mean(vecs, target_norm=0.75)
        norm = math.sqrt(sum(v * v for v in matched))
        self.assertAlmostEqual(norm, 0.75, places=5)

    def test_roundtrip_token_verifier_catches_corruption(self) -> None:
        texts = ["اردو ادب", "پاکستان زندہ باد"]
        ok = verify_roundtrip_tokens(
            lambda t: [ord(ch) for ch in t],
            lambda ids: "".join(chr(i) for i in ids),
            texts,
        )
        self.assertTrue(ok["all_passed"])
        self.assertEqual(ok["failed"], 0)

        bad = verify_roundtrip_tokens(
            lambda t: [ord(ch) for ch in t],
            lambda ids: "".join(chr(i) for i in ids[:-1]),
            texts,
        )
        self.assertFalse(bad["all_passed"])
        self.assertEqual(bad["failed"], 2)

    def test_loop_detector_catches_ngram_and_line_loops(self) -> None:
        loop_phrase = " ".join(["یہ اردو جملہ بار بار"] * 6)
        self.assertGreater(compute_ngram_repeat_ratio(loop_phrase, n=4), 0.50)

        loop_lines = "\n".join(["ایک ہی سطر بار بار دہرائی جا رہی ہے۔"] * 5)
        self.assertGreater(compute_line_repeat_ratio(loop_lines), 0.50)

        clean = "اردو زبان برصغیر کی ایک اہم ادبی زبان ہے۔ اس میں شاعری اور نثر کا عظیم ذخیرہ موجود ہے۔"
        self.assertEqual(compute_ngram_repeat_ratio(clean, n=4), 0.0)
        self.assertEqual(compute_line_repeat_ratio(clean), 0.0)

    def test_generation_health_flags_utf8_eos_and_script_drift(self) -> None:
        broken = check_generation_health("اردو \ufffd خراب", expect_urdu=True, hit_max_tokens=True)
        self.assertFalse(broken["passed"])
        self.assertIn("broken_utf8", broken["flags"])
        self.assertIn("runaway_max_tokens", broken["flags"])

        english_drift = check_generation_health(
            "I cannot write this in Urdu right now.",
            expect_urdu=True,
            hit_max_tokens=False,
        )
        self.assertFalse(english_drift["passed"])
        self.assertTrue(any(f.startswith("low_nastaliq_purity") for f in english_drift["flags"]))

        good = check_generation_health(
            "اردو ادب کی تاریخ بہت قدیم ہے اور اس میں کئی نامور شعرا شامل ہیں۔",
            expect_urdu=True,
            hit_max_tokens=False,
        )
        self.assertTrue(good["passed"])

    def test_generation_suite_aggregation_metrics(self) -> None:
        samples = [
            {
                "text": "اردو زبان کی تاریخ بہت قدیم ہے اور اس میں کئی نامور شعرا شامل ہیں۔",
                "expect_urdu": True,
                "hit_max_tokens": False,
            },
            {
                "text": "Open-weight 3B models run efficiently on offline laptops.",
                "expect_urdu": False,
                "hit_max_tokens": False,
            },
            {
                "text": " ".join(["یہ جملہ بار بار"] * 6),
                "expect_urdu": True,
                "hit_max_tokens": True,
            },
        ]
        report = evaluate_generation_suite(samples)
        self.assertEqual(report["total"], 3)
        self.assertEqual(report["passed"], 2)
        self.assertAlmostEqual(report["eos_stop_rate_pct"], 66.67, places=2)
        self.assertAlmostEqual(report["loop_rate_pct"], 33.33, places=2)
        self.assertEqual(report["broken_utf8_count"], 0)

    def test_orpo_corruption_and_script_repair_pairs(self) -> None:
        clean = "میرے پاس ایک پاکستانی کھاتہ ہے اور میں لاہور میں رہتا ہوں۔"
        corrupted = corrupt_urdu_for_preference(clean)
        self.assertIn("\u0643", corrupted)
        self.assertIn("\u064a", corrupted)
        self.assertNotEqual(clean, corrupted)
        pair = build_orpo_pair("وضاحت کریں", clean, corrupted)
        self.assertEqual(pair["chosen"], clean)
        self.assertEqual(pair["rejected"], corrupted)
        repair = build_script_repair_example(corrupted, clean)
        self.assertEqual(len(repair["messages"]), 3)
        self.assertEqual(repair["messages"][2]["content"], clean)

    def test_weighted_interleave_preserves_ratios(self) -> None:
        streams = {
            "a": iter([{"id": f"a{i}"} for i in range(10)]),
            "b": iter([{"id": f"b{i}"} for i in range(10)]),
        }
        mixed = interleave_weighted(streams, {"a": 0.75, "b": 0.25}, total_docs=8)
        self.assertEqual(len(mixed), 8)
        self.assertEqual(sum(1 for item in mixed if item["id"].startswith("a")), 6)
        self.assertEqual(sum(1 for item in mixed if item["id"].startswith("b")), 2)

    def test_gpu_profile_selection_a100_l4_t4(self) -> None:
        a100 = select_gpu_training_profile(40.0)
        self.assertEqual(a100["profile"], "a100")
        self.assertFalse(a100["load_in_4bit"])
        self.assertEqual(a100["batch_size"], 4)

        l4 = select_gpu_training_profile(22.5)
        self.assertEqual(l4["profile"], "l4")
        self.assertTrue(l4["load_in_4bit"])

        t4 = select_gpu_training_profile(15.0)
        self.assertEqual(t4["profile"], "t4")
        self.assertEqual(t4["max_seq_len"], 1024)

    def test_format_model_comparison_metrics(self) -> None:
        comp = format_model_comparison(
            "Qwen2.5-3B-Instruct",
            "Bayaan-3B",
            {"perplexity": 15.0, "bits_per_byte": 1.4},
            {"perplexity": 12.0, "bits_per_byte": 1.26},
        )
        self.assertEqual(comp["ppl_reduction_pct"], 20.0)
        self.assertEqual(comp["bpb_reduction_pct"], 10.0)

    def test_ollama_modelfile_includes_anti_loop_and_stops(self) -> None:
        modelfile = build_ollama_modelfile("bayaan-3b-q4_k_m.gguf")
        self.assertIn("FROM ./bayaan-3b-q4_k_m.gguf", modelfile)
        self.assertIn("<|im_start|>assistant", modelfile)
        self.assertIn('PARAMETER stop "<|im_end|>"', modelfile)
        self.assertIn("PARAMETER repeat_penalty 1.10", modelfile)

    def test_normalizer_bundled_standalone_works(self) -> None:
        self.assertEqual(STANDARD_VERSION, "2.5.0")
        norm = normalize_urdu_text("\ufeffكلامِ پاك يہ هے۔")
        self.assertIn("کلامِ", norm)
        self.assertIn("یہ", norm)


if __name__ == "__main__":
    unittest.main()
