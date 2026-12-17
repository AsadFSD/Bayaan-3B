from __future__ import annotations

import math
from pathlib import Path
import sys
from typing import Any, Callable

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from normalizer import analyze_document


def compute_ngram_repeat_ratio(text: str, n: int = 4) -> float:
    tokens = text.split()
    if len(tokens) < n:
        return 0.0
    ngrams = [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]
    if not ngrams:
        return 0.0
    return round((len(ngrams) - len(set(ngrams))) / len(ngrams), 4)


def compute_line_repeat_ratio(text: str) -> float:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if len(lines) < 3:
        return 0.0
    return round((len(lines) - len(set(lines))) / len(lines), 4)


def compute_norm_matched_mean(
    vectors: list[list[float]],
    target_norm: float,
) -> list[float]:
    if not vectors:
        raise ValueError("vectors must not be empty.")
    dim = len(vectors[0])
    if dim == 0:
        raise ValueError("vector dimension must be > 0.")
    mean_vec = [
        sum(vec[i] for vec in vectors) / len(vectors) for i in range(dim)
    ]
    current_norm = math.sqrt(sum(v * v for v in mean_vec))
    if current_norm <= 1e-12:
        return [0.0] * dim
    scale = target_norm / current_norm
    return [v * scale for v in mean_vec]


def verify_roundtrip_tokens(
    encode_fn: Callable[[str], list[int]],
    decode_fn: Callable[[list[int]], str],
    texts: list[str],
) -> dict[str, Any]:
    failures: list[dict[str, str]] = []
    for text in texts:
        ids = encode_fn(text)
        restored = decode_fn(ids)
        if restored != text:
            failures.append({"expected": text, "actual": restored})
    return {
        "total": len(texts),
        "passed": len(texts) - len(failures),
        "failed": len(failures),
        "all_passed": len(failures) == 0,
        "failures": failures[:5],
    }


def check_generation_health(
    text: str,
    expect_urdu: bool = True,
    hit_max_tokens: bool = False,
) -> dict[str, Any]:
    stripped = text.strip()
    flags: list[str] = []
    if not stripped:
        flags.append("empty_output")
    if "\ufffd" in text:
        flags.append("broken_utf8")
    if hit_max_tokens:
        flags.append("runaway_max_tokens")

    ngram_repeat = compute_ngram_repeat_ratio(stripped, n=4)
    line_repeat = compute_line_repeat_ratio(stripped)
    if ngram_repeat > 0.08:
        flags.append(f"ngram_loop({ngram_repeat:.2f})")
    if line_repeat > 0.15:
        flags.append(f"line_loop({line_repeat:.2f})")

    script_purity = 0.0
    if stripped:
        res = analyze_document(stripped, tier="web_refined", min_chars=1)
        script_purity = res.script_purity
        if expect_urdu and script_purity < 0.95:
            flags.append(f"low_nastaliq_purity({script_purity:.2f})")

    return {
        "passed": len(flags) == 0,
        "flags": flags,
        "ngram_repeat_ratio": ngram_repeat,
        "line_repeat_ratio": line_repeat,
        "script_purity": script_purity,
        "broken_utf8": "\ufffd" in text,
        "hit_max_tokens": hit_max_tokens,
    }


def evaluate_generation_suite(samples: list[dict[str, Any]]) -> dict[str, Any]:
    if not samples:
        return {
            "total": 0,
            "passed": 0,
            "pass_rate_pct": 0.0,
            "eos_stop_rate_pct": 0.0,
            "loop_rate_pct": 0.0,
            "broken_utf8_count": 0,
            "mean_urdu_script_purity": 0.0,
        }

    passed = 0
    eos_stopped = 0
    loops = 0
    broken_utf8 = 0
    urdu_purities: list[float] = []

    for item in samples:
        expect_urdu = bool(item.get("expect_urdu", True))
        hit_max = bool(item.get("hit_max_tokens", False))
        health = check_generation_health(
            str(item.get("text", "")),
            expect_urdu=expect_urdu,
            hit_max_tokens=hit_max,
        )
        if health["passed"]:
            passed += 1
        if not hit_max:
            eos_stopped += 1
        if any(f.startswith("ngram_loop") or f.startswith("line_loop") for f in health["flags"]):
            loops += 1
        if health["broken_utf8"]:
            broken_utf8 += 1
        if expect_urdu:
            urdu_purities.append(health["script_purity"])

    total = len(samples)
    return {
        "total": total,
        "passed": passed,
        "pass_rate_pct": round((passed / total) * 100.0, 2),
        "eos_stop_rate_pct": round((eos_stopped / total) * 100.0, 2),
        "loop_rate_pct": round((loops / total) * 100.0, 2),
        "broken_utf8_count": broken_utf8,
        "mean_urdu_script_purity": round(
            sum(urdu_purities) / len(urdu_purities), 4
        )
        if urdu_purities
        else 0.0,
    }
