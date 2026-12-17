from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Iterator

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from normalizer import analyze_document, compute_dedup_hash, normalize_urdu_text

MODEL_NAME = "Bayaan-3B"
BASE_MODEL_ID = "Qwen/Qwen2.5-3B"
DATASET_REPO_ID = "Asadbuilds/GanjinaUrdu"
EOT_TOKEN = "<|endoftext|>"
SYSTEM_PROMPT_URDU = (
    "آپ بیان-3B (Bayaan-3B) ہیں، ایک مددگار، درست اور فصیح اردو و انگریزی معاون۔ "
    "اردو میں جواب دیتے وقت معیاری نستعلیق املا اور واضح اسلوب اختیار کریں۔"
)

REVERSE_URDU_MAP = str.maketrans(
    {
        "\u06a9": "\u0643",
        "\u06cc": "\u064a",
        "\u06c1": "\u0647",
        "\u06c3": "\u0629",
        "\u06c2": "\u06c0",
    }
)


def corrupt_urdu_for_preference(text: str) -> str:
    stripped = text.strip()
    if not stripped:
        return ""
    degraded = stripped.translate(REVERSE_URDU_MAP)
    lines = [line.strip() for line in degraded.splitlines() if line.strip()]
    if lines:
        degraded = f"{degraded}\n{lines[0]}"
    if degraded == stripped:
        degraded = f"{stripped}\n\nمزید تفصیلات کے لیے یہاں کلک کریں۔"
    return degraded


def build_script_repair_example(raw_text: str, normalized_text: str) -> dict[str, Any]:
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT_URDU},
            {
                "role": "user",
                "content": (
                    "درج ذیل اردو عبارت کی املا اور حروف کو معیاری نستعلیق اردو میں درست کریں:\n\n"
                    f"{raw_text.strip()}"
                ),
            },
            {"role": "assistant", "content": normalized_text.strip()},
        ]
    }


def build_orpo_pair(prompt: str, chosen: str, rejected: str) -> dict[str, str]:
    clean_prompt = prompt.strip()
    clean_chosen = chosen.strip()
    clean_rejected = rejected.strip()
    if not clean_prompt or not clean_chosen or not clean_rejected:
        raise ValueError("ORPO prompt, chosen, and rejected must be non-empty.")
    if clean_chosen == clean_rejected:
        raise ValueError("ORPO chosen and rejected responses must differ.")
    return {
        "prompt": clean_prompt,
        "chosen": clean_chosen,
        "rejected": clean_rejected,
    }


def interleave_weighted(
    streams: dict[str, Iterator[dict[str, Any]]],
    weights: dict[str, float],
    total_docs: int,
) -> list[dict[str, Any]]:
    if total_docs <= 0 or not streams:
        return []
    active_keys = [k for k in streams if weights.get(k, 0.0) > 0.0]
    if not active_keys:
        return []

    total_w = sum(weights[k] for k in active_keys)
    norm_weights = {k: weights[k] / total_w for k in active_keys}
    counts = {k: 0 for k in active_keys}
    exhausted: set[str] = set()
    output: list[dict[str, Any]] = []

    while len(output) < total_docs and len(exhausted) < len(active_keys):
        candidates = [k for k in active_keys if k not in exhausted]
        best_key = min(candidates, key=lambda k: counts[k] / norm_weights[k])
        try:
            item = next(streams[best_key])
            output.append(item)
            counts[best_key] += 1
        except StopIteration:
            exhausted.add(best_key)

    return output


def iter_ganjina_config(
    config_name: str,
    repo_id: str = DATASET_REPO_ID,
    min_chars: int = 120,
) -> Iterator[dict[str, Any]]:
    from datasets import load_dataset

    ds = load_dataset(repo_id, config_name, split="train", streaming=True)
    for row in ds:
        text = str(row.get("text", "") or "").strip()
        if len(text) >= min_chars:
            yield {"text": f"{text}{EOT_TOKEN}", "tier": str(row.get("tier", config_name))}


def iter_english_replay(max_chars: int = 4000) -> Iterator[dict[str, Any]]:
    from datasets import load_dataset

    ds = load_dataset(
        "HuggingFaceFW/fineweb-edu",
        name="sample-10BT",
        split="train",
        streaming=True,
    )
    for row in ds:
        text = str(row.get("text", "") or "").strip()
        if len(text) >= 250:
            yield {"text": f"{text[:max_chars]}{EOT_TOKEN}", "tier": "english_replay"}


def iter_aya_instructions(language: str, max_items: int) -> Iterator[dict[str, Any]]:
    from datasets import load_dataset

    ds = load_dataset("CohereLabs/aya_dataset", split="train", streaming=True)
    yielded = 0
    for row in ds:
        if str(row.get("language", "")).lower() != language.lower():
            continue
        prompt = str(row.get("inputs", "") or "").strip()
        answer = str(row.get("targets", "") or "").strip()
        if len(prompt) < 10 or len(answer) < 20:
            continue
        if language.lower() == "urdu":
            res = analyze_document(answer, tier="web_refined", min_chars=20)
            if not res.passed:
                continue
            answer = res.normalized_text
            prompt = normalize_urdu_text(prompt, preserve_diacritics=True)
        yield {
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT_URDU},
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": answer},
            ]
        }
        yielded += 1
        if yielded >= max_items:
            break


def iter_ganjina_sft_tasks(
    repo_id: str = DATASET_REPO_ID,
    max_items: int = 8000,
) -> Iterator[dict[str, Any]]:
    from datasets import load_dataset

    yielded = 0
    for cfg in ("heritage", "knowledge"):
        ds = load_dataset(repo_id, cfg, split="train", streaming=True)
        for row in ds:
            text = str(row.get("text", "") or "").strip()
            parts = [p.strip() for p in text.split("\n\n", 1)]
            if len(parts) < 2 or len(parts[0]) < 4 or len(parts[0]) > 140 or len(parts[1]) < 120:
                continue
            title, body = parts[0], parts[1][:2400]
            if cfg == "heritage":
                user_msg = f"درج ذیل اردو ادبی موضوع یا شعر پر مستند تحریر پیش کریں: {title}"
            else:
                user_msg = f"'{title}' کے بارے میں جامع اور مستند اردو معلومات فراہم کریں۔"
            yield {
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT_URDU},
                    {"role": "user", "content": user_msg},
                    {"role": "assistant", "content": body},
                ]
            }
            yielded += 1
            if yielded >= max_items:
                return


def iter_script_repair_tasks(
    repo_id: str = DATASET_REPO_ID,
    max_items: int = 3000,
) -> Iterator[dict[str, Any]]:
    from datasets import load_dataset

    ds = load_dataset(repo_id, "gold", split="train", streaming=True)
    yielded = 0
    for row in ds:
        text = str(row.get("text", "") or "").strip()
        if len(text) < 120 or len(text) > 1200:
            continue
        corrupted = text.translate(REVERSE_URDU_MAP)
        if corrupted == text:
            continue
        yield build_script_repair_example(corrupted, text)
        yielded += 1
        if yielded >= max_items:
            break


def write_jsonl(records: list[dict[str, Any]], out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"Wrote {len(records):,} records -> {out_path}")
    return out_path


def write_imatrix_calibration(output_path: Path, max_lines: int = 200) -> Path:
    streams = {
        "heritage": iter_ganjina_config("heritage", min_chars=150),
        "knowledge": iter_ganjina_config("knowledge", min_chars=200),
        "english": iter_english_replay(max_chars=1500),
    }
    weights = {"heritage": 0.35, "knowledge": 0.35, "english": 0.30}
    records = interleave_weighted(streams, weights, max_lines)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [rec["text"].replace(EOT_TOKEN, "").strip() for rec in records]
    output_path.write_text("\n\n".join(lines), encoding="utf-8")
    print(f"Wrote imatrix calibration ({len(lines)} passages) -> {output_path}")
    return output_path


def build_stage_files(
    stage: str,
    output_dir: Path,
    cpt_docs: int,
    anneal_docs: int,
    sft_docs: int,
    orpo_docs: int,
) -> None:
    if stage in ("cpt", "all"):
        streams = {
            "gold": iter_ganjina_config("gold"),
            "knowledge": iter_ganjina_config("knowledge"),
            "english": iter_english_replay(),
        }
        weights = {"gold": 0.70, "knowledge": 0.15, "english": 0.15}
        records = interleave_weighted(streams, weights, cpt_docs)
        write_jsonl(records, output_dir / "cpt-train.jsonl")

    if stage in ("anneal", "all"):
        streams = {
            "heritage": iter_ganjina_config("heritage", min_chars=80),
            "knowledge": iter_ganjina_config("knowledge"),
            "english": iter_english_replay(),
        }
        weights = {"heritage": 0.75, "knowledge": 0.20, "english": 0.05}
        records = interleave_weighted(streams, weights, anneal_docs)
        write_jsonl(records, output_dir / "anneal-train.jsonl")

    if stage in ("sft", "all"):
        streams = {
            "aya_ur": iter_aya_instructions("Urdu", max_items=sft_docs),
            "aya_en": iter_aya_instructions("English", max_items=max(sft_docs // 4, 500)),
            "ganjina_qa": iter_ganjina_sft_tasks(max_items=sft_docs),
            "repair": iter_script_repair_tasks(max_items=max(sft_docs // 5, 500)),
        }
        weights = {"aya_ur": 0.35, "ganjina_qa": 0.35, "repair": 0.15, "aya_en": 0.15}
        records = interleave_weighted(streams, weights, sft_docs)
        write_jsonl(records, output_dir / "sft-train.jsonl")

    if stage in ("orpo", "all"):
        orpo_records: list[dict[str, str]] = []
        seen: set[str] = set()
        for item in iter_ganjina_sft_tasks(max_items=orpo_docs * 2):
            msgs = item["messages"]
            prompt = msgs[1]["content"]
            chosen = msgs[2]["content"]
            h = compute_dedup_hash(chosen)
            if h in seen:
                continue
            seen.add(h)
            rejected = corrupt_urdu_for_preference(chosen)
            if rejected and rejected != chosen:
                orpo_records.append(build_orpo_pair(prompt, chosen, rejected))
            if len(orpo_records) >= orpo_docs:
                break
        write_jsonl(orpo_records, output_dir / "orpo-train.jsonl")

    if stage in ("imatrix", "all"):
        write_imatrix_calibration(output_dir / "imatrix-calibration.txt")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Bayaan-3B multi-stage training datasets.")
    parser.add_argument(
        "--stage",
        choices=("cpt", "anneal", "sft", "orpo", "imatrix", "all"),
        default="all",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("output/bayaan-data"))
    parser.add_argument("--cpt-docs", type=int, default=60000)
    parser.add_argument("--anneal-docs", type=int, default=25000)
    parser.add_argument("--sft-docs", type=int, default=18000)
    parser.add_argument("--orpo-docs", type=int, default=4000)
    args = parser.parse_args()

    build_stage_files(
        stage=args.stage,
        output_dir=args.output_dir,
        cpt_docs=args.cpt_docs,
        anneal_docs=args.anneal_docs,
        sft_docs=args.sft_docs,
        orpo_docs=args.orpo_docs,
    )


if __name__ == "__main__":
    main()
