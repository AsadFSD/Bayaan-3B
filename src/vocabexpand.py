from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from typing import Any

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from guardrails import compute_norm_matched_mean, verify_roundtrip_tokens
from normalizer import LATIN_LETTER_RE, STRIP_INVISIBLES_RE, URDU_LETTERS

ROUNDTRIP_PROBES = [
    "اردو زبان کی تاریخ اور اس کے ارتقا پر ایک مختصر مضمون لکھیں۔",
    "ہزاروں خواہشیں ایسی کہ ہر خواہش پہ دم نکلے\nبہت نکلے مرے ارمان لیکن پھر بھی کم نکلے",
    "میرے پاس ۲۵۰ کتابیں ہیں اور یہ ۱۰۰ فیصد خالص نستعلیق ہے۔",
    "Open-source datasets help local languages thrive in modern AI: def f(x): return x + 1",
    "کلاسیکی نثر میں زیرِ بحث موضوعات آج بھی اہم ہیں۔",
]


def is_pure_nastaliq_subword(token: str) -> bool:
    if not token or len(token) < 2:
        return False
    if "\ufffd" in token or LATIN_LETTER_RE.search(token):
        return False
    if STRIP_INVISIBLES_RE.search(token):
        return False
    urdu_chars = sum(1 for ch in token if ch in URDU_LETTERS)
    return urdu_chars >= 2


def select_new_urdu_tokens(
    candidate_tokens: list[str],
    existing_vocab: set[str],
    max_new_tokens: int = 8000,
) -> list[str]:
    selected: list[str] = []
    seen = set(existing_vocab)
    for tok in candidate_tokens:
        if tok in seen:
            continue
        if not is_pure_nastaliq_subword(tok):
            continue
        seen.add(tok)
        selected.append(tok)
        if len(selected) >= max_new_tokens:
            break
    return selected


def load_urdu_tokenizer_vocab(source: str) -> list[str]:
    p = Path(source)
    if p.exists():
        tok_file = p / "tokenizer.json" if p.is_dir() else p
    else:
        from huggingface_hub import hf_hub_download

        tok_file = Path(
            hf_hub_download(
                repo_id=source,
                filename="tokenizer/tokenizer.json",
                repo_type="dataset",
                token=os.environ.get("HF_TOKEN"),
            )
        )
    data = json.loads(tok_file.read_text(encoding="utf-8"))
    vocab: dict[str, int] = data.get("model", {}).get("vocab", {})
    ordered = [tok for tok, _ in sorted(vocab.items(), key=lambda kv: kv[1])]
    return ordered


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Surgically expand Qwen2.5-3B with norm-matched Nastaliq Urdu subwords."
    )
    parser.add_argument("--base-model", default="Qwen/Qwen2.5-3B")
    parser.add_argument("--urdu-tokenizer", default="Asadbuilds/GanjinaUrdu")
    parser.add_argument("--max-new-tokens", type=int, default=8000)
    parser.add_argument("--output-dir", type=Path, default=Path("output/bayaan-expanded"))
    args = parser.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"Loading base model & tokenizer: {args.base_model}...")
    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
    )

    candidate_tokens = load_urdu_tokenizer_vocab(args.urdu_tokenizer)
    existing_vocab = set(tokenizer.get_vocab().keys())
    new_tokens = select_new_urdu_tokens(
        candidate_tokens=candidate_tokens,
        existing_vocab=existing_vocab,
        max_new_tokens=args.max_new_tokens,
    )
    print(f"Selected {len(new_tokens):,} pure Nastaliq subwords to add.")

    subword_plans: list[list[int]] = [
        tokenizer(tok, add_special_tokens=False)["input_ids"] for tok in new_tokens
    ]

    old_vocab_size = len(tokenizer)
    added_count = tokenizer.add_tokens(new_tokens)
    model.resize_token_embeddings(len(tokenizer))
    print(f"Resized embeddings: {old_vocab_size:,} -> {len(tokenizer):,} (+{added_count:,})")

    with torch.no_grad():
        in_emb = model.get_input_embeddings().weight
        out_emb = model.get_output_embeddings().weight
        base_in_norm = float(in_emb[:old_vocab_size].float().norm(dim=-1).mean().item())
        base_out_norm = float(out_emb[:old_vocab_size].float().norm(dim=-1).mean().item())

        for idx, sub_ids in enumerate(subword_plans[:added_count]):
            target_id = old_vocab_size + idx
            valid_ids = [i for i in sub_ids if 0 <= i < old_vocab_size]
            if not valid_ids:
                valid_ids = [tokenizer.eos_token_id or 0]
            in_vecs = [in_emb[i].float().tolist() for i in valid_ids]
            out_vecs = [out_emb[i].float().tolist() for i in valid_ids]
            in_emb[target_id] = torch.tensor(
                compute_norm_matched_mean(in_vecs, base_in_norm),
                dtype=in_emb.dtype,
                device=in_emb.device,
            )
            out_emb[target_id] = torch.tensor(
                compute_norm_matched_mean(out_vecs, base_out_norm),
                dtype=out_emb.dtype,
                device=out_emb.device,
            )

        assert not torch.isnan(in_emb).any(), "NaN detected in input embeddings"
        assert not torch.isinf(in_emb).any(), "Inf detected in input embeddings"
        assert not torch.isnan(out_emb).any(), "NaN detected in lm_head"

    rt = verify_roundtrip_tokens(
        lambda t: tokenizer(t, add_special_tokens=False)["input_ids"],
        lambda ids: tokenizer.decode(ids, skip_special_tokens=True),
        ROUNDTRIP_PROBES,
    )
    print("Round-trip verification:", json.dumps(rt, ensure_ascii=False))
    if not rt["all_passed"]:
        raise RuntimeError(f"Round-trip token verification failed: {rt['failures']}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(args.output_dir), safe_serialization=True)
    tokenizer.save_pretrained(str(args.output_dir))
    print(f"Saved expanded model -> {args.output_dir}")


if __name__ == "__main__":
    main()
