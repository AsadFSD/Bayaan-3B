from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
from typing import Any

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from guardrails import evaluate_generation_suite

STRESS_PROMPTS: list[dict[str, Any]] = [
    {"prompt": "اردو زبان کی تاریخ اور اس کے ارتقا پر ایک مختصر مضمون لکھیں۔", "expect_urdu": True},
    {"prompt": "علامہ اقبال کے تصورِ خودی کی سادہ اردو میں وضاحت کریں۔", "expect_urdu": True},
    {"prompt": "مرزا غالب کے اس شعر کی تشریح کریں: ہزاروں خواہشیں ایسی کہ ہر خواہش پہ دم نکلے۔", "expect_urdu": True},
    {"prompt": "اپنے دفتر کے مینیجر کو دو دن کی رخصت کے لیے ایک رسمی اردو درخواست لکھیں۔", "expect_urdu": True},
    {"prompt": "اس عبارت کی املا درست کریں: ميرے پاس ايك پاكستاني كھاتہ هے اور ميں لاھور ميں رھتا ھوں۔", "expect_urdu": True},
    {"prompt": "درج ذیل انگریزی جملے کا فصیح اردو میں ترجمہ کریں: Open-source datasets help local languages thrive in modern AI.", "expect_urdu": True},
    {"prompt": "محاورہ 'اونٹ کے منہ میں زیرہ' کا مطلب اور ایک جملے میں استعمال لکھیں۔", "expect_urdu": True},
    {"prompt": "موسمِ سرما میں صحت کا خیال رکھنے کے پانچ عملی طریقے بتائیں۔", "expect_urdu": True},
    {"prompt": "پاکستان کے چاروں صوبوں کے نام اور ان کے دارالحکومت لکھیں۔", "expect_urdu": True},
    {"prompt": "مصنوعی ذہانت اور قدرتی زبان کی پروسیسنگ میں کیا فرق ہے؟ مختصر بیان کریں۔", "expect_urdu": True},
    {"prompt": "میر تقی میر کے اسلوبِ شاعری کی دو نمایاں خصوصیات بیان کریں۔", "expect_urdu": True},
    {"prompt": "محاورہ 'آسمان سے گرا کھجور میں اٹکا' کا مفہوم واضح کریں۔", "expect_urdu": True},
    {"prompt": "ایک طالب علم کے لیے وقت کی پابندی کی اہمیت پر چار سطریں لکھیں۔", "expect_urdu": True},
    {"prompt": "کلاسیکی داستان 'باغ و بہار' کے مصنف اور اس کی ادبی اہمیت پر مختصر نوٹ لکھیں۔", "expect_urdu": True},
    {"prompt": "دو دوستوں کے درمیان کتب بینی کی اہمیت پر ایک مختصر مکالمہ لکھیں۔", "expect_urdu": True},
    {"prompt": "پاکستان کی قومی زبان اور علاقائی زبانوں کے باہمی تعلق پر مختصر تبصرہ کریں۔", "expect_urdu": True},
    {"prompt": "شمس العلما شبلی نعمانی کی اردو نثر میں خدمات پر دو جملے لکھیں۔", "expect_urdu": True},
    {"prompt": "اس جملے کو معیاری نستعلیق اردو میں تبدیل کریں: aaj mosam bohat khushgawar hai.", "expect_urdu": True},
    {"prompt": "خلاصہ لکھیں: درخت ماحول کو صاف رکھنے، بارش برسانے اور زمین کے کٹاؤ کو روکنے میں بنیادی کردار ادا کرتے ہیں۔", "expect_urdu": True},
    {"prompt": "سائنسی طریقہ کار کے تین بنیادی مراحل اردو میں تحریر کریں۔", "expect_urdu": True},
    {"prompt": "Translate into natural English: علم حاصل کرنا ہر انسان کا بنیادی حق ہے اور یہ معاشرتی ترقی کی ضمانت ہے۔", "expect_urdu": False},
    {"prompt": "Write a concise Python function that checks whether a string is a palindrome.", "expect_urdu": False},
    {"prompt": "Explain the difference between precision and recall in two short sentences.", "expect_urdu": False},
    {"prompt": "What is 17 multiplied by 24? Give only the steps and final answer.", "expect_urdu": False},
    {"prompt": "Summarize why open-weight 3B models are practical for offline laptops.", "expect_urdu": False},
]


def format_model_comparison(
    baseline_name: str,
    candidate_name: str,
    baseline_metrics: dict[str, Any],
    candidate_metrics: dict[str, Any],
) -> dict[str, Any]:
    base_ppl = float(baseline_metrics.get("perplexity", 0.0) or 1.0)
    cand_ppl = float(candidate_metrics.get("perplexity", 0.0))
    base_bpb = float(baseline_metrics.get("bits_per_byte", 0.0) or 1.0)
    cand_bpb = float(candidate_metrics.get("bits_per_byte", 0.0))
    return {
        "baseline_model": baseline_name,
        "candidate_model": candidate_name,
        "baseline": baseline_metrics,
        "candidate": candidate_metrics,
        "ppl_reduction_pct": round(((base_ppl - cand_ppl) / base_ppl) * 100.0, 2),
        "bpb_reduction_pct": round(((base_bpb - cand_bpb) / base_bpb) * 100.0, 2),
    }


def compute_perplexity_and_bpb(
    model: Any,
    tokenizer: Any,
    texts: list[str],
    max_length: int = 1024,
) -> dict[str, float]:
    import torch

    model.eval()
    total_nll = 0.0
    total_tokens = 0
    total_bytes = 0
    with torch.no_grad():
        for text in texts:
            enc = tokenizer(
                text,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            ).to(model.device)
            ids = enc["input_ids"]
            if ids.shape[1] < 2:
                continue
            outputs = model(input_ids=ids, labels=ids)
            n_pred = int(ids.shape[1] - 1)
            total_nll += float(outputs.loss.item()) * n_pred
            total_tokens += n_pred
            decoded = tokenizer.decode(ids[0], skip_special_tokens=True)
            total_bytes += len(decoded.encode("utf-8"))

    safe_tokens = max(total_tokens, 1)
    safe_bytes = max(total_bytes, 1)
    mean_nll = total_nll / safe_tokens
    return {
        "mean_nll": round(mean_nll, 4),
        "perplexity": round(math.exp(min(mean_nll, 50.0)), 4),
        "bits_per_byte": round((total_nll / math.log(2.0)) / safe_bytes, 4),
    }


def compute_urdu_fertility(tokenizer: Any, texts: list[str]) -> float:
    total_words = sum(len(t.split()) for t in texts) or 1
    total_tokens = sum(len(tokenizer(t, add_special_tokens=False)["input_ids"]) for t in texts)
    return round(total_tokens / total_words, 4)


def evaluate_belebele_urdu(
    model: Any,
    tokenizer: Any,
    max_samples: int = 200,
) -> float:
    import torch
    from datasets import load_dataset

    ds = load_dataset("facebook/belebele", "urd_Arab", split="test")
    correct = 0
    total = 0
    model.eval()

    with torch.no_grad():
        for row in ds:
            if total >= max_samples:
                break
            passage = str(row["flores_passage"])
            question = str(row["question"])
            choices = [str(row[f"mc_answer{i}"]) for i in range(1, 5)]
            gold_idx = int(row["correct_answer_num"]) - 1

            best_idx = 0
            best_score = -1e18
            prefix = f"{passage}\n\nسوال: {question}\nجواب: "
            prefix_ids = tokenizer(prefix, add_special_tokens=False)["input_ids"]

            for idx, choice in enumerate(choices):
                full_ids = prefix_ids + tokenizer(choice, add_special_tokens=False)["input_ids"]
                tensor_ids = torch.tensor([full_ids[-1024:]], device=model.device)
                labels = tensor_ids.clone()
                choice_len = len(full_ids) - len(prefix_ids)
                if choice_len <= 0 or choice_len >= tensor_ids.shape[1]:
                    continue
                labels[:, :-choice_len] = -100
                loss = float(model(input_ids=tensor_ids, labels=labels).loss.item())
                score = -loss
                if score > best_score:
                    best_score = score
                    best_idx = idx

            if best_idx == gold_idx:
                correct += 1
            total += 1

    return round((correct / max(total, 1)) * 100.0, 2)


def generate_stress_samples(
    model: Any,
    tokenizer: Any,
    prompts: list[dict[str, Any]],
    max_new_tokens: int = 220,
) -> list[dict[str, Any]]:
    import torch

    samples: list[dict[str, Any]] = []
    model.eval()
    with torch.no_grad():
        for item in prompts:
            prompt = str(item["prompt"])
            messages = [{"role": "user", "content": prompt}]
            if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template:
                text = tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
            else:
                text = f"User: {prompt}\nAssistant: "
            enc = tokenizer([text], return_tensors="pt").to(model.device)
            gen = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=0.6,
                top_p=0.9,
                repetition_penalty=1.10,
                pad_token_id=tokenizer.eos_token_id,
            )
            gen_ids = gen[0][enc["input_ids"].shape[1]:]
            reply = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
            samples.append(
                {
                    "text": reply,
                    "expect_urdu": bool(item.get("expect_urdu", True)),
                    "hit_max_tokens": len(gen_ids) >= max_new_tokens,
                }
            )
    return samples


def evaluate_single_model(
    model_id: str,
    eval_texts: list[str],
    belebele_samples: int,
) -> dict[str, Any]:
    import gc
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        device_map="auto",
    )

    lm_metrics = compute_perplexity_and_bpb(model, tok, eval_texts)
    fertility = compute_urdu_fertility(tok, eval_texts[:40])
    stress_samples = generate_stress_samples(model, tok, STRESS_PROMPTS)
    stress_report = evaluate_generation_suite(stress_samples)
    belebele_acc = evaluate_belebele_urdu(model, tok, max_samples=belebele_samples)

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        **lm_metrics,
        "urdu_tokens_per_word": fertility,
        "belebele_urd_acc_pct": belebele_acc,
        "stress_suite": stress_report,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Bayaan-3B against baseline Qwen2.5-3B.")
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--baseline-model", default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--repo-id", default="Asadbuilds/GanjinaUrdu")
    parser.add_argument("--eval-docs", type=int, default=100)
    parser.add_argument("--belebele-samples", type=int, default=200)
    parser.add_argument(
        "--output-json",
        type=Path,
        default=Path("output/bayaan-eval-report.json"),
    )
    args = parser.parse_args()

    from datasets import load_dataset

    eval_texts: list[str] = []
    for cfg in ("heritage", "knowledge"):
        ds = load_dataset(args.repo_id, cfg, split="train", streaming=True)
        for row in ds:
            txt = str(row.get("text", "") or "").strip()
            if len(txt) >= 200:
                eval_texts.append(txt)
            if len(eval_texts) >= args.eval_docs:
                break
        if len(eval_texts) >= args.eval_docs:
            break

    print(f"Evaluating baseline {args.baseline_model} on {len(eval_texts)} Ganjina docs...")
    base_metrics = evaluate_single_model(args.baseline_model, eval_texts, args.belebele_samples)
    print(f"Evaluating candidate {args.model_path} on {len(eval_texts)} Ganjina docs...")
    cand_metrics = evaluate_single_model(args.model_path, eval_texts, args.belebele_samples)

    report = format_model_comparison(
        baseline_name=args.baseline_model,
        candidate_name=args.model_path,
        baseline_metrics=base_metrics,
        candidate_metrics=cand_metrics,
    )
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    report_str = json.dumps(report, ensure_ascii=False, indent=2)
    args.output_json.write_text(report_str, encoding="utf-8")
    print(report_str)


if __name__ == "__main__":
    main()
