from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from pretrain import detect_gpu_vram_gb, select_gpu_training_profile


def render_bayaan_model_card(hub_id: str, base_model_name: str = "Qwen/Qwen2.5-3B") -> str:
    short_name = hub_id.split("/")[-1]
    model_tag = short_name.lower()
    arch_tag = "qwen3" if "qwen3" in base_model_name.lower() else "qwen2.5"
    gguf_id = f"{hub_id}-GGUF"
    if "bayaan-3b" in model_tag:
        bench_section = """## Verified Benchmarks

Measured against `Qwen/Qwen2.5-3B-Instruct` on 100 held-out Ganjina-Urdu documents, 200 Belebele Urdu (`urd_Arab`) questions, and a 25-prompt Urdu/bilingual generation stress suite:

| Metric | Qwen2.5-3B-Instruct | Bayaan-3B | Change |
|---|---:|---:|---:|
| Urdu Perplexity (100 docs) | 71.49 | 43.42 | -39.27% |
| Bits per Byte (BPB) | 2.6097 | 2.3049 | -11.68% |
| Belebele Urdu (200q) | 32.5% | 35.0% | +2.5% |
| 25-Prompt Stress Suite Pass Rate | 16.0% (4/25) | 32.0% (8/25) | 2.0x |
| Clean EOS Stop Rate | 20.0% | 40.0% | 2.0x |
| Broken UTF-8 Count | 0 | 0 | Clean |
| Mean Urdu Script Purity | 0.9466 | 0.9392 | -0.0074 |
| Loop Rate | 0.0% | 20.0% | Use `repetition_penalty=1.15` |"""
    elif "bayaan-4b" in model_tag:
        bench_section = """## Verified Benchmarks

Measured against `Qwen/Qwen3-4B-Instruct-2507` on 100 held-out Ganjina-Urdu documents, 200 Belebele Urdu (`urd_Arab`) questions, and a 25-prompt Urdu/bilingual generation stress suite:

| Metric | Qwen3-4B-Instruct-2507 | Bayaan-4B | Change |
|---|---:|---:|---:|
| Urdu Perplexity (100 docs) | 74.02 | 45.72 | -38.23% |
| Bits per Byte (BPB) | 2.6310 | 2.3365 | -11.19% |
| 25-Prompt Stress Suite Pass Rate | 36.0% (9/25) | 76.0% (19/25) | 2.1x |
| Clean EOS Stop Rate | 36.0% | 80.0% | 2.2x |
| Loop Rate | 0.0% | 0.0% | Clean |
| Broken UTF-8 Count | 0 | 0 | Clean |
| Mean Urdu Script Purity | 0.9913 | 0.9948 | +0.0035 |
| Belebele Urdu (200q) | 38.0% | 36.5% | -1.5% |"""
    else:
        bench_section = """## Benchmarks

Evaluation pending (`src/evaluate.py`)."""

    return f"""---
language:
- ur
- en
license: apache-2.0
base_model: {base_model_name}
datasets:
- Asadbuilds/GanjinaUrdu
pipeline_tag: text-generation
tags:
- urdu
- nastaliq
- bilingual
- {arch_tag}
- {model_tag}
- ganjina-urdu
---

# {short_name}

`{hub_id}` is an open (`Apache-2.0`), bilingual Urdu-English language model built on `{base_model_name}` and trained on **Ganjina-Urdu** (`Asadbuilds/GanjinaUrdu`, `v2.5.0`) using rank-stabilized LoRA (`rsLoRA`) continued pretraining, Tier 1 classical literature annealing, NEFTune SFT, and Script-Purity ORPO alignment.

Code and training pipelines: https://github.com/AsadFSD/Bayaan-3B

{bench_section}

## Quick Start

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "{hub_id}"
tok = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id, device_map="auto", torch_dtype="auto")

messages = [
    {{"role": "user", "content": "اردو زبان کی تاریخ اور اہمیت پر ایک مختصر پیراگراف لکھیں۔"}}
]
text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = tok([text], return_tensors="pt").to(model.device)
out = model.generate(**inputs, max_new_tokens=256, temperature=0.6, repetition_penalty=1.18, no_repeat_ngram_size=5)
print(tok.decode(out[0][inputs.input_ids.shape[1]:], skip_special_tokens=True))
```

## Local Inference (GGUF / Ollama)

Quantized `imatrix` GGUF builds (`IQ4_XS`, `Q4_K_M`, `Q5_K_M`, `Q8_0`) and an Ollama `Modelfile` are available at [`{gguf_id}`](https://huggingface.co/{gguf_id}):

```bash
ollama run hf.co/{gguf_id}:Q4_K_M
```

## Citation

```bibtex
@misc{{{model_tag.replace("-", "_")}_2026,
  title  = {{{short_name}: An Open Bilingual Urdu-English Language Model}},
  author = {{Asad (Asadbuilds)}},
  year   = {{2026}},
  url    = {{https://huggingface.co/{hub_id}}}
}}
```
"""


def apply_safe_generation_defaults(model: object, tokenizer: object) -> None:
    gen_cfg = getattr(model, "generation_config", None)
    if gen_cfg is None:
        return
    gen_cfg.do_sample = True
    gen_cfg.temperature = 0.6
    gen_cfg.top_p = 0.9
    gen_cfg.repetition_penalty = 1.18
    gen_cfg.no_repeat_ngram_size = 5
    stop_ids: list[int] = []
    eos_id = getattr(tokenizer, "eos_token_id", None)
    if isinstance(eos_id, int):
        stop_ids.append(eos_id)
    im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end_id, int) and im_end_id >= 0 and im_end_id not in stop_ids:
        stop_ids.append(im_end_id)
    if stop_ids:
        gen_cfg.eos_token_id = stop_ids


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Bayaan-3B Stage 2 (NEFTune SFT), Stage 3 (ORPO), or merge & upload."
    )
    parser.add_argument("--mode", choices=("sft", "orpo", "merge"), required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--train-jsonl", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("output/bayaan-instruct"))
    parser.add_argument("--max-steps", type=int, default=800)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--lora-r", type=int, default=64)
    parser.add_argument("--neftune-alpha", type=float, default=5.0)
    parser.add_argument("--save-steps", type=int, default=200)
    parser.add_argument("--resume-from-checkpoint", default=None)
    parser.add_argument("--push-to-hub", action="store_true")
    parser.add_argument("--hub-id", default="Asadbuilds/Bayaan-3B")
    parser.add_argument("--base-model-name", default="Qwen/Qwen2.5-3B")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--grad-accum", type=int, default=None)
    args = parser.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if args.mode == "merge":
        from peft import AutoPeftModelForCausalLM

        print(f"Merging adapter from {args.model_path} -> {args.output_dir}...")
        tokenizer = AutoTokenizer.from_pretrained(args.model_path)
        model = AutoPeftModelForCausalLM.from_pretrained(
            args.model_path,
            torch_dtype=torch.bfloat16,
            device_map="auto",
        )
        merged = model.merge_and_unload()
        apply_safe_generation_defaults(merged, tokenizer)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        merged.save_pretrained(str(args.output_dir), safe_serialization=True)
        tokenizer.save_pretrained(str(args.output_dir))
        (args.output_dir / "README.md").write_text(
            render_bayaan_model_card(args.hub_id, args.base_model_name), encoding="utf-8"
        )
        print(f"Saved merged model -> {args.output_dir}")
        if args.push_to_hub:
            os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
            from huggingface_hub import HfApi

            token = os.environ.get("HF_TOKEN")
            if not token:
                raise RuntimeError("HF_TOKEN environment variable is required for --push-to-hub.")
            api = HfApi(token=token)
            api.create_repo(repo_id=args.hub_id, repo_type="model", exist_ok=True)
            api.upload_folder(
                folder_path=str(args.output_dir),
                repo_id=args.hub_id,
                repo_type="model",
                commit_message=f"Publish merged {args.hub_id.split('/')[-1]} weights and Model Card",
            )
            print(f"Uploaded -> https://huggingface.co/{args.hub_id}")
        return

    if args.train_jsonl is None:
        parser.error("--train-jsonl is required for sft and orpo modes.")

    from datasets import load_dataset
    from peft import LoraConfig, prepare_model_for_kbit_training
    from transformers import BitsAndBytesConfig

    vram_gb = detect_gpu_vram_gb()
    profile = select_gpu_training_profile(vram_gb)
    if args.batch_size is not None:
        profile["batch_size"] = args.batch_size
    if args.grad_accum is not None:
        profile["grad_accum"] = args.grad_accum
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    quant_cfg = None
    if profile["load_in_4bit"]:
        quant_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16 if profile["bf16"] else torch.float16,
            bnb_4bit_use_double_quant=True,
        )

    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        quantization_config=quant_cfg,
        torch_dtype=torch.bfloat16 if profile["bf16"] else torch.float16,
        attn_implementation="sdpa",
        device_map="auto",
    )
    if profile["load_in_4bit"]:
        model = prepare_model_for_kbit_training(model)

    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_r * 2,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        use_dora=False,
        use_rslora=True,
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
    )

    ds = load_dataset("json", data_files=str(args.train_jsonl), split="train")
    if args.mode == "sft":
        from trl import SFTConfig, SFTTrainer

        cfg = SFTConfig(
            output_dir=str(args.output_dir),
            max_length=profile["max_seq_len"],
            per_device_train_batch_size=profile["batch_size"],
            gradient_accumulation_steps=profile["grad_accum"],
            learning_rate=args.lr,
            lr_scheduler_type="cosine",
            warmup_steps=max(1, int(args.max_steps * 0.05)),
            max_steps=args.max_steps,
            neftune_noise_alpha=args.neftune_alpha,
            logging_steps=20,
            save_steps=args.save_steps,
            save_total_limit=2,
            bf16=profile["bf16"],
            fp16=not profile["bf16"],
            gradient_checkpointing=True,
            optim="paged_adamw_8bit" if profile["load_in_4bit"] else "adamw_torch",
            report_to="none",
        )
        trainer = SFTTrainer(
            model=model,
            args=cfg,
            train_dataset=ds,
            processing_class=tokenizer,
            peft_config=lora_cfg,
        )
    else:
        use_dpo = False
        try:
            from trl import ORPOConfig, ORPOTrainer
        except ImportError:
            try:
                from trl.experimental.orpo import ORPOConfig, ORPOTrainer
            except ImportError:
                from trl import DPOConfig, DPOTrainer
                use_dpo = True

        common_kwargs = dict(
            output_dir=str(args.output_dir),
            max_length=min(profile["max_seq_len"], 1536),
            max_prompt_length=512,
            beta=0.1,
            per_device_train_batch_size=max(1, profile["batch_size"] // 2),
            gradient_accumulation_steps=profile["grad_accum"] * 2,
            learning_rate=args.lr,
            lr_scheduler_type="cosine",
            warmup_steps=max(1, int(args.max_steps * 0.05)),
            max_steps=args.max_steps,
            logging_steps=20,
            save_steps=args.save_steps,
            save_total_limit=2,
            bf16=profile["bf16"],
            fp16=not profile["bf16"],
            gradient_checkpointing=True,
            optim="paged_adamw_8bit" if profile["load_in_4bit"] else "adamw_torch",
            report_to="none",
        )
        import inspect

        config_cls = DPOConfig if use_dpo else ORPOConfig
        trainer_cls = DPOTrainer if use_dpo else ORPOTrainer
        valid_cfg_params = set(inspect.signature(config_cls.__init__).parameters.keys())
        filtered_kwargs = {k: v for k, v in common_kwargs.items() if k in valid_cfg_params}
        cfg = config_cls(**filtered_kwargs)

        trainer_params = set(inspect.signature(trainer_cls.__init__).parameters.keys())
        trainer_kwargs = dict(
            model=model,
            args=cfg,
            train_dataset=ds,
            peft_config=lora_cfg,
        )
        if use_dpo and "ref_model" in trainer_params:
            trainer_kwargs["ref_model"] = None
        if "processing_class" in trainer_params:
            trainer_kwargs["processing_class"] = tokenizer
        elif "tokenizer" in trainer_params:
            trainer_kwargs["tokenizer"] = tokenizer
        trainer = trainer_cls(**trainer_kwargs)

    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(args.output_dir))
    tokenizer.save_pretrained(str(args.output_dir))


if __name__ == "__main__":
    main()
