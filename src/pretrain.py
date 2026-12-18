from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any


def select_gpu_training_profile(vram_gb: float) -> dict[str, Any]:
    if vram_gb >= 35.0:
        return {
            "profile": "a100",
            "batch_size": 4,
            "grad_accum": 8,
            "max_seq_len": 2048,
            "bf16": True,
            "load_in_4bit": False,
        }
    if vram_gb >= 20.0:
        return {
            "profile": "l4",
            "batch_size": 2,
            "grad_accum": 16,
            "max_seq_len": 2048,
            "bf16": True,
            "load_in_4bit": True,
        }
    return {
        "profile": "t4",
        "batch_size": 1,
        "grad_accum": 32,
        "max_seq_len": 1024,
        "bf16": False,
        "load_in_4bit": True,
    }


def detect_gpu_vram_gb() -> float:
    import torch

    if not torch.cuda.is_available():
        return 0.0
    props = torch.cuda.get_device_properties(0)
    return float(props.total_memory) / (1024.0**3)


def run_embedding_warmup(
    model: Any,
    tokenizer: Any,
    dataset: Any,
    max_seq_len: int,
    steps: int,
    batch_size: int,
    grad_accum: int,
    bf16: bool,
    output_dir: Path,
) -> Any:
    from trl import SFTConfig, SFTTrainer

    for name, param in model.named_parameters():
        param.requires_grad = ("embed_tokens" in name) or ("lm_head" in name)

    warmup_cfg = SFTConfig(
        output_dir=str(output_dir / "embed-warmup"),
        dataset_text_field="text",
        max_length=max_seq_len,
        packing=True,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=grad_accum,
        learning_rate=5e-4,
        lr_scheduler_type="cosine",
        warmup_steps=max(1, int(steps * 0.1)),
        max_steps=steps,
        logging_steps=25,
        save_strategy="no",
        bf16=bf16,
        fp16=not bf16,
        report_to="none",
    )
    trainer = SFTTrainer(
        model=model,
        args=warmup_cfg,
        train_dataset=dataset,
        processing_class=tokenizer,
    )
    print(f"Running {steps}-step embedding warmup (frozen transformer blocks)...")
    trainer.train()

    for param in model.parameters():
        param.requires_grad = True
    return model


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Bayaan-3B Stage 1A (CPT) or Stage 1B (Heritage Annealing)."
    )
    parser.add_argument("--base-model", default="Qwen/Qwen2.5-3B")
    parser.add_argument("--train-jsonl", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("output/bayaan-cpt"))
    parser.add_argument("--merge-output-dir", type=Path, default=None)
    parser.add_argument("--stage-name", choices=("cpt", "anneal"), default="cpt")
    parser.add_argument("--warmup-embed-steps", type=int, default=150)
    parser.add_argument("--max-steps", type=int, default=1200)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--lora-r", type=int, default=64)
    parser.add_argument("--no-save-embeddings", action="store_true")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--grad-accum", type=int, default=None)
    parser.add_argument("--save-steps", type=int, default=250)
    parser.add_argument("--resume-from-checkpoint", default=None)
    args = parser.parse_args()

    import torch
    from datasets import load_dataset
    from peft import LoraConfig, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import SFTConfig, SFTTrainer

    vram_gb = detect_gpu_vram_gb()
    profile = select_gpu_training_profile(vram_gb)
    if args.batch_size is not None:
        profile["batch_size"] = args.batch_size
    if args.grad_accum is not None:
        profile["grad_accum"] = args.grad_accum
    lr = args.lr if args.lr is not None else (1e-4 if args.stage_name == "cpt" else 3e-5)
    lr_scheduler = "constant_with_warmup" if args.stage_name == "cpt" else "cosine"
    print(f"Detected GPU VRAM: {vram_gb:.1f} GB -> using profile: {profile}")

    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    ds = load_dataset("json", data_files=str(args.train_jsonl), split="train")

    if args.stage_name == "cpt" and args.warmup_embed_steps > 0 and not args.resume_from_checkpoint:
        warmup_model = AutoModelForCausalLM.from_pretrained(
            args.base_model,
            torch_dtype=torch.bfloat16 if profile["bf16"] else torch.float16,
            attn_implementation="sdpa",
            device_map="auto",
        )
        warmup_model = run_embedding_warmup(
            model=warmup_model,
            tokenizer=tokenizer,
            dataset=ds,
            max_seq_len=profile["max_seq_len"],
            steps=args.warmup_embed_steps,
            batch_size=profile["batch_size"],
            grad_accum=profile["grad_accum"],
            bf16=profile["bf16"],
            output_dir=args.output_dir,
        )
        warmed_dir = args.output_dir / "warmed-base"
        warmed_dir.mkdir(parents=True, exist_ok=True)
        warmup_model.save_pretrained(str(warmed_dir), safe_serialization=True)
        tokenizer.save_pretrained(str(warmed_dir))
        del warmup_model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        model_source = str(warmed_dir)
    else:
        model_source = args.base_model

    quant_cfg = None
    if profile["load_in_4bit"]:
        quant_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16 if profile["bf16"] else torch.float16,
            bnb_4bit_use_double_quant=True,
        )

    model = AutoModelForCausalLM.from_pretrained(
        model_source,
        quantization_config=quant_cfg,
        torch_dtype=torch.bfloat16 if profile["bf16"] else torch.float16,
        attn_implementation="sdpa",
        device_map="auto",
    )
    if profile["load_in_4bit"]:
        model = prepare_model_for_kbit_training(model)

    modules_to_save = (
        None if (profile["load_in_4bit"] or args.no_save_embeddings) else ["embed_tokens", "lm_head"]
    )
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
        modules_to_save=modules_to_save,
        ensure_weight_tying=bool(modules_to_save),
    )

    train_cfg = SFTConfig(
        output_dir=str(args.output_dir),
        dataset_text_field="text",
        max_length=profile["max_seq_len"],
        packing=True,
        per_device_train_batch_size=profile["batch_size"],
        gradient_accumulation_steps=profile["grad_accum"],
        learning_rate=lr,
        lr_scheduler_type=lr_scheduler,
        warmup_steps=max(1, int(args.max_steps * 0.05)),
        max_steps=args.max_steps,
        logging_steps=25,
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
        args=train_cfg,
        train_dataset=ds,
        processing_class=tokenizer,
        peft_config=lora_cfg,
    )
    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(args.output_dir))
    tokenizer.save_pretrained(str(args.output_dir))

    if args.merge_output_dir is not None:
        merged = trainer.model.merge_and_unload()
        args.merge_output_dir.mkdir(parents=True, exist_ok=True)
        merged.save_pretrained(str(args.merge_output_dir), safe_serialization=True)
        tokenizer.save_pretrained(str(args.merge_output_dir))
        print(f"Merged weights saved -> {args.merge_output_dir}")


if __name__ == "__main__":
    main()
