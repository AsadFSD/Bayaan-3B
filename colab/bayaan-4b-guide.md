# Bayaan-4B (`Qwen/Qwen3-4B-Instruct-2507`) Fast Colab Pro A100 Guide

This guide trains **Bayaan-4B** on top of `Qwen/Qwen3-4B-Instruct-2507` (`Apache-2.0`) in **~1.5 to 2 hours** on a Colab Pro A100 by:
- Reusing the dataset already built at `/content/drive/MyDrive/bayaan-3b/data/`
- Skipping embedding warmup and `modules_to_save` (`--no-save-embeddings`)
- Using `sdpa` attention with `--batch-size 8 --grad-accum 4`
- Baking `repetition_penalty=1.18` and `no_repeat_ngram_size=5` into `generation_config.json`

## Cell 1: Setup, Drive Mount & Auth

```python
import os
from google.colab import drive, userdata

drive.mount("/content/drive")

!rm -rf /content/Bayaan
!git clone https://github.com/AsadFSD/Bayaan-3B.git /content/Bayaan
%cd /content/Bayaan

!pip install -q -U transformers datasets accelerate peft trl bitsandbytes huggingface_hub safetensors sentencepiece

os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN").strip()
os.environ["HF_HUB_DISABLE_XET"] = "1"
```

## Cell 2: Stage 1 Fast Urdu Gold + Heritage CPT (~35 min)

```python
%cd /content/Bayaan

!python3 -B src/pretrain.py \
  --base-model Qwen/Qwen3-4B-Instruct-2507 \
  --train-jsonl /content/drive/MyDrive/bayaan-3b/data/anneal-train.jsonl \
  --output-dir /content/drive/MyDrive/bayaan-4b/stage1-cpt \
  --merge-output-dir /content/drive/MyDrive/bayaan-4b/stage1-merged \
  --stage-name anneal \
  --warmup-embed-steps 0 \
  --no-save-embeddings \
  --batch-size 8 \
  --grad-accum 4 \
  --lr 4e-5 \
  --lora-r 32 \
  --max-steps 300 \
  --save-steps 150
```

## Cell 3: Stage 2 Bilingual SFT + Merge (~35 min)

```python
%cd /content/Bayaan

!python3 -B src/instruct.py \
  --mode sft \
  --model-path /content/drive/MyDrive/bayaan-4b/stage1-merged \
  --train-jsonl /content/drive/MyDrive/bayaan-3b/data/sft-train.jsonl \
  --output-dir /content/drive/MyDrive/bayaan-4b/stage2-sft \
  --lora-r 32 \
  --batch-size 8 \
  --grad-accum 4 \
  --max-steps 400 \
  --save-steps 200

!python3 -B src/instruct.py \
  --mode merge \
  --model-path /content/drive/MyDrive/bayaan-4b/stage2-sft \
  --output-dir /content/drive/MyDrive/bayaan-4b/stage2-merged \
  --base-model-name Qwen/Qwen3-4B-Instruct-2507
```

## Cell 4: Stage 3 Anti-Loop & Script-Purity ORPO + Push (~25 min)

```python
%cd /content/Bayaan

!python3 -B src/instruct.py \
  --mode orpo \
  --model-path /content/drive/MyDrive/bayaan-4b/stage2-merged \
  --train-jsonl /content/drive/MyDrive/bayaan-3b/data/orpo-train.jsonl \
  --output-dir /content/drive/MyDrive/bayaan-4b/stage3-orpo \
  --lora-r 32 \
  --max-steps 150 \
  --lr 1e-5 \
  --save-steps 150

!python3 -B src/instruct.py \
  --mode merge \
  --model-path /content/drive/MyDrive/bayaan-4b/stage3-orpo \
  --output-dir /content/drive/MyDrive/bayaan-4b/bayaan-4b-final \
  --push-to-hub \
  --hub-id Asadbuilds/Bayaan-4B \
  --base-model-name Qwen/Qwen3-4B-Instruct-2507
```

## Cell 5: Evaluate Bayaan-4B vs Qwen3-4B-Instruct-2507 (~5 min)

```python
%cd /content/Bayaan

!python3 -B src/evaluate.py \
  --model-path /content/drive/MyDrive/bayaan-4b/bayaan-4b-final \
  --baseline-model Qwen/Qwen3-4B-Instruct-2507 \
  --eval-docs 100 \
  --belebele-samples 200 \
  --output-json /content/drive/MyDrive/bayaan-4b/bayaan-4b-eval-report.json
```

## Cell 6: Export & Push imatrix GGUF (~20 min)

```python
%cd /content/Bayaan

!python3 -B src/exportgguf.py \
  --model-dir /content/drive/MyDrive/bayaan-4b/bayaan-4b-final \
  --calibration-file /content/drive/MyDrive/bayaan-3b/data/imatrix-calibration.txt \
  --output-dir /content/drive/MyDrive/bayaan-4b/bayaan-4b-gguf \
  --quantizations IQ4_XS Q4_K_M Q5_K_M Q8_0 \
  --push-to-hub \
  --hub-id Asadbuilds/Bayaan-4B-GGUF \
  --base-model Asadbuilds/Bayaan-4B
```
