# Google Colab Pro Runner Guide (`Bayaan-3B`)

Run on **Colab Pro A100 (40GB, ~4.5 to 6 hours total)** or **L4 (22.5GB, ~8 to 11 hours total)**.

Before Step 6 uploads, ensure `HF_TOKEN` in Colab Secrets has **Write** permission for model repositories under `Asadbuilds` (or pre-create `Asadbuilds/Bayaan-3B` and `Asadbuilds/Bayaan-3B-GGUF` on Hugging Face).

---

## Cell 1: Mount Drive, Clone Repo, and Verify Tests

```python
from google.colab import drive
drive.mount("/content/drive")

%cd /content
!rm -rf /content/Bayaan
!git clone https://github.com/AsadFSD/Bayaan-3B.git /content/Bayaan
!pip install -q torch transformers peft trl datasets accelerate bitsandbytes huggingface_hub sentencepiece protobuf
%cd /content/Bayaan
!python3 -B -m unittest discover -s tests -v
```

---

## Cell 2: Load `HF_TOKEN`

```python
import os
from google.colab import userdata

os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")
assert os.environ["HF_TOKEN"], "Missing HF_TOKEN in Colab Secrets"
print("HF_TOKEN loaded.")
```

---

## Cell 3: Step 0 - Surgical `+8k` Nastaliq Vocab Expansion & Round-Trip Gate

```python
!python3 -B src/vocabexpand.py \
  --base-model Qwen/Qwen2.5-3B \
  --urdu-tokenizer Asadbuilds/GanjinaUrdu \
  --max-new-tokens 8000 \
  --output-dir /content/drive/MyDrive/bayaan-3b/base-expanded
```

---

## Cell 4: Build Stage 1A, 1B, 2, 3 Datasets + `imatrix` Calibration Text

```python
!python3 -B src/datasetbuilder.py \
  --stage all \
  --output-dir /content/drive/MyDrive/bayaan-3b/data \
  --cpt-docs 60000 \
  --anneal-docs 25000 \
  --sft-docs 18000 \
  --orpo-docs 4000
```

---

## Cell 5: Stage 1A (WSD Stable CPT + 150-Step Embedding Warmup) & Stage 1B (Heritage Annealing)

```python
!python3 -B src/pretrain.py \
  --base-model /content/drive/MyDrive/bayaan-3b/base-expanded \
  --train-jsonl /content/drive/MyDrive/bayaan-3b/data/cpt-train.jsonl \
  --output-dir /content/drive/MyDrive/bayaan-3b/stage1a-cpt \
  --merge-output-dir /content/drive/MyDrive/bayaan-3b/stage1a-merged \
  --stage-name cpt \
  --warmup-embed-steps 150 \
  --max-steps 1200 \
  --save-steps 250

!python3 -B src/pretrain.py \
  --base-model /content/drive/MyDrive/bayaan-3b/stage1a-merged \
  --train-jsonl /content/drive/MyDrive/bayaan-3b/data/anneal-train.jsonl \
  --output-dir /content/drive/MyDrive/bayaan-3b/stage1b-anneal \
  --merge-output-dir /content/drive/MyDrive/bayaan-3b/stage1b-merged \
  --stage-name anneal \
  --warmup-embed-steps 0 \
  --max-steps 400 \
  --save-steps 200
```

---

## Cell 6: Stage 2 (NEFTune SFT) + Stage 3 (ORPO Alignment) + Merge & Push `Asadbuilds/Bayaan-3B`

```python
!python3 -B src/instruct.py \
  --mode sft \
  --model-path /content/drive/MyDrive/bayaan-3b/stage1b-merged \
  --train-jsonl /content/drive/MyDrive/bayaan-3b/data/sft-train.jsonl \
  --output-dir /content/drive/MyDrive/bayaan-3b/stage2-sft \
  --max-steps 800 \
  --save-steps 200

!python3 -B src/instruct.py \
  --mode merge \
  --model-path /content/drive/MyDrive/bayaan-3b/stage2-sft \
  --output-dir /content/drive/MyDrive/bayaan-3b/stage2-merged

!python3 -B src/instruct.py \
  --mode orpo \
  --model-path /content/drive/MyDrive/bayaan-3b/stage2-merged \
  --train-jsonl /content/drive/MyDrive/bayaan-3b/data/orpo-train.jsonl \
  --output-dir /content/drive/MyDrive/bayaan-3b/stage3-orpo \
  --max-steps 300 \
  --lr 1e-5 \
  --save-steps 150

!python3 -B src/instruct.py \
  --mode merge \
  --model-path /content/drive/MyDrive/bayaan-3b/stage3-orpo \
  --output-dir /content/drive/MyDrive/bayaan-3b/bayaan-3b-final \
  --push-to-hub \
  --hub-id Asadbuilds/Bayaan-3B
```

---

## Cell 7: 25-Prompt Stress Test + Benchmarks + Urdu-Calibrated `imatrix` GGUF Export

```python
!python3 -B src/evaluate.py \
  --model-path /content/drive/MyDrive/bayaan-3b/bayaan-3b-final \
  --baseline-model Qwen/Qwen2.5-3B-Instruct \
  --eval-docs 100 \
  --belebele-samples 200 \
  --output-json /content/drive/MyDrive/bayaan-3b/bayaan-eval-report.json

!python3 -B src/exportgguf.py \
  --model-dir /content/drive/MyDrive/bayaan-3b/bayaan-3b-final \
  --calibration-file /content/drive/MyDrive/bayaan-3b/data/imatrix-calibration.txt \
  --output-dir /content/drive/MyDrive/bayaan-3b/bayaan-gguf \
  --quantizations IQ4_XS Q4_K_M Q5_K_M Q8_0 \
  --push-to-hub \
  --hub-id Asadbuilds/Bayaan-3B-GGUF
```
