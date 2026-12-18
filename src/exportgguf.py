from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from datasetbuilder import SYSTEM_PROMPT_URDU


def build_ollama_modelfile(gguf_filename: str, system_prompt: str = SYSTEM_PROMPT_URDU) -> str:
    return (
        f"FROM ./{gguf_filename}\n"
        'TEMPLATE """{{- if .System }}<|im_start|>system\n'
        "{{ .System }}<|im_end|>\n"
        "{{- end }}<|im_start|>user\n"
        "{{ .Prompt }}<|im_end|>\n"
        "<|im_start|>assistant\n"
        '{{ .Response }}<|im_end|>"""\n'
        'PARAMETER stop "<|im_start|>"\n'
        'PARAMETER stop "<|im_end|>"\n'
        'PARAMETER stop "<|endoftext|>"\n'
        "PARAMETER repeat_penalty 1.18\n"
        "PARAMETER temperature 0.6\n"
        "PARAMETER top_p 0.9\n"
        f'SYSTEM """{system_prompt}"""\n'
    )


def render_gguf_readme(
    hub_id: str,
    files: list[str],
    used_imatrix: bool,
    base_model: str = "Asadbuilds/Bayaan-3B",
) -> str:
    rows = "\n".join(f"- `{name}`" for name in files)
    cal_note = (
        "Quantized using a Nastaliq Urdu + English importance matrix (`imatrix`) for high 4-bit Urdu fidelity."
        if used_imatrix
        else "Standard GGUF quantization."
    )
    return f"""---
language:
- ur
- en
license: apache-2.0
base_model: {base_model}
tags:
- gguf
- imatrix
- ollama
- urdu
- nastaliq
- {base_model.split("/")[-1].lower()}
---

# {hub_id.split("/")[-1]}

Quantized GGUF weights for **{base_model.split("/")[-1]}** (`{base_model}`), trained on **Ganjina-Urdu** (`Asadbuilds/GanjinaUrdu`). {cal_note}

## Run Locally with Ollama

```bash
ollama run hf.co/{hub_id}:Q4_K_M
```

## Available Files

{rows}
"""


def ensure_llama_cpp(llama_cpp_dir: Path) -> tuple[Path, Path]:
    if not llama_cpp_dir.exists():
        subprocess.run(
            ["git", "clone", "https://github.com/ggml-org/llama.cpp.git", str(llama_cpp_dir)],
            check=True,
        )
    quantize_bin = llama_cpp_dir / "build" / "bin" / "llama-quantize"
    imatrix_bin = llama_cpp_dir / "build" / "bin" / "llama-imatrix"
    if not quantize_bin.exists() or not imatrix_bin.exists():
        subprocess.run(
            ["cmake", "-B", str(llama_cpp_dir / "build"), str(llama_cpp_dir)],
            check=True,
        )
        subprocess.run(
            [
                "cmake",
                "--build",
                str(llama_cpp_dir / "build"),
                "--config",
                "Release",
                "--target",
                "llama-quantize",
                "llama-imatrix",
                "-j4",
            ],
            check=True,
        )
    return quantize_bin, imatrix_bin


def main() -> None:
    parser = argparse.ArgumentParser(description="Export Bayaan-3B to imatrix GGUF and Ollama Modelfile.")
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--calibration-file", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("output/bayaan-gguf"))
    parser.add_argument("--quantizations", nargs="+", default=["IQ4_XS", "Q4_K_M", "Q5_K_M", "Q8_0"])
    parser.add_argument("--llama-cpp-dir", type=Path, default=Path("/content/llama-cpp"))
    parser.add_argument("--push-to-hub", action="store_true")
    parser.add_argument("--hub-id", default="Asadbuilds/Bayaan-3B-GGUF")
    parser.add_argument("--base-model", default="Asadbuilds/Bayaan-3B")
    parser.add_argument("--model-prefix", default=None)
    args = parser.parse_args()

    prefix = args.model_prefix or args.hub_id.split("/")[-1].lower().replace("-gguf", "")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    quantize_bin, imatrix_bin = ensure_llama_cpp(args.llama_cpp_dir)

    f16_path = args.output_dir / f"{prefix}-f16.gguf"
    subprocess.run(
        [
            sys.executable,
            str(args.llama_cpp_dir / "convert_hf_to_gguf.py"),
            str(args.model_dir),
            "--outfile",
            str(f16_path),
            "--outtype",
            "f16",
        ],
        check=True,
    )

    imatrix_path = args.output_dir / "imatrix.dat"
    used_imatrix = False
    if args.calibration_file and args.calibration_file.exists():
        subprocess.run(
            [
                str(imatrix_bin),
                "-m",
                str(f16_path),
                "-f",
                str(args.calibration_file),
                "-o",
                str(imatrix_path),
                "--chunks",
                "100",
            ],
            check=True,
        )
        used_imatrix = imatrix_path.exists()

    generated: list[str] = []
    for quant in args.quantizations:
        q_name = f"{prefix}-{quant.lower()}.gguf"
        q_path = args.output_dir / q_name
        cmd = [str(quantize_bin)]
        if used_imatrix:
            cmd.extend(["--imatrix", str(imatrix_path)])
        cmd.extend([str(f16_path), str(q_path), quant])
        subprocess.run(cmd, check=True)
        generated.append(q_name)

    f16_path.unlink(missing_ok=True)
    default_name = f"{prefix}-q4_k_m.gguf"
    default_gguf = default_name if default_name in generated else (generated[0] if generated else default_name)
    (args.output_dir / "Modelfile").write_text(
        build_ollama_modelfile(default_gguf), encoding="utf-8"
    )
    (args.output_dir / "README.md").write_text(
        render_gguf_readme(args.hub_id, generated, used_imatrix, base_model=args.base_model),
        encoding="utf-8",
    )
    print(f"Exported GGUF files (imatrix={used_imatrix}) -> {args.output_dir}: {generated}")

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
            commit_message="Publish Bayaan-3B imatrix GGUF quantizations and Ollama Modelfile",
        )
        print(f"Uploaded -> https://huggingface.co/{args.hub_id}")


if __name__ == "__main__":
    main()
