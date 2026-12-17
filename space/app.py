from __future__ import annotations

import os
import torch
import gradio as gr
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = os.environ.get("BAYAAN_MODEL_ID", "Asadbuilds/Bayaan-3B")
SYSTEM_PROMPT = (
    "آپ بیان-3B (Bayaan-3B) ہیں، ایک مددگار، درست اور فصیح اردو و انگریزی معاون۔ "
    "اردو میں جواب دیتے وقت معیاری نستعلیق املا اور واضح اسلوب اختیار کریں۔"
)

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
    device_map="auto",
)
model.eval()

NASTALIQ_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Noto+Nastaliq+Urdu:wght@400;600&display=swap');
.urdu-rtl textarea, .urdu-rtl .message {
    font-family: 'Noto Nastaliq Urdu', 'Jameel Noori Nastaleeq', serif;
    direction: rtl;
    text-align: right;
    line-height: 2.1;
}
"""


def respond(
    message: str,
    history: list[dict[str, str]],
    temperature: float,
    max_new_tokens: int,
) -> str:
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for item in history:
        messages.append({"role": item["role"], "content": item["content"]})
    messages.append({"role": "user", "content": message})

    prompt_text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer([prompt_text], return_tensors="pt").to(model.device)
    with torch.no_grad():
        generated = model.generate(
            **inputs,
            max_new_tokens=int(max_new_tokens),
            temperature=max(float(temperature), 0.01),
            do_sample=float(temperature) > 0.05,
            top_p=0.9,
            repetition_penalty=1.10,
            pad_token_id=tokenizer.eos_token_id,
        )
    reply = tokenizer.decode(
        generated[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True
    )
    return reply.strip()


with gr.Blocks(css=NASTALIQ_CSS, title="Bayaan-3B | بیان-3B") as demo:
    gr.Markdown("# Bayaan-3B (بیان-3B)\nOpen Bilingual Urdu-English LLM trained on Ganjina-Urdu.")
    with gr.Row():
        temp_slider = gr.Slider(0.0, 1.0, value=0.6, step=0.05, label="Temperature")
        tokens_slider = gr.Slider(64, 1024, value=384, step=32, label="Max New Tokens")
    gr.ChatInterface(
        fn=respond,
        type="messages",
        additional_inputs=[temp_slider, tokens_slider],
        examples=[
            ["اردو زبان کی تاریخ اور اہمیت پر ایک مختصر پیراگراف لکھیں۔", 0.6, 384],
            ["مرزا غالب کے اس شعر کی تشریح کریں: ہزاروں خواہشیں ایسی کہ ہر خواہش پہ دم نکلے۔", 0.6, 384],
            ["اس عبارت کی املا معیاری نستعلیق میں درست کریں: ميرے پاس ايك پاكستاني كھاتہ هے۔", 0.2, 256],
            ["Translate into natural Urdu: Open datasets preserve cultural heritage while powering modern AI.", 0.4, 256],
        ],
    )

if __name__ == "__main__":
    demo.launch()
