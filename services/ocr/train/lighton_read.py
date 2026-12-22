"""Read crops (crops.csv from annot_dataset.py) with LightOnOCR-3-4B, no prompt, greedy decoding.

    python lighton_read.py --crops artifacts/annot_crops_test --out reports/ocr/lighton_test.csv [--adapter DIR]
"""
import argparse
import csv
import re
import time
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

MODEL = "lightonai/LightOnOCR-3-4B"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--crops", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--adapter", default="")
    ap.add_argument("--min-side", type=int, default=96, help="upscale small crops (the model expects text-sized pictures)")
    a = ap.parse_args()
    processor = AutoProcessor.from_pretrained(MODEL)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(MODEL, dtype=torch.bfloat16, device_map="cuda").eval()
    if a.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, a.adapter).eval()
    rows = list(csv.DictReader(open(Path(a.crops) / "crops.csv", encoding="utf-8-sig")))
    out = []
    started = time.perf_counter()
    for i, r in enumerate(rows):
        image = Image.open(Path(a.crops) / r["image"]).convert("RGB")
        scale = max(1.0, a.min_side / min(image.size))
        if scale > 1:
            image = image.resize((int(image.width * scale), int(image.height * scale)), Image.BICUBIC)
        messages = [{"role": "user", "content": [{"type": "image", "image": image}]}]
        inputs = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt", enable_thinking=False).to(model.device)
        inputs = {k: (v.to(torch.bfloat16) if v.dtype.is_floating_point else v) for k, v in inputs.items()}
        with torch.inference_mode():
            gen = model.generate(**inputs, max_new_tokens=48, do_sample=False)
        text = processor.decode(gen[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        out.append({**r, "pred": re.sub(r"\s+", " ", text)})
        if i % 20 == 0:
            print(i, len(rows), f"{time.perf_counter() - started:.0f}s", r["text"], "->", out[-1]["pred"], flush=True)
    with open(a.out, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    print("done", len(out), f"{time.perf_counter() - started:.0f}s")


if __name__ == "__main__":
    main()
