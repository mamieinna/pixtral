from unsloth import FastVisionModel
from transformers import AutoProcessor
from PIL import Image
import torch
import argparse
from pathlib import Path

MODEL_ID = "./pixtral-4bit"
#MODEL_ID = "./pixtral_model_files"

# Load once
processor = AutoProcessor.from_pretrained(MODEL_ID)
model, tokenizer = FastVisionModel.from_pretrained(
    MODEL_ID,
    load_in_4bit=True,
    device_map="auto",
)
model.eval()

def resolve_image_path(p: str) -> Path:
    """small helper func for the path checking"""
    path = Path(p)
    if path.is_file():
        return path
    
    root = Path("/mnt/data-disk/pixtral")
    cand = (root / p).resolve()
    if cand.is_file():
        return cand
    raise FileNotFoundError(f"Image not found: {p} (also tried {cand})")

def extract_text_option_b(image_path: str,
                          question: str = "Extract the text in this image",
                          max_new_tokens: int = 256) -> str:
    """
    Use chat template.
    """
    image = Image.open(resolve_image_path(image_path)).convert("RGB")

    messages = [{
        "role": "user",
        "content": [
            {"type": "text", "text": question},
            {"type": "image"},
        ],
    }]

    if not hasattr(processor, "apply_chat_template"):
        raise RuntimeError("This processor has no chat template; Option B requires it.")

    chat_text = processor.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=False,
    )

    inputs = processor(
        text=[chat_text],
        images=[image],
        return_tensors="pt",
    ).to(model.device)

    # Work around cache bug in some transformers/unsloth combos
    with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, use_cache=False)

    return tokenizer.batch_decode(out, skip_special_tokens=True)[0].strip()

def main():
    parser = argparse.ArgumentParser(description="Pixtral OCR (Option B, chat template)")
    parser.add_argument("--image", required=True, help="Path to image file")
    parser.add_argument("--question", default="Extract the text in this image",
                        help="Plain question (no <image> token)")
    parser.add_argument("--max_new_tokens", type=int, default=256)
    args = parser.parse_args()

    text = extract_text_option_b(
        image_path=args.image,
        question=args.question,
        max_new_tokens=args.max_new_tokens,
    )

    print("\n=== Extracted OCR Text ===\n")
    print(text)
# python ocrimage.py --image "004BC09243030057/CRL1.png" --question "You will receive an image of a document that contains important financial information, including debit account numbers and fee account numbers. Your task is to locate and extract the complete 14-digit account numbers precisely, without any alteration, trimming, or collapsing of digits."  --max_new_tokens 1024
if __name__ == "__main__":
    main()