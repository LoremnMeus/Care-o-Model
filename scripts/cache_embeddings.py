import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from careo.encoders.qwen import QwenTextEncoder


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--texts", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default=str(ROOT / "models" / "Qwen2.5-1.5B"))
    args = parser.parse_args()
    encoder = QwenTextEncoder(model_name=args.model, local_dir=args.model, freeze=True)
    encoder.eval()
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    lines = [line.strip() for line in args.texts.read_text(encoding="utf-8").splitlines() if line.strip()]
    encoded = tokenizer(lines, padding=True, truncation=True, max_length=256, return_tensors="pt")
    with torch.no_grad():
        features = encoder(encoded["input_ids"], encoded["attention_mask"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"text": lines, "embedding": features.cpu()}, args.output)
    print(args.output, tuple(features.shape))


if __name__ == "__main__":
    main()
