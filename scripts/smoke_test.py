import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch

from careo.config import load_yaml
from careo.data.synthetic import SyntheticClinic
from careo.encoders.qwen import QwenTextEncoder
from careo.models.build import build_dual, parameter_report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/model_v1.yaml")
    parser.add_argument("--backbone", action="store_true")
    args = parser.parse_args()
    model_cfg = load_yaml(args.config)["model"]
    if args.backbone:
        model_cfg["backbone"]["enabled"] = True
    observation = model_cfg["observation"]
    clinic = SyntheticClinic(
        n_cont=observation["num_continuous"],
        n_bin=observation["num_binary"],
        n_ord=observation["num_ordinal"],
        ordinal_classes=observation["ordinal_classes"],
        seed=0,
    )
    model = build_dual(model_cfg)
    batch = clinic.sample_batch(2, prefix_len=2, heldout=2)
    loss = model.compute_patient_loss(batch).loss
    loss.backward()
    print(parameter_report(model))
    print("patient_loss", float(loss.detach()))
    if args.backbone:
        from transformers import AutoTokenizer

        local = str(ROOT / model_cfg["backbone"]["local_dir"])
        tokenizer = AutoTokenizer.from_pretrained(local, local_files_only=True)
        encoded = tokenizer(["晨僵三个月，伴多关节肿痛。"], return_tensors="pt")
        encoder = model.patient_world.representation.qwen
        assert isinstance(encoder, QwenTextEncoder)
        with torch.no_grad():
            feature = encoder(encoded["input_ids"], encoded["attention_mask"])
        print("text_feature", tuple(feature.shape), feature.dtype)


if __name__ == "__main__":
    main()
