import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch

from careo.data.synthetic import SyntheticClinic
from careo.models.build import build_dual
from careo.training.acceptance import _clinical_accuracy, _score_patient, _sibling_mse
from careo.training.checkpoint import load_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="runs/synthetic_v1/checkpoint.pt")
    args = parser.parse_args()
    try:
        payload = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    except TypeError:
        payload = torch.load(args.checkpoint, map_location="cpu")
    model_cfg = payload["config"]["model"]
    training = payload["config"]["training"]
    observation = model_cfg["observation"]
    clinic = SyntheticClinic(
        n_cont=observation["num_continuous"],
        n_bin=observation["num_binary"],
        n_ord=observation["num_ordinal"],
        n_factors=int(training["n_factors"]),
        ordinal_classes=observation["ordinal_classes"],
        seed=int(training["seed"]),
    ).fork_eval()
    model = build_dual(model_cfg).to(training["device"])
    load_checkpoint(args.checkpoint, model, restore_rng=False)
    model.eval()
    report = _score_patient(model, clinic, training, batches=4)
    mse_with, mse_without, calibration = _sibling_mse(model, clinic, training["device"])
    report.update(
        {
            "sibling_mse_with_evidence": mse_with,
            "sibling_mse_without_evidence": mse_without,
            "clinical_accuracy": _clinical_accuracy(model, clinic, training, batches=4),
            **{f"calibration_{key}": value for key, value in calibration.items()},
        }
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
