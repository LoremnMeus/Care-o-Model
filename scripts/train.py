import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import torch

from careo.config import load_yaml
from careo.data.synthetic import SyntheticClinic
from careo.models.build import build_dual, parameter_report
from careo.training.checkpoint import save_checkpoint
from careo.training.train_cwm import train_clinical
from careo.training.train_pwm import train_patient


def load_run(path: str):
    payload = load_yaml(path)
    model_cfg = load_yaml(payload["model_config"])["model"]
    return model_cfg, payload["training"]


def make_clinic(model_cfg, training) -> SyntheticClinic:
    observation = model_cfg["observation"]
    return SyntheticClinic(
        n_cont=observation["num_continuous"],
        n_bin=observation["num_binary"],
        n_ord=observation["num_ordinal"],
        n_factors=int(training["n_factors"]),
        ordinal_classes=observation["ordinal_classes"],
        seed=int(training["seed"]),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/training/synthetic_v1.yaml")
    parser.add_argument("--patient-steps", type=int, default=None)
    parser.add_argument("--clinical-steps", type=int, default=None)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()
    model_cfg, training = load_run(args.config)
    if args.patient_steps is not None:
        training["patient_steps"] = args.patient_steps
    if args.clinical_steps is not None:
        training["clinical_steps"] = args.clinical_steps
    if args.device is not None:
        training["device"] = args.device
    torch.manual_seed(int(training["seed"]))
    np.random.seed(int(training["seed"]))
    clinic = make_clinic(model_cfg, training)
    model = build_dual(model_cfg).to(training["device"])
    print(parameter_report(model))
    train_patient(model, clinic, training)
    train_clinical(model, clinic, training)
    patient_optimizer = training.pop("_patient_optimizer")
    clinical_optimizer = training.pop("_clinical_optimizer")
    save_checkpoint(
        training["checkpoint"],
        model,
        step=int(training["patient_steps"]) + int(training["clinical_steps"]),
        config={"model": model_cfg, "training": training},
        patient_optimizer=patient_optimizer,
        clinical_optimizer=clinical_optimizer,
        clinic_rng=clinic.rng,
    )
    print(training["checkpoint"])


if __name__ == "__main__":
    main()
