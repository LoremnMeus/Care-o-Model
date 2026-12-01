import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import torch

from careo.config import load_yaml
from careo.data.synthetic import SyntheticClinic
from careo.models.build import build_dual, parameter_report
from careo.training.acceptance import _score_patient, learning_report, run_structural
from careo.training.checkpoint import save_checkpoint
from careo.training.train_cwm import train_clinical
from careo.training.train_pwm import train_patient


def main() -> None:
    payload = load_yaml(ROOT / "configs" / "training" / "synthetic_v1.yaml")
    model_cfg = load_yaml(payload["model_config"])["model"]
    training = payload["training"]
    torch.manual_seed(int(training["seed"]))
    np.random.seed(int(training["seed"]))
    observation = model_cfg["observation"]
    clinic = SyntheticClinic(
        n_cont=observation["num_continuous"],
        n_bin=observation["num_binary"],
        n_ord=observation["num_ordinal"],
        n_factors=int(training["n_factors"]),
        ordinal_classes=observation["ordinal_classes"],
        seed=int(training["seed"]),
    )

    def rebuild():
        return build_dual(model_cfg)

    model = rebuild().to(training["device"])
    counts = parameter_report(model)
    print("parameters", counts)
    if not 8_000_000 <= counts["trainable"] <= 45_000_000:
        raise SystemExit(f"可训练参数量不在 V1 预期范围: {counts}")
    run_structural(model, model_cfg, clinic, training["device"], ROOT / "runs" / "stage1_structural", rebuild)
    model = rebuild().to(training["device"])
    before = _score_patient(model, clinic.fork_eval(), training, batches=4)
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
    report = learning_report(model, clinic.fork_eval(), training, before)
    report_path = ROOT / "runs" / "synthetic_v1" / "report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
