import json
from pathlib import Path

import pytest
import torch

from careo.config import load_yaml
from careo.data.adapters.trajectory_json import trajectory_from_dict
from careo.data.collator import collate_trajectories
from careo.data.dataset import SyntheticTrajectoryDataset
from careo.data.synthetic import SyntheticClinic
from careo.decision.interfaces import DispositionEvaluator
from careo.encoders.vision import VisionEncoder
from careo.models.build import build_dual
from careo.schemas.trajectory import Trajectory
from careo.training.acceptance import _clinical_accuracy, run_structural
from careo.training.train_pwm import train_patient

ROOT = Path(__file__).resolve().parents[1]


def debug_bundle():
    model_cfg = load_yaml(ROOT / "configs" / "model_debug.yaml")["model"]
    clinic = SyntheticClinic(
        n_cont=model_cfg["observation"]["num_continuous"],
        n_bin=model_cfg["observation"]["num_binary"],
        n_ord=model_cfg["observation"]["num_ordinal"],
        n_factors=4,
        ordinal_classes=model_cfg["observation"]["ordinal_classes"],
        seed=3,
    )
    model = build_dual(model_cfg)
    return model_cfg, clinic, model


def test_schema_and_reserved_interfaces():
    payload = json.loads((ROOT / "examples" / "synthetic_trajectory.json").read_text(encoding="utf-8"))
    trajectory = trajectory_from_dict(payload)
    assert trajectory.steps[0].action.target == "morning_stiffness"
    with pytest.raises(ValueError):
        Trajectory("p", "e", "ukb_cross_section", trajectory.steps)
    with pytest.raises(NotImplementedError):
        DispositionEvaluator().evaluate(None, None, None)
    with pytest.raises(ValueError):
        VisionEncoder(4, 4)(torch.zeros(1, 3, 8, 8))


def test_collator_and_dataset():
    clinic = SyntheticClinic(n_cont=4, n_bin=2, n_ord=0, n_factors=2, seed=1)
    dataset = SyntheticTrajectoryDataset(clinic, length=2, prefix_len=2, heldout=1)
    batch = collate_trajectories([dataset[0], dataset[1]])
    assert batch["action_target"].shape[0] == 2


def test_clinical_accuracy_indexing():
    model_cfg, clinic, model = debug_bundle()
    training = {"batch_size": 4, "prefix_len": 3, "heldout_queries": 2, "device": "cpu"}
    score = _clinical_accuracy(model, clinic, training, batches=1)
    assert 0.0 <= score <= 1.0


def test_structural_acceptance(tmp_path):
    model_cfg, clinic, model = debug_bundle()

    def rebuild():
        return build_dual(model_cfg)

    run_structural(model, model_cfg, clinic, "cpu", tmp_path, rebuild)


def test_debug_loss_decreases():
    model_cfg, clinic, model = debug_bundle()
    training = {
        "batch_size": 16,
        "prefix_len": 3,
        "heldout_queries": 3,
        "device": "cpu",
        "lr": 1e-3,
        "weight_decay": 0.0,
        "grad_clip": 1.0,
        "patient_steps": 40,
        "log_every": 39,
    }
    history = train_patient(model, clinic, training)
    early = sum(item["loss"] for item in history[:5]) / 5
    late = sum(item["loss"] for item in history[-5:]) / 5
    assert late < early * 0.95, f"debug 训练损失没有下降: {early:.4f} -> {late:.4f}"
