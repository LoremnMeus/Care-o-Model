import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import torch

from careo.config import load_yaml
from careo.training.real_pretrain import build_real_model, concept_nll, prepare_real_data
from careo.data.real_batch import move_batch

GROUPS = (
    "representation.numeric",
    "representation.fusion",
    "rssm.recurrent",
    "rssm.posterior_net",
    "rssm.prior_net",
    "representation.action",
    "obs_head",
    "concept_head",
)


def main() -> None:
    parser = argparse.ArgumentParser(description="统计一次真实 batch 上各模块是否获得梯度")
    parser.add_argument("--config", default="configs/training/real_masked_v1.yaml")
    args = parser.parse_args()
    payload = load_yaml(ROOT / args.config)
    model_cfg = load_yaml(ROOT / payload["model_config"])["model"]
    training = payload["training"]
    prepared = prepare_real_data(payload["data_root"])
    model = build_real_model(model_cfg, prepared["contract"])
    model.train()
    rows = np.flatnonzero(prepared["batcher"].store.rows("train") & prepared["batcher"].eligible["random"])
    batch = move_batch(
        prepared["batcher"].sample_batch(
            rows[: int(training["batch_size"])],
            np.random.default_rng(0),
            task_weights=training["tasks"],
            queries=int(training["queries"]),
            hide_ratio_min=float(training["hide_ratio_min"]),
            hide_ratio_max=float(training["hide_ratio_max"]),
        ),
        torch.device("cpu"),
    )
    from torch.optim import AdamW

    from careo.training.real_pretrain import trainable_parameters

    optimizer = AdamW(trainable_parameters(model), lr=1e-4)
    for step in (1, 2, 3):
        optimizer.zero_grad(set_to_none=True)
        loss = concept_nll(model, batch)
        loss.backward()
        print(f"step {step} loss {float(loss.detach()):.4f}")
        print("group\tparameters\twith_grad\tgrad_norm")
        named = list(model.named_parameters())
        for group in GROUPS:
            chosen = [(name, parameter) for name, parameter in named if group in name]
            with_grad = [
                parameter
                for _, parameter in chosen
                if parameter.grad is not None and float(parameter.grad.detach().norm()) > 0
            ]
            norm = sum(float(parameter.grad.detach().norm() ** 2) for parameter in with_grad)
            print(f"{group}\t{len(chosen)}\t{len(with_grad)}\t{norm ** 0.5:.4e}")
        optimizer.step()


if __name__ == "__main__":
    main()
