import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import torch
from torch.optim import AdamW

from careo.config import load_yaml
from careo.data.real_batch import move_batch
from careo.training.real_pretrain import build_real_model, concept_nll, prepare_real_data, trainable_parameters


def main() -> None:
    parser = argparse.ArgumentParser(description="同期预训练的数据准备和一步训练计时")
    parser.add_argument("--config", default="configs/training/real_masked_v1.yaml")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--precision", default="fp32")
    parser.add_argument("--sampler", choices=("vector", "loop"), default="vector")
    parser.add_argument("--layout", choices=("fixed", "compact"), default="fixed")
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--resident", action="store_true")
    args = parser.parse_args()
    payload = load_yaml(ROOT / args.config)
    model_cfg = load_yaml(ROOT / payload["model_config"])["model"]
    training = payload["training"]
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("当前解释器看不到 CUDA")
    prepared = prepare_real_data(payload["data_root"])
    prepared["batcher"].layout = args.layout
    if args.resident:
        prepared["batcher"].pin_matrices(device)
    model = build_real_model(model_cfg, prepared["contract"]).to(device)
    model.train()
    optimizer = AdamW(trainable_parameters(model), lr=float(training["lr"]), weight_decay=float(training["weight_decay"]))
    rows = np.flatnonzero(prepared["batcher"].store.rows("train") & prepared["batcher"].eligible["random"])
    rng = np.random.default_rng(0)
    prepare_times = []
    step_times = []
    for step in range(args.warmup + args.steps):
        started = time.perf_counter()
        batch = prepared["batcher"].sample_batch(
            rows[step * int(training["batch_size"]) : (step + 1) * int(training["batch_size"])],
            rng,
            task_weights=training["tasks"],
            queries=int(training["queries"]),
            hide_ratio_min=float(training["hide_ratio_min"]),
            hide_ratio_max=float(training["hide_ratio_max"]),
            layout=args.layout,
            sampler=args.sampler,
        )
        prepare_times.append(time.perf_counter() - started)
        moved = move_batch(batch, device)
        if device.type == "cuda":
            torch.cuda.synchronize()
        started = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        amp = device.type == "cuda" and args.precision == "bf16"
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
            loss = concept_nll(model, moved)
        loss.backward()
        optimizer.step()
        if device.type == "cuda":
            torch.cuda.synchronize()
        step_times.append(time.perf_counter() - started)
        last_loss = float(loss.detach())
    prepare_times = prepare_times[args.warmup :]
    step_times = step_times[args.warmup :]
    result = {
        "device": args.device,
        "precision": args.precision,
        "sampler": args.sampler,
        "layout": args.layout,
        "resident": args.resident,
        "steps": args.steps,
        "prepare_seconds": float(np.mean(prepare_times)),
        "model_seconds": float(np.mean(step_times)),
        "visits_per_second": float(training["batch_size"] / (np.mean(prepare_times) + np.mean(step_times))),
        "last_loss": last_loss,
    }
    if device.type == "cuda":
        result["peak_memory_mb"] = torch.cuda.max_memory_allocated() / (1024 ** 2)
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
