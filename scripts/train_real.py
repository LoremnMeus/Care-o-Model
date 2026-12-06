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
from careo.models.build import parameter_report
from careo.training.checkpoint import load_checkpoint, save_checkpoint
from careo.training.real_pretrain import (
    assert_model_capacity,
    build_real_model,
    concept_nll,
    prepare_real_data,
    run_steps,
    train_epoch,
    trainable_parameters,
)
from careo.data.real_batch import move_batch


def main() -> None:
    parser = argparse.ArgumentParser(description="华疗同期遮盖证据预训练")
    parser.add_argument("--config", default="configs/training/real_masked_v1.yaml")
    parser.add_argument("--stage", choices=("smoke", "overfit", "full", "all"), default="all")
    parser.add_argument("--resume", default="")
    parser.add_argument("--device", default="")
    args = parser.parse_args()
    payload = load_yaml(ROOT / args.config)
    model_cfg = load_yaml(ROOT / payload["model_config"])["model"]
    training = payload["training"]
    torch.set_num_threads(max(1, torch.get_num_threads()))
    torch.manual_seed(int(training["seed"]))
    np.random.seed(int(training["seed"]))
    prepared = prepare_real_data(payload["data_root"])
    assert_model_capacity(model_cfg, prepared["spec"], prepared["contract"])
    batcher = prepared["batcher"]
    batcher.layout = str(training.get("layout", "compact"))
    rows = _eligible_rows(batcher, "train")
    print(
        f"visits train/calib/test "
        f"{int(batcher.store.rows('train').sum())}/"
        f"{int(batcher.store.rows('calib').sum())}/"
        f"{int(batcher.store.rows('test').sum())} "
        f"eligible {len(rows)} targets {len(prepared['contract'].target_ids)}",
        flush=True,
    )
    if args.device:
        training["device"] = args.device
    if training.get("calibration"):
        model_cfg["observation"]["calibration"] = training["calibration"]
    device = torch.device(training["device"])
    output_dir = ROOT / training.get("output_dir", "runs/real_masked_v1")
    history_path = output_dir / "history.json"
    history_path.parent.mkdir(parents=True, exist_ok=True)
    history = json.loads(history_path.read_text(encoding="utf-8")) if history_path.exists() else {}
    history["eligible_train_visits"] = int(len(rows))
    history["targets"] = list(prepared["contract"].target_ids)
    if args.stage in {"smoke", "all"}:
        history["smoke"] = _smoke(model_cfg, prepared["contract"], batcher, rows, training, device)
    if args.stage in {"overfit", "all"}:
        history["overfit"] = _overfit(model_cfg, prepared["contract"], batcher, rows, training, device)
    if args.stage in {"full", "all"}:
        checkpoint = output_dir / "last.pt"

        def _remember(progress: dict) -> None:
            history["full"] = {
                "epoch_losses": progress["epoch_losses"],
                "calib_losses": progress["calib_losses"],
                "epoch_seconds": progress["epoch_seconds"],
                "best_calib": progress["best_calib"],
                "checkpoint": str(checkpoint),
            }
            history_path.write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")

        history["full"] = _full(
            model_cfg,
            prepared,
            rows,
            training,
            device,
            checkpoint,
            on_epoch=_remember,
            resume=Path(args.resume) if args.resume else None,
        )
    history_path.write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"history {history_path}", flush=True)


def _eligible_rows(batcher, split: str) -> np.ndarray:
    mask = batcher.store.rows(split) & batcher.eligible["random"]
    return np.flatnonzero(mask)


def _sample(batcher, rows: np.ndarray, training: dict, rng: np.random.Generator, tasks: list[str] | None = None):
    return batcher.sample_batch(
        rows,
        rng,
        task_weights=training["tasks"],
        queries=int(training["queries"]),
        hide_ratio_min=float(training["hide_ratio_min"]),
        hide_ratio_max=float(training["hide_ratio_max"]),
        fixed_tasks=tasks,
    )


def _smoke(model_cfg, contract, batcher, rows, training, device) -> dict:
    model = build_real_model(model_cfg, contract).to(device)
    report = parameter_report(model)
    print(f"parameters {report}", flush=True)
    rng = np.random.default_rng(int(training["seed"]))
    chosen = rows[:128]
    batch = move_batch(_sample(batcher, chosen[: int(training["batch_size"])], training, rng), device)
    model.train()
    optimizer = AdamW(trainable_parameters(model), lr=float(training["lr"]), weight_decay=float(training["weight_decay"]))
    started = time.perf_counter()
    optimizer.zero_grad(set_to_none=True)
    loss = concept_nll(model, batch)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(trainable_parameters(model), float(training["grad_clip"]))
    optimizer.step()
    elapsed = time.perf_counter() - started
    second = concept_nll(model, batch)
    steps = int(np.ceil(len(rows) / int(training["batch_size"])))
    estimate_hours = steps * int(training["epochs"]) * elapsed / 3600.0
    print(
        f"smoke loss {float(loss.detach()):.4f} -> {float(second.detach()):.4f} "
        f"step {elapsed:.2f}s estimated {estimate_hours:.2f}h for {training['epochs']} epochs",
        flush=True,
    )
    return {
        "parameters": report,
        "loss_before_step": float(loss.detach()),
        "loss_after_step": float(second.detach()),
        "step_seconds": elapsed,
        "estimated_full_hours": estimate_hours,
    }


def _overfit(model_cfg, contract, batcher, rows, training, device) -> dict:
    counts = batcher.observed.sum(axis=1)
    chosen = rows[np.argsort(-counts[rows])][: int(training["overfit_visits"])]
    rng = np.random.default_rng(int(training["seed"]) + 17)
    batches = []
    batch_size = int(training["batch_size"])
    for start in range(0, len(chosen), batch_size):
        batches.append(_sample(batcher, chosen[start : start + batch_size], training, rng))
    probe_cfg = json.loads(json.dumps(model_cfg))
    probe_cfg["representation"]["dropout"] = 0.0
    model = build_real_model(probe_cfg, contract).to(device)
    history = run_steps(
        model,
        batches,
        steps=int(training["overfit_steps"]),
        lr=float(training["overfit_lr"]),
        weight_decay=float(training["weight_decay"]),
        grad_clip=float(training["grad_clip"]),
        device=device,
    )
    print(f"overfit {history[0]:.4f} -> {history[-1]:.4f}", flush=True)
    return {"visits": int(len(chosen)), "losses": history, "first": history[0], "last": history[-1]}


def _full(model_cfg, prepared, rows, training, device, checkpoint: Path, on_epoch=None, resume: Path | None = None) -> dict:
    model = build_real_model(model_cfg, prepared["contract"]).to(device)
    model.posterior_draw = str(training.get("posterior", "sample"))
    optimizer = AdamW(
        trainable_parameters(model),
        lr=float(training["lr"]),
        weight_decay=float(training["weight_decay"]),
    )
    normalizer_path = checkpoint.with_name("normalizer.json")
    normalizer_path.parent.mkdir(parents=True, exist_ok=True)
    normalizer_path.write_text(
        json.dumps(prepared["normalizer"].to_dict(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    rng = np.random.default_rng(int(training["seed"]))
    start_epoch = 1
    epoch_losses = []
    calib_losses = []
    epoch_seconds = []
    best_calib = None
    manifest = {
        "concept_ids": list(prepared["contract"].input_index),
        "normalizer": prepared["normalizer"].to_dict(),
    }
    if resume is not None:
        payload = load_checkpoint(resume, model, optimizer, clinic_rng=rng, restore_rng=True, strict=True)
        _assert_resume_contract(payload, manifest)
        epoch_losses, calib_losses, epoch_seconds, best_calib, start_epoch = _restore_progress(payload)
        print(f"resume from epoch {start_epoch - 1} best_calib {best_calib:.4f}", flush=True)
    patience = int(training.get("early_stop_patience", 0))
    stall = 0
    stopped = int(training["epochs"])
    for epoch in range(start_epoch, int(training["epochs"]) + 1):
        started = time.perf_counter()
        average = train_epoch(
            model,
            prepared["batcher"],
            rows,
            rng,
            optimizer,
            training,
            device,
            epoch,
        )
        calib_loss = _calib_nll(model, prepared["batcher"], training, device)
        elapsed = time.perf_counter() - started
        epoch_losses.append(average)
        calib_losses.append(calib_loss)
        epoch_seconds.append(elapsed)
        progress = {
            "stage": "real_masked_v1",
            "epoch": epoch,
            "calib_nll": calib_loss,
            "epoch_losses": list(epoch_losses),
            "calib_losses": list(calib_losses),
            "epoch_seconds": list(epoch_seconds),
            "best_calib": best_calib if best_calib is not None else calib_loss,
        }
        improved = best_calib is None or calib_loss <= best_calib
        if improved:
            best_calib = calib_loss
            stall = 0
            progress["best_calib"] = best_calib
        else:
            stall += 1
        save_checkpoint(checkpoint, model, epoch, progress, optimizer, clinic_rng=rng, extra=manifest)
        if improved:
            save_checkpoint(checkpoint.with_name("best.pt"), model, epoch, progress, extra=manifest)
            print(f"epoch {epoch} selected calib_nll {calib_loss:.4f}", flush=True)
        if epoch == 5:
            save_checkpoint(checkpoint.with_name("epoch_005.pt"), model, epoch, progress, extra=manifest)
        if on_epoch is not None:
            on_epoch(progress)
        print(
            f"epoch {epoch} mean_loss {average:.4f} calib_nll {calib_loss:.4f} seconds {elapsed:.1f}",
            flush=True,
        )
        devices = [device] if device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            _check_restore(
                model, model_cfg, prepared["contract"], checkpoint, prepared["batcher"], rows, training, device
            )
        if patience and stall >= patience:
            stopped = epoch
            print(f"early stop at epoch {epoch}", flush=True)
            break
    return {
        "epoch_losses": epoch_losses,
        "calib_losses": calib_losses,
        "epoch_seconds": epoch_seconds,
        "best_calib": best_calib,
        "stopped_epoch": stopped,
        "checkpoint": str(checkpoint),
    }


def _restore_progress(payload: dict) -> tuple[list[float], list[float], list[float], float, int]:
    config = payload.get("config") or {}
    if "best_calib" not in config or "epoch_losses" not in config:
        raise RuntimeError("checkpoint 没有 best_calib 和 epoch_losses，不能安全续训")
    start_epoch = int(payload.get("step", 0)) + 1
    return (
        list(config["epoch_losses"]),
        list(config.get("calib_losses") or []),
        list(config.get("epoch_seconds") or []),
        float(config["best_calib"]),
        start_epoch,
    )


def _assert_resume_contract(payload: dict, manifest: dict) -> None:
    extra = payload.get("extra") or {}
    if extra.get("concept_ids") != manifest["concept_ids"]:
        raise RuntimeError("概念索引与 checkpoint 不一致")
    if extra.get("normalizer") != manifest["normalizer"]:
        raise RuntimeError("归一化参数与 checkpoint 不一致")


def _calib_nll(model, batcher, training: dict, device: torch.device) -> float:
    """用固定的校准访视和固定遮盖种子比较 checkpoint。不读取测试集。"""
    rows = _eligible_rows(batcher, "calib")
    rng = np.random.default_rng(int(training["seed"]) + 101)
    was_training = model.training
    model.eval()
    total = 0.0
    seen = 0
    batch_size = int(training["batch_size"])
    with torch.no_grad():
        for start in range(0, len(rows), batch_size):
            chosen = rows[start : start + batch_size]
            loss = concept_nll(model, move_batch(_sample(batcher, chosen, training, rng), device))
            total += float(loss.detach()) * len(chosen)
            seen += len(chosen)
    model.train(was_training)
    return total / max(seen, 1)


def _check_restore(model, model_cfg, contract, checkpoint, batcher, rows, training, device) -> None:
    rng = np.random.default_rng(1234)
    batch = move_batch(_sample(batcher, rows[:8], training, rng), device)
    model.eval()
    fresh = build_real_model(model_cfg, contract).to(device)
    load_checkpoint(checkpoint, fresh, restore_rng=False, strict=True)
    fresh.eval()
    with torch.no_grad():
        left = concept_nll(model, batch)
        right = concept_nll(fresh, batch)
    if not torch.allclose(left, right, atol=1e-5, rtol=1e-5):
        raise RuntimeError("checkpoint 恢复后的损失不一致")
    print(f"checkpoint restore loss {float(left):.4f}", flush=True)


if __name__ == "__main__":
    main()
