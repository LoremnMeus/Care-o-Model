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
from careo.data.forecast_batch import ForecastBatcher, move_window
from careo.data.visit_sequences import build_sequence_index, summarize_sequences
from careo.models.build import build_patient, parameter_report
from careo.models.forecast_baselines import (
    StateLinearProbe,
    VisitForecaster,
    prediction_nll,
    visit_matrix,
)
from careo.models.time_encoding import elapsed_units
from careo.training.checkpoint import load_checkpoint, save_checkpoint
from careo.training.forecast import latent_gradient_report, longitudinal_loss
from careo.training.real_pretrain import assert_model_capacity, prepare_real_data, trainable_parameters
from careo.training.resume import build_manifest, load_initialized_weights, prepare_resume, restore_progress


def main() -> None:
    parser = argparse.ArgumentParser(description="华疗纵向观察性患者状态训练")
    parser.add_argument("--config", default="configs/training/real_forecast_v22.yaml")
    parser.add_argument("--stage", choices=("smoke", "full"), default="smoke")
    parser.add_argument("--resume", default="")
    parser.add_argument("--device", default="")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    payload = load_yaml(ROOT / args.config)
    model_cfg = load_yaml(ROOT / payload["model_config"])["model"]
    training = payload["training"]
    if args.seed:
        training["seed"] = args.seed
    if args.device:
        training["device"] = args.device
    if training.get("ordinal_likelihood"):
        model_cfg["observation"]["ordinal_likelihood"] = training["ordinal_likelihood"]
    torch.manual_seed(int(training["seed"]))
    np.random.seed(int(training["seed"]))
    prepared = prepare_real_data(payload["data_root"])
    assert_model_capacity(model_cfg, prepared["spec"], prepared["contract"])
    batcher = prepared["batcher"]
    batcher.layout = str(training.get("layout", "compact"))
    counts = (batcher.observed & batcher.targets).sum(axis=1)
    index = build_sequence_index(batcher.store, counts)
    summary = summarize_sequences(index)
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    device = torch.device(training["device"])
    output_dir = ROOT / training["output_dir"]
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "sequence_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (output_dir / "normalizer.json").write_text(
        json.dumps(prepared["normalizer"].to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    windows = ForecastBatcher(batcher, index)
    kind = str(training.get("model", "careo"))
    if args.stage == "smoke":
        _smoke(kind, model_cfg, prepared, windows, training, device)
        return
    if kind == "careo":
        _train_careo(model_cfg, prepared, windows, training, device, output_dir, args.resume)
    elif kind == "probe":
        _train_probe(model_cfg, prepared, windows, training, device, output_dir)
    elif kind in {"mlp", "gru"}:
        _train_forecaster(kind, prepared, windows, training, device, output_dir)
    else:
        raise SystemExit(f"未知模型 {kind}")


def _smoke(kind, model_cfg, prepared, windows, training, device) -> None:
    sequences = windows.index.ids_for("train")[: int(training["batch_size"])]
    rng = np.random.default_rng(int(training["seed"]))
    window = move_window(_window(windows, sequences, training, rng), device)
    if kind != "careo":
        print(f"smoke {kind} window {tuple(window['step_mask'].shape)}", flush=True)
        return
    model = _careo(model_cfg, prepared, training, device)
    print(f"parameters {parameter_report(model)}", flush=True)
    model.train()
    optimizer = AdamW(trainable_parameters(model), lr=float(training["lr"]))
    report = None
    for step in range(3):
        optimizer.zero_grad(set_to_none=True)
        loss = _careo_loss(model, window, training, device)
        loss.loss.backward()
        if step == 2:
            report = latent_gradient_report(model)
        optimizer.step()
    print(
        f"smoke loss {float(loss.loss.detach()):.4f} parts {loss.as_floats()} gradients {report}",
        flush=True,
    )


def _train_careo(model_cfg, prepared, windows, training, device, output_dir: Path, resume: str) -> None:
    model = _careo(model_cfg, prepared, training, device)
    optimizer = AdamW(
        trainable_parameters(model),
        lr=float(training["lr"]),
        weight_decay=float(training["weight_decay"]),
    )
    manifest = build_manifest(prepared, model, model_cfg)
    init_path = str(training.get("init_checkpoint", "")).strip()
    if init_path and not resume:
        load_initialized_weights(ROOT / init_path, model, manifest)
        print(f"initialized from {init_path}", flush=True)
    rng = np.random.default_rng(int(training["seed"]))
    epoch_losses, calib_losses, epoch_seconds = [], [], []
    best_calib = None
    start_epoch = 1
    stall = 0
    checkpoint = output_dir / "last.pt"
    if resume:
        payload = prepare_resume(ROOT / resume, model, optimizer, manifest, rng)
        epoch_losses, calib_losses, epoch_seconds, best_calib, start_epoch, stall = restore_progress(payload)
        print(f"resume from epoch {start_epoch - 1} best_calib {best_calib:.4f} stall {stall}", flush=True)
    patience = int(training.get("early_stop_patience", 0))
    sequences = windows.index.ids_for("train")
    for epoch in range(start_epoch, int(training["epochs"]) + 1):
        started = time.perf_counter()
        average = _careo_epoch(model, windows, sequences, rng, optimizer, training, device, epoch)
        calib = _careo_calib(model, windows, training, device)
        elapsed = time.perf_counter() - started
        epoch_losses.append(average)
        calib_losses.append(calib)
        epoch_seconds.append(elapsed)
        improved = best_calib is None or calib <= best_calib
        if improved:
            best_calib = calib
            stall = 0
        else:
            stall += 1
        progress = {
            "stage": "real_forecast_v22",
            "epoch": epoch,
            "epoch_losses": list(epoch_losses),
            "calib_losses": list(calib_losses),
            "epoch_seconds": list(epoch_seconds),
            "best_calib": best_calib,
            "stall": stall,
        }
        save_checkpoint(checkpoint, model, epoch, progress, optimizer, clinic_rng=rng, extra=manifest)
        if improved:
            save_checkpoint(checkpoint.with_name("best.pt"), model, epoch, progress, extra=manifest)
            print(f"epoch {epoch} selected calib_nll {calib:.4f}", flush=True)
        if epoch == 5:
            save_checkpoint(checkpoint.with_name("epoch_005.pt"), model, epoch, progress, extra=manifest)
        print(
            f"epoch {epoch} mean_loss {average:.4f} calib_nll {calib:.4f} seconds {elapsed:.1f}",
            flush=True,
        )
        devices = [device] if device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            _check_careo(model, model_cfg, prepared, windows, training, device, checkpoint)
        if patience and stall >= patience:
            print(f"early stop at epoch {epoch}", flush=True)
            break
    (output_dir / "history.json").write_text(
        json.dumps(
            {
                "epoch_losses": epoch_losses,
                "calib_losses": calib_losses,
                "epoch_seconds": epoch_seconds,
                "best_calib": best_calib,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


def _train_forecaster(kind, prepared, windows, training, device, output_dir: Path) -> None:
    contract = prepared["contract"]
    cuts, categories = _head_widths(contract)
    model = VisitForecaster(len(windows.batcher.ids), 256, kind, cuts, categories).to(device)
    optimizer = AdamW(model.parameters(), lr=float(training["lr"]), weight_decay=float(training["weight_decay"]))
    family, n_classes = _family_tensors(contract, len(windows.batcher.ids), device)
    rng = np.random.default_rng(int(training["seed"]))
    sequences = windows.index.ids_for("train")
    best = None
    stall = 0
    patience = int(training.get("early_stop_patience", 0))
    history = []
    for epoch in range(1, int(training["epochs"]) + 1):
        started = time.perf_counter()
        model.train()
        order = rng.permutation(sequences)
        total = 0.0
        seen = 0
        batch_size = int(training["batch_size"])
        for start in range(0, len(order), batch_size):
            window = _window(windows, order[start : start + batch_size], training, rng, with_mask=False)
            loss = _forecaster_loss(model, windows.batcher, window, family, n_classes, training, device)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(training["grad_clip"]))
            optimizer.step()
            total += float(loss.detach())
            seen += 1
        calib = _forecaster_calib(model, windows, family, n_classes, training, device)
        elapsed = time.perf_counter() - started
        improved = best is None or calib <= best
        if improved:
            best = calib
            stall = 0
            torch.save({"model": model.state_dict(), "epoch": epoch, "calib_nll": calib}, output_dir / "best.pt")
        else:
            stall += 1
        history.append({"epoch": epoch, "loss": total / max(seen, 1), "calib_nll": calib, "seconds": elapsed, "stall": stall})
        print(f"epoch {epoch} mean_loss {total / max(seen, 1):.4f} calib_nll {calib:.4f} seconds {elapsed:.1f}", flush=True)
        if patience and stall >= patience:
            print(f"early stop at epoch {epoch}", flush=True)
            break
    (output_dir / "history.json").write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")


def _train_probe(model_cfg, prepared, windows, training, device, output_dir: Path) -> None:
    patient = _careo(model_cfg, prepared, training, device)
    patient.eval()
    for parameter in patient.parameters():
        parameter.requires_grad_(False)
    init_path = str(training.get("init_checkpoint", "")).strip()
    if init_path:
        load_initialized_weights(ROOT / init_path, patient, build_manifest(prepared, patient, model_cfg))
    cuts, categories = _head_widths(prepared["contract"])
    probe = StateLinearProbe(
        model_cfg["patient_world"]["hidden_dim"] + model_cfg["patient_world"]["latent_dim"],
        model_cfg["representation"]["evidence_dim"],
        cuts,
        categories,
    ).to(device)
    optimizer = AdamW(probe.parameters(), lr=float(training["lr"]), weight_decay=float(training["weight_decay"]))
    family, n_classes = _family_tensors(prepared["contract"], len(windows.batcher.ids), device)
    rng = np.random.default_rng(int(training["seed"]))
    sequences = windows.index.ids_for("train")
    best = None
    stall = 0
    patience = int(training.get("early_stop_patience", 0))
    history = []
    for epoch in range(1, int(training["epochs"]) + 1):
        started = time.perf_counter()
        probe.train()
        order = rng.permutation(sequences)
        total = 0.0
        seen = 0
        batch_size = int(training["batch_size"])
        for start in range(0, len(order), batch_size):
            window = move_window(_window(windows, order[start : start + batch_size], training, rng, with_mask=False), device)
            loss = _probe_loss(patient, probe, window, family, n_classes, training)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(probe.parameters(), float(training["grad_clip"]))
            optimizer.step()
            total += float(loss.detach())
            seen += 1
        calib = _probe_calib(patient, probe, windows, family, n_classes, training, device)
        elapsed = time.perf_counter() - started
        improved = best is None or calib <= best
        if improved:
            best = calib
            stall = 0
            torch.save({"model": probe.state_dict(), "epoch": epoch, "calib_nll": calib}, output_dir / "best.pt")
        else:
            stall += 1
        history.append({"epoch": epoch, "loss": total / max(seen, 1), "calib_nll": calib, "seconds": elapsed, "stall": stall})
        print(f"epoch {epoch} mean_loss {total / max(seen, 1):.4f} calib_nll {calib:.4f} seconds {elapsed:.1f}", flush=True)
        if patience and stall >= patience:
            break
    (output_dir / "history.json").write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")


def _careo(model_cfg, prepared, training, device):
    model = build_patient(model_cfg, contract=prepared["contract"]).to(device)
    model.posterior_draw = str(training.get("posterior", "sample"))
    return model


def _careo_epoch(model, windows, sequences, rng, optimizer, training, device, epoch) -> float:
    model.train()
    order = rng.permutation(sequences)
    total = 0.0
    seen = 0
    batch_size = int(training["batch_size"])
    parameters = trainable_parameters(model)
    for start in range(0, len(order), batch_size):
        window = move_window(_window(windows, order[start : start + batch_size], training, rng), device)
        optimizer.zero_grad(set_to_none=True)
        loss = _careo_loss(model, window, training, device)
        if not torch.isfinite(loss.loss):
            raise RuntimeError("训练损失出现非有限值")
        loss.loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, float(training["grad_clip"]))
        optimizer.step()
        total += float(loss.loss.detach())
        seen += 1
        if start // batch_size % int(training["log_every"]) == 0:
            print(f"epoch {epoch} step {start // batch_size} loss {float(loss.loss.detach()):.4f}", flush=True)
    return total / max(seen, 1)


def _careo_calib(model, windows, training, device) -> float:
    sequences = windows.index.ids_for("calib")
    rng = np.random.default_rng(int(training["seed"]) + 101)
    was = model.training
    model.eval()
    total = 0.0
    seen = 0
    batch_size = int(training["batch_size"])
    with torch.no_grad():
        for start in range(0, len(sequences), batch_size):
            window = move_window(
                _window(windows, sequences[start : start + batch_size], training, rng, start="beginning"),
                device,
            )
            loss = _careo_loss(model, window, training, device)
            total += float(loss.parts["future"])
            seen += 1
    model.train(was)
    return total / max(seen, 1)


def _careo_loss(model, window, training, device):
    precision = str(training.get("precision", "fp32"))
    enabled = device.type == "cuda" and precision == "bf16"
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=enabled):
        return longitudinal_loss(model, window)


def _check_careo(model, model_cfg, prepared, windows, training, device, checkpoint: Path) -> None:
    rng = np.random.default_rng(1234)
    window = move_window(_window(windows, windows.index.ids_for("train")[:2], training, rng), device)
    model.eval()
    fresh = _careo(model_cfg, prepared, training, device)
    load_checkpoint(checkpoint, fresh, restore_rng=False, strict=True)
    fresh.eval()
    with torch.no_grad():
        left = _careo_loss(model, window, training, device).loss
        right = _careo_loss(fresh, window, training, device).loss
    if not torch.allclose(left, right, atol=1e-4, rtol=1e-4):
        raise RuntimeError("checkpoint 恢复后的损失不一致")
    model.train()


def _forecaster_loss(model, batcher, window, family, n_classes, training, device):
    return _sequence_loss(model, batcher, window, family, n_classes, training, device, kind="forecast")


def _probe_loss(patient, probe, window, family, n_classes, training):
    patient.eval()
    loss = window["elapsed_days"].new_zeros(())
    steps = 0
    with torch.no_grad():
        state = patient.initial_state(window["full"][0])
    for step in range(1, len(window["full"])):
        batch = window["full"][step]
        queries = batch["query_concept"].shape[1]
        features = state.features.detach()[:, None, :].expand(-1, queries, -1).reshape(-1, state.features.shape[-1])
        concept = batch["query_concept"].reshape(-1)
        embedding = patient.representation.numeric.concept(concept)
        time = elapsed_units(window["elapsed_days"][:, step])[:, None].expand(-1, queries).reshape(-1)
        prediction = probe.predict(features, embedding, time)
        loss = loss + prediction_nll(
            prediction,
            batch["query_concept"],
            batch["query_target"],
            batch["query_mask"],
            family,
            n_classes,
            ordinal_likelihood=str(training.get("ordinal_likelihood", "cumulative")),
            max_ordinal_cuts=probe.max_ordinal_cuts,
            max_categories=probe.max_categories,
        )
        with torch.no_grad():
            updated = patient.absorb_visit(state, batch, window["elapsed_days"][:, step])
            keep = window["step_mask"][:, step].view(-1, 1)
            from careo.models.latent_state import LatentState

            state = LatentState(
                torch.where(keep, updated.deterministic, state.deterministic),
                torch.where(keep, updated.stochastic, state.stochastic),
            )
        steps += 1
    return loss / max(steps, 1)


def _sequence_loss(model, batcher, window, family, n_classes, training, device, kind):
    rows = window["rows"].numpy()
    elapsed = window["elapsed_days"].numpy()
    loss = torch.zeros((), device=device)
    steps = 0
    for step in range(1, rows.shape[1]):
        history = np.stack(
            [visit_matrix(batcher, rows[:, prev], elapsed[:, prev]) for prev in range(step)],
            axis=1,
        )
        upcoming = elapsed_units(torch.tensor(elapsed[:, step], dtype=torch.float32)).to(device)
        batch = window["full"][step]
        prediction = model.predict(torch.tensor(history, device=device), upcoming, batch["query_concept"].to(device))
        loss = loss + prediction_nll(
            prediction,
            batch["query_concept"].to(device),
            batch["query_target"].to(device),
            batch["query_mask"].to(device),
            family,
            n_classes,
            ordinal_likelihood=str(training.get("ordinal_likelihood", "cumulative")),
            max_ordinal_cuts=model.max_ordinal_cuts,
            max_categories=model.max_categories,
        )
        steps += 1
    return loss / max(steps, 1)


def _forecaster_calib(model, windows, family, n_classes, training, device) -> float:
    return _generic_calib(model, windows, family, n_classes, training, device, "forecast")


def _probe_calib(patient, probe, windows, family, n_classes, training, device) -> float:
    sequences = windows.index.ids_for("calib")
    rng = np.random.default_rng(int(training["seed"]) + 101)
    was = probe.training
    probe.eval()
    total = 0.0
    seen = 0
    batch_size = int(training["batch_size"])
    with torch.no_grad():
        for start in range(0, len(sequences), batch_size):
            window = move_window(
                _window(windows, sequences[start : start + batch_size], training, rng, start="beginning", with_mask=False),
                device,
            )
            total += float(_probe_loss(patient, probe, window, family, n_classes, training))
            seen += 1
    probe.train(was)
    return total / max(seen, 1)


def _generic_calib(model, windows, family, n_classes, training, device, kind) -> float:
    sequences = windows.index.ids_for("calib")
    rng = np.random.default_rng(int(training["seed"]) + 101)
    was = model.training
    model.eval()
    total = 0.0
    seen = 0
    batch_size = int(training["batch_size"])
    with torch.no_grad():
        for start in range(0, len(sequences), batch_size):
            window = _window(windows, sequences[start : start + batch_size], training, rng, start="beginning", with_mask=False)
            moved = {**window, "full": [{key: value.to(device) for key, value in step.items()} for step in window["full"]]}
            total += float(_sequence_loss(model, windows.batcher, moved, family, n_classes, training, device, kind))
            seen += 1
    model.train(was)
    return total / max(seen, 1)


def _window(windows, sequences, training, rng, start="random", with_mask=True):
    return windows.sample_windows(
        sequences,
        rng,
        max_visits=int(training.get("max_visits", 4)),
        queries=int(training["queries"]),
        future_queries=int(training.get("future_queries", 8)),
        task_weights=training["tasks"],
        hide_ratio_min=float(training["hide_ratio_min"]),
        hide_ratio_max=float(training["hide_ratio_max"]),
        start=start,
        with_mask=with_mask,
    )


def _family_tensors(contract, n_concepts: int, device):
    names = {"gaussian": 0, "bernoulli": 1, "ordinal": 2, "categorical": 3}
    family = torch.zeros(n_concepts, dtype=torch.long, device=device)
    n_classes = torch.ones(n_concepts, dtype=torch.long, device=device)
    for concept_id, index in contract.input_index.items():
        family[index] = names[contract.family[concept_id]]
        n_classes[index] = contract.n_classes[concept_id]
    return family, n_classes


def _head_widths(contract) -> tuple[int, int]:
    cuts = [
        contract.classes_of(concept_id) - 1
        for concept_id in contract.target_ids
        if contract.family_of(concept_id) == "ordinal"
    ]
    categories = [
        contract.classes_of(concept_id)
        for concept_id in contract.target_ids
        if contract.family_of(concept_id) == "categorical"
    ]
    return max(cuts, default=1), max(categories, default=2)


if __name__ == "__main__":
    main()
