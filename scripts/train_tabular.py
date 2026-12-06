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
from careo.training.baselines import TabularPredictor, tabular_query_nll, visible_matrix
from careo.training.real_pretrain import prepare_real_data


def main() -> None:
    parser = argparse.ArgumentParser(description="把同期表格 MLP 训到校准集不再改善")
    parser.add_argument("--config", default="configs/training/tabular_v212.yaml")
    parser.add_argument("--device", default="")
    args = parser.parse_args()
    payload = load_yaml(ROOT / args.config)
    training = payload["training"]
    evaluation = payload["evaluation"]
    if args.device:
        training["device"] = args.device
    prepared = prepare_real_data(payload["data_root"])
    batcher = prepared["batcher"]
    contract = prepared["contract"]
    device = torch.device(training.get("device", "cpu"))
    families = [contract.family_of(concept_id) for concept_id in contract.target_ids]
    names = {"gaussian": 0, "bernoulli": 1, "ordinal": 2, "categorical": 3}
    family = torch.zeros(len(batcher.ids), dtype=torch.long)
    n_classes = torch.ones(len(batcher.ids), dtype=torch.long)
    slot = torch.zeros(len(batcher.ids), dtype=torch.long)
    for concept_id, index in contract.input_index.items():
        family[index] = names[contract.family[concept_id]]
        n_classes[index] = contract.n_classes[concept_id]
        slot[index] = contract.output_slot.get(concept_id, 0)
    cuts = max(
        (contract.classes_of(concept_id) - 1 for concept_id in contract.target_ids if contract.family_of(concept_id) == "ordinal"),
        default=1,
    )
    categories = max(
        (contract.classes_of(concept_id) for concept_id in contract.target_ids if contract.family_of(concept_id) == "categorical"),
        default=2,
    )
    model = TabularPredictor(
        len(batcher.ids),
        256,
        families.count("gaussian"),
        families.count("ordinal"),
        families.count("categorical"),
        cuts,
        categories,
    ).to(device)
    optimizer = AdamW(model.parameters(), lr=float(training["lr"]), weight_decay=float(training["weight_decay"]))
    rows = np.flatnonzero(batcher.store.rows("train") & batcher.eligible["random"])
    calib_rows = np.flatnonzero(batcher.store.rows("calib") & batcher.eligible["random"])
    rng = np.random.default_rng(int(training["seed"]) + 3)
    output_dir = ROOT / training["output_dir"]
    output_dir.mkdir(parents=True, exist_ok=True)
    best = None
    stall = 0
    patience = int(training.get("early_stop_patience", 5))
    history = []
    lookups = {
        "family": family.to(device),
        "n_classes": n_classes.to(device),
        "slot": slot.to(device),
    }
    for epoch in range(1, int(training["epochs"]) + 1):
        started = time.perf_counter()
        model.train()
        order = rng.permutation(rows)
        total = 0.0
        seen = 0
        batch_size = int(evaluation["tabular_batch_size"])
        for start in range(0, len(order), batch_size):
            batch = _sample(batcher, order[start : start + batch_size], training, rng)
            loss = _loss(model, batch, lookups, cuts, categories, device)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += float(loss.detach()) * len(order[start : start + batch_size])
            seen += len(order[start : start + batch_size])
        calib = _calib(model, batcher, calib_rows, training, lookups, cuts, categories, device)
        elapsed = time.perf_counter() - started
        improved = best is None or calib <= best
        if improved:
            best = calib
            stall = 0
            torch.save({"model": model.state_dict(), "epoch": epoch, "calib_nll": calib, "stall": stall}, output_dir / "best.pt")
        else:
            stall += 1
        history.append({"epoch": epoch, "loss": total / max(seen, 1), "calib_nll": calib, "seconds": elapsed, "stall": stall})
        print(f"epoch {epoch} mean_loss {total / max(seen, 1):.4f} calib_nll {calib:.4f} seconds {elapsed:.1f}", flush=True)
        if patience and stall >= patience:
            print(f"early stop at epoch {epoch}", flush=True)
            break
    (output_dir / "history.json").write_text(json.dumps({"history": history, "best_calib": best}, ensure_ascii=False, indent=2), encoding="utf-8")


def _sample(batcher, rows, training, rng):
    return batcher.sample_batch(
        rows,
        rng,
        task_weights=training["tasks"],
        queries=int(training["queries"]),
        hide_ratio_min=float(training["hide_ratio_min"]),
        hide_ratio_max=float(training["hide_ratio_max"]),
    )


def _loss(model, batch, lookups, cuts, categories, device):
    features = visible_matrix(batch, model.net[0].in_features // 2).to(device)
    prediction = model(features)
    return tabular_query_nll(
        prediction,
        batch["query_concept"].to(device),
        batch["query_target"].to(device),
        batch["query_mask"].to(device),
        lookups["family"],
        lookups["n_classes"],
        lookups["slot"],
        cuts,
        categories,
    )


def _calib(model, batcher, rows, training, lookups, cuts, categories, device) -> float:
    rng = np.random.default_rng(int(training["seed"]) + 101)
    was = model.training
    model.eval()
    total = 0.0
    seen = 0
    batch_size = int(training.get("batch_size", 256))
    with torch.no_grad():
        for start in range(0, len(rows), batch_size):
            chosen = rows[start : start + batch_size]
            loss = _loss(model, _sample(batcher, chosen, training, rng), lookups, cuts, categories, device)
            total += float(loss.detach()) * len(chosen)
            seen += len(chosen)
    model.train(was)
    return total / max(seen, 1)


if __name__ == "__main__":
    main()
