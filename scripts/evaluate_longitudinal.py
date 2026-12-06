import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import torch

from careo.config import load_yaml
from careo.data.forecast_batch import ForecastBatcher, move_window
from careo.data.visit_sequences import adjacent_pairs, build_sequence_index, summarize_sequences
from careo.models.build import build_patient
from careo.models.forecast_baselines import carry_forward_nll, fit_carry_forward
from careo.training.checkpoint import load_checkpoint, peek_checkpoint
from careo.training.forecast import combine_scores, empty_score, export_score, score_careo_window
from careo.training.real_pretrain import prepare_real_data
from careo.training.resume import build_manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="评估纵向未来访视预测")
    parser.add_argument("--config", default="configs/training/real_forecast_v22.yaml")
    parser.add_argument("--checkpoint", default="")
    parser.add_argument("--output", default="")
    parser.add_argument("--device", default="")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    payload = load_yaml(ROOT / args.config)
    training = payload["training"]
    if args.device:
        training["device"] = args.device
    model_cfg = load_yaml(ROOT / payload["model_config"])["model"]
    if training.get("ordinal_likelihood"):
        model_cfg["observation"]["ordinal_likelihood"] = training["ordinal_likelihood"]
    prepared = prepare_real_data(payload["data_root"])
    batcher = prepared["batcher"]
    batcher.layout = str(training.get("layout", "compact"))
    counts = (batcher.observed & batcher.targets).sum(axis=1)
    index = build_sequence_index(batcher.store, counts)
    summary = summarize_sequences(index)
    fitted = fit_carry_forward(batcher, index)
    previous, following, _gaps = adjacent_pairs(index, "test")
    if args.limit > 0:
        previous, following = previous[: args.limit], following[: args.limit]
    report = {
        "sequences": summary,
        "carry_forward": carry_forward_nll(batcher, fitted, previous, following),
    }
    checkpoint = Path(args.checkpoint) if args.checkpoint else ROOT / training["output_dir"] / "best.pt"
    if checkpoint.exists() and str(training.get("model", "careo")) == "careo":
        device = torch.device(training.get("device", "cpu"))
        model = build_patient(model_cfg, contract=prepared["contract"]).to(device)
        model.posterior_draw = str(training.get("posterior", "sample"))
        load_checkpoint(checkpoint, model, restore_rng=False, strict=True)
        manifest = build_manifest(prepared, model, model_cfg)
        extra = peek_checkpoint(checkpoint).get("extra") or {}
        if extra.get("concept_ids") not in (None, manifest["concept_ids"]):
            raise SystemExit("评估权重的概念索引与当前数据不一致")
        report["careo"] = _score_careo(model, ForecastBatcher(batcher, index), training, device, args.limit)
        report["checkpoint"] = str(checkpoint)
    destination = Path(args.output) if args.output else ROOT / training["output_dir"] / "forecast_metrics.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False), flush=True)


def _score_careo(model, windows, training, device, limit: int) -> dict:
    sequences = windows.index.ids_for("test")
    if limit > 0:
        sequences = sequences[:limit]
    rng = np.random.default_rng(int(training["seed"]) + 303)
    merged = empty_score()
    batch_size = int(training.get("eval_batch_size", 8))
    model.eval()
    for start in range(0, len(sequences), batch_size):
        chosen = sequences[start : start + batch_size]
        span = int(windows.index.lengths[chosen].max())
        window = move_window(
            windows.sample_windows(
                chosen,
                rng,
                max_visits=span,
                queries=int(training["queries"]),
                future_queries=0,
                task_weights=training["tasks"],
                hide_ratio_min=float(training["hide_ratio_min"]),
                hide_ratio_max=float(training["hide_ratio_max"]),
                start="beginning",
                with_mask=False,
            ),
            device,
        )
        merged = combine_scores([merged, score_careo_window(model, window)])
        print(f"scored {start + len(chosen)}/{len(sequences)}", flush=True)
    return export_score(merged)


if __name__ == "__main__":
    main()
