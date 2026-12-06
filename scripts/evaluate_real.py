import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import torch
from torch.optim import AdamW

from careo.config import load_yaml
from careo.data.preparation.normalizer import ConceptNormalizer
from careo.data.real_batch import VisitBatcher
from careo.models.patient_world import PatientWorldModel
from careo.training.baselines import (
    RunningScore,
    TabularPredictor,
    categorical_probs,
    fit_conditional,
    fit_population,
    group_of_rows,
    ordinal_probs,
    score_discrete,
    score_gaussian,
    tabular_query_nll,
    visible_matrix,
)
from careo.training.checkpoint import load_checkpoint
from careo.training.real_pretrain import assert_model_capacity, build_real_model, prepare_real_data

MODELS = ("population", "conditional", "tabular", "careo_pwm")
TASKS = ("random", "community_basic", "community_plus_routine")


def default_metrics_path(output_dir: Path) -> Path:
    return Path(output_dir) / "metrics.json"


def main() -> None:
    parser = argparse.ArgumentParser(description="华疗同期预测评估")
    parser.add_argument("--config", default="configs/training/real_masked_v1.yaml")
    parser.add_argument("--checkpoint", default="")
    parser.add_argument("--all-visits", action="store_true")
    parser.add_argument("--all-targets", action="store_true")
    parser.add_argument("--paired", action="store_true")
    parser.add_argument("--output", default="")
    parser.add_argument("--device", default="")
    args = parser.parse_args()
    torch.manual_seed(int(load_yaml(ROOT / args.config)["training"]["seed"]))
    payload = load_yaml(ROOT / args.config)
    model_cfg = load_yaml(ROOT / payload["model_config"])["model"]
    training = payload["training"]
    if training.get("calibration"):
        model_cfg["observation"]["calibration"] = training["calibration"]
    evaluation = payload["evaluation"]
    prepared = prepare_real_data(payload["data_root"])
    assert_model_capacity(model_cfg, prepared["spec"], prepared["contract"])
    output_dir = ROOT / training.get("output_dir", "runs/real_masked_v1")
    checkpoint = Path(args.checkpoint) if args.checkpoint else output_dir / "best.pt"
    if not checkpoint.exists():
        raise SystemExit(f"缺少权重 {checkpoint}。复现 V2.1 时请显式传入 checkpoint.pt")
    device = torch.device(args.device or training.get("device", "cpu"))
    normalizer_path = checkpoint.with_name("normalizer.json")
    if not normalizer_path.exists():
        raise SystemExit(f"缺少归一化参数 {normalizer_path}")
    normalizer = ConceptNormalizer.from_dict(json.loads(normalizer_path.read_text(encoding="utf-8")))
    prepared["normalizer"] = normalizer
    prepared["batcher"] = VisitBatcher(
        prepared["store"],
        normalizer,
        prepared["contract"],
        prepared["registry"],
        prepared["spec"],
    )
    batcher = prepared["batcher"]
    batcher.layout = str(training.get("layout", "compact"))
    lookups = _lookups(prepared["contract"], len(batcher.ids))
    print("training tabular baseline", flush=True)
    tabular = _train_tabular(batcher, training, evaluation, lookups).to(device)
    population = fit_population(batcher)
    conditional = fit_conditional(batcher)
    model = build_real_model(model_cfg, prepared["contract"]).to(device)
    load_checkpoint(checkpoint, model, restore_rng=False, strict=True)
    model.eval()
    visit_limit = 0 if args.all_visits else int(evaluation["test_visits"])
    rows = _eval_rows(batcher, visit_limit, int(evaluation["seed"]))
    query_limit = 0 if args.all_targets else int(training["queries"])
    print(f"eval visits {len(rows)}", flush=True)
    buckets = {
        name: {task: {concept_id: RunningScore() for concept_id in prepared["contract"].target_ids} for task in TASKS}
        for name in MODELS
    }
    rng = np.random.default_rng(int(evaluation["seed"]))
    chunk = int(training["batch_size"])
    for task in TASKS:
        for start in range(0, len(rows), chunk):
            chosen = rows[start : start + chunk]
            batch = batcher.sample_batch(
                chosen,
                rng,
                task_weights=training["tasks"],
                queries=query_limit,
                hide_ratio_min=float(training["hide_ratio_min"]),
                hide_ratio_max=float(training["hide_ratio_max"]),
                fixed_tasks=[task] * len(chosen),
            )
            with torch.no_grad():
                pwm = _predict_pwm(model, batch)
                table = _cpu_prediction(tabular, visible_matrix(batch, len(batcher.ids)))
            _score_batch(batcher, task, batch, pwm, table, population, conditional, buckets)
            print(f"scored {task} {start + len(chosen)}/{len(rows)}", flush=True)
    report = _report(prepared, buckets, rows)
    if args.paired:
        report["paired_evidence"] = _paired(
            model, tabular, batcher, population, conditional, rows
        )
    destination = Path(args.output) if args.output else default_metrics_path(output_dir)
    destination.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"metrics {destination}", flush=True)


def _lookups(contract, n_concepts: int) -> dict[str, torch.Tensor]:
    names = {"gaussian": 0, "bernoulli": 1, "ordinal": 2, "categorical": 3}
    family = torch.zeros(n_concepts, dtype=torch.long)
    n_classes = torch.ones(n_concepts, dtype=torch.long)
    slot = torch.zeros(n_concepts, dtype=torch.long)
    for concept_id, index in contract.input_index.items():
        family[index] = names[contract.family[concept_id]]
        n_classes[index] = contract.n_classes[concept_id]
        slot[index] = contract.output_slot.get(concept_id, 0)
    return {"family": family, "n_classes": n_classes, "slot": slot}


def _train_tabular(batcher, training: dict, evaluation: dict, lookups: dict[str, torch.Tensor]) -> TabularPredictor:
    contract = batcher.contract
    families = [contract.family_of(concept_id) for concept_id in contract.target_ids]
    n_gaussian = families.count("gaussian")
    n_ordinal = families.count("ordinal")
    n_categorical = families.count("categorical")
    max_cuts = max(
        (contract.classes_of(concept_id) - 1 for concept_id in contract.target_ids if contract.family_of(concept_id) == "ordinal"),
        default=1,
    )
    max_categories = max(
        (contract.classes_of(concept_id) for concept_id in contract.target_ids if contract.family_of(concept_id) == "categorical"),
        default=2,
    )
    model = TabularPredictor(
        len(batcher.ids),
        256,
        n_gaussian,
        n_ordinal,
        n_categorical,
        max_cuts,
        max_categories,
    )
    optimizer = AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
    rows = np.flatnonzero(batcher.store.rows("train") & batcher.eligible["random"])
    rng = np.random.default_rng(int(training["seed"]) + 3)
    batch_size = int(evaluation["tabular_batch_size"])
    for epoch in range(1, int(evaluation["tabular_epochs"]) + 1):
        order = rng.permutation(rows)
        total = 0.0
        seen = 0
        for start in range(0, len(order), batch_size):
            batch = batcher.sample_batch(
                order[start : start + batch_size],
                rng,
                task_weights=training["tasks"],
                queries=int(training["queries"]),
                hide_ratio_min=float(training["hide_ratio_min"]),
                hide_ratio_max=float(training["hide_ratio_max"]),
            )
            prediction = model(visible_matrix(batch, len(batcher.ids)))
            loss = tabular_query_nll(
                prediction,
                batch["query_concept"],
                batch["query_target"],
                batch["query_mask"],
                lookups["family"],
                lookups["n_classes"],
                lookups["slot"],
                max_cuts,
                max_categories,
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += float(loss.detach()) * len(batch["query_concept"])
            seen += len(batch["query_concept"])
        print(f"tabular epoch {epoch} loss {total / max(seen, 1):.4f}", flush=True)
    model.eval()
    return model


def _eval_rows(batcher, limit: int, seed: int) -> np.ndarray:
    rows = np.flatnonzero(batcher.store.rows("test") & batcher.eligible["random"])
    rng = np.random.default_rng(seed)
    rng.shuffle(rows)
    if limit <= 0:
        return rows
    return rows[:limit]


def _predict_pwm(model: PatientWorldModel, batch: dict) -> dict[str, torch.Tensor]:
    payload = {
        key: batch[key]
        for key in (
            "token_concept",
            "token_value",
            "token_unit",
            "token_time",
            "token_status",
            "token_provenance",
            "token_defined",
            "token_mask",
            "patient_visible",
            "query_concept",
            "query_time",
        )
        if key in batch
    }
    device = next(model.parameters()).device
    payload = {key: value.to(device) for key, value in payload.items()}
    return {key: value.detach().cpu() for key, value in model.query_observation(payload).items()}


def _score_batch(batcher, task, batch, pwm, table, population, conditional, buckets) -> None:
    concepts = batch["query_concept"].numpy()
    targets = batch["query_target"].numpy()
    raws = batch["query_raw"].numpy()
    mask = batch["query_mask"].numpy()
    rows = batch["row_index"].numpy()
    groups = group_of_rows(batcher, rows)
    contract = batcher.contract
    normalizer = batcher.normalizer
    pwm_mean = pwm["gaussian_mean"].numpy()
    pwm_log_std = pwm["gaussian_log_std"].numpy()
    pwm_ordinal = pwm["ordinal_logits"].numpy()
    pwm_categorical = pwm["categorical_logits"].numpy()
    table_mean = table["mean"].numpy()
    table_log_std = table["log_std"].numpy()
    table_ordinal = table["ordinal"].numpy()
    table_categorical = table["categorical"].numpy()
    for row_pos, row in enumerate(rows):
        group = int(groups[row_pos])
        for query in range(mask.shape[1]):
            if not mask[row_pos, query]:
                continue
            concept_id = batcher.ids[int(concepts[row_pos, query])]
            family = contract.family_of(concept_id)
            if family == "gaussian":
                normalized = float(targets[row_pos, query])
                raw = float(raws[row_pos, query])
                _gauss(buckets, "population", task, concept_id, 0.0, 1.0, normalized, raw, normalizer)
                center, scale = _conditional_gaussian(conditional, concept_id, group)
                _gauss(buckets, "conditional", task, concept_id, center, scale, normalized, raw, normalizer)
                slot = contract.output_slot[concept_id]
                _gauss(
                    buckets,
                    "careo_pwm",
                    task,
                    concept_id,
                    float(pwm_mean[row_pos, query]),
                    float(np.exp(pwm_log_std[row_pos, query])),
                    normalized,
                    raw,
                    normalizer,
                )
                _gauss(
                    buckets,
                    "tabular",
                    task,
                    concept_id,
                    float(table_mean[row_pos, slot]),
                    float(np.exp(table_log_std[row_pos, slot])),
                    normalized,
                    raw,
                    normalizer,
                )
            else:
                level = int(targets[row_pos, query])
                n_classes = contract.classes_of(concept_id)
                binary = family == "categorical"
                population_probs = population["discrete"][concept_id]
                _disc(buckets, "population", task, concept_id, population_probs, level, binary)
                conditional_probs = population_probs if group < 0 else conditional[concept_id][group]["probs"]
                _disc(buckets, "conditional", task, concept_id, conditional_probs, level, binary)
                slot = contract.output_slot[concept_id]
                if family == "ordinal":
                    careo_probs = ordinal_probs(pwm_ordinal[row_pos, query], n_classes)
                    table_probs = ordinal_probs(table_ordinal[row_pos, slot], n_classes)
                else:
                    careo_probs = categorical_probs(pwm_categorical[row_pos, query], n_classes)
                    table_probs = categorical_probs(table_categorical[row_pos, slot], n_classes)
                _disc(buckets, "careo_pwm", task, concept_id, careo_probs, level, binary)
                _disc(buckets, "tabular", task, concept_id, table_probs, level, binary)


def _gauss(buckets, model, task, concept_id, mean, std, normalized, raw, normalizer) -> None:
    score_gaussian(
        buckets[model][task][concept_id],
        mean=mean,
        std=std,
        normalized=normalized,
        raw=raw,
        normalizer=normalizer,
        concept_id=concept_id,
    )


def _disc(buckets, model, task, concept_id, probs, level, binary) -> None:
    score_discrete(
        buckets[model][task][concept_id],
        np.asarray(probs, dtype=np.float64),
        level,
        binary_positive=binary,
        ordinal=not binary,
    )


def _conditional_gaussian(conditional, concept_id: str, group: int) -> tuple[float, float]:
    if group < 0:
        return 0.0, 1.0
    entry = conditional[concept_id][group]
    return float(entry["mean"]), float(entry["std"])


def _report(prepared, buckets, rows: np.ndarray) -> dict:
    contract = prepared["contract"]
    registry = prepared["registry"]
    exported = {
        model: {
            task: {concept_id: buckets[model][task][concept_id].export() for concept_id in contract.target_ids}
            for task in TASKS
        }
        for model in MODELS
    }
    thyroid = set(prepared["policy"]["thyroid_concepts"])
    extended = [
        concept.id
        for concept in registry.concepts
        if concept.resource in {"extended_lab", "specialty"} and concept.id in contract.query_index
    ]
    store = prepared["store"]
    return {
        "split_encounters": {name: int(store.rows(name).sum()) for name in ("train", "calib", "test")},
        "split_patients": {
            name: int(len(set(store.patient_ids[store.rows(name)].tolist()))) for name in ("train", "calib", "test")
        },
        "eval_visits": int(len(rows)),
        "target_ids": list(contract.target_ids),
        "normalizer": prepared["normalizer"].to_dict(),
        "unit_status": prepared["policy"]["unit_status"],
        "models": exported,
        "task_nll": {
            model: {task: _weighted_nll(exported[model][task]) for task in TASKS} for model in MODELS
        },
        "thyroid_nll": {
            model: {
                "thyroid": _weighted_nll(exported[model]["random"], thyroid),
                "other": _weighted_nll(
                    exported[model]["random"],
                    [concept_id for concept_id in contract.target_ids if concept_id not in thyroid],
                ),
            }
            for model in MODELS
        },
        "evidence_gain": {
            concept_id: {
                model: {
                    task: exported[model][task][concept_id]
                    for task in ("community_basic", "community_plus_routine")
                }
                for model in MODELS
            }
            for concept_id in extended
        },
    }


def _weighted_nll(by_concept: dict, chosen: set | list | None = None) -> dict:
    names = by_concept if chosen is None else {concept_id: by_concept[concept_id] for concept_id in chosen if concept_id in by_concept}
    numerator = 0.0
    denominator = 0
    for item in names.values():
        if not item.get("n") or item.get("nll") is None:
            continue
        weight = item["n"] - item.get("n_nonfinite", 0)
        numerator += item["nll"] * weight
        denominator += weight
    if not denominator:
        return {"n": 0}
    return {"n": denominator, "nll": numerator / denominator}


def _paired(model, tabular, batcher, population, conditional, rows: np.ndarray) -> dict:
    """固定扩展和专项目标，只在基础信息和常规检验两种可见证据之间切换。"""
    buckets = {
        name: {
            task: {concept_id: RunningScore() for concept_id in batcher.contract.target_ids}
            for task in ("community_basic", "community_plus_routine")
        }
        for name in MODELS
    }
    per_patient: dict[str, dict[str, list[float]]] = {}
    chunk = 64
    width = len(batcher.ids)
    for start in range(0, len(rows), chunk):
        chosen = rows[start : start + chunk]
        basic, plus = batcher.paired_resource_batch(chosen)
        if not bool(basic["query_mask"].any()):
            continue
        with torch.no_grad():
            pwm_basic = _predict_pwm(model, basic)
            pwm_plus = _predict_pwm(model, plus)
            table_basic = _cpu_prediction(tabular, visible_matrix(basic, width))
            table_plus = _cpu_prediction(tabular, visible_matrix(plus, width))
        _score_batch(batcher, "community_basic", basic, pwm_basic, table_basic, population, conditional, buckets)
        _score_batch(batcher, "community_plus_routine", plus, pwm_plus, table_plus, population, conditional, buckets)
        _collect_patient_delta(batcher, basic, plus, pwm_basic, pwm_plus, per_patient, table_basic, table_plus)
        print(f"paired {min(start + chunk, len(rows))}/{len(rows)}", flush=True)
    exported = {
        model: {
            task: {concept_id: buckets[model][task][concept_id].export() for concept_id in batcher.contract.target_ids}
            for task in ("community_basic", "community_plus_routine")
        }
        for model in ("tabular", "careo_pwm")
    }
    return {"by_concept": exported, "patient_bootstrap": _bootstrap_advantage(per_patient)}


def _cpu_prediction(model, features: torch.Tensor) -> dict[str, torch.Tensor]:
    device = next(model.parameters()).device
    prediction = model(features.to(device))
    return {key: value.detach().cpu() for key, value in prediction.items()}


def _collect_patient_delta(
    batcher,
    basic,
    plus,
    pwm_basic,
    pwm_plus,
    per_patient: dict[str, dict[str, list[float]]],
    table_basic,
    table_plus,
) -> None:
    mask = basic["query_mask"].numpy() & plus["query_mask"].numpy()
    concepts = basic["query_concept"].numpy()
    targets = basic["query_target"].numpy()
    rows = basic["row_index"].numpy()
    careo_basic = pwm_basic["gaussian_mean"].numpy()
    careo_plus = pwm_plus["gaussian_mean"].numpy()
    careo_basic_std = pwm_basic["gaussian_log_std"].numpy()
    careo_plus_std = pwm_plus["gaussian_log_std"].numpy()
    table_basic_mean = table_basic["mean"].numpy()
    table_plus_mean = table_plus["mean"].numpy()
    table_basic_std = table_basic["log_std"].numpy()
    table_plus_std = table_plus["log_std"].numpy()
    from careo.training.baselines import gaussian_nll

    for row_pos, row in enumerate(rows):
        careo_total = 0.0
        table_total = 0.0
        count = 0
        for query in range(mask.shape[1]):
            if not mask[row_pos, query]:
                continue
            concept_id = batcher.ids[int(concepts[row_pos, query])]
            if batcher.contract.family_of(concept_id) != "gaussian":
                continue
            target = float(targets[row_pos, query])
            slot = batcher.contract.output_slot[concept_id]
            careo_total += _gaussian_drop(
                careo_basic[row_pos, query], careo_basic_std[row_pos, query],
                careo_plus[row_pos, query], careo_plus_std[row_pos, query], target, gaussian_nll,
            )
            table_total += _gaussian_drop(
                table_basic_mean[row_pos, slot], table_basic_std[row_pos, slot],
                table_plus_mean[row_pos, slot], table_plus_std[row_pos, slot], target, gaussian_nll,
            )
            count += 1
        if count:
            patient = str(batcher.store.patient_ids[int(row)])
            slot_patient = per_patient.setdefault(patient, {"careo_pwm": [], "tabular": []})
            slot_patient["careo_pwm"].append(careo_total / count)
            slot_patient["tabular"].append(table_total / count)


def _gaussian_drop(basic_mean, basic_log_std, plus_mean, plus_log_std, target, gaussian_nll) -> float:
    before = gaussian_nll(float(basic_mean), float(np.exp(basic_log_std)), target)
    after = gaussian_nll(float(plus_mean), float(np.exp(plus_log_std)), target)
    return before - after


def _bootstrap_values(values: np.ndarray, draws: int, rng: np.random.Generator) -> dict:
    means = np.empty(draws, dtype=np.float64)
    for index in range(draws):
        means[index] = rng.choice(values, size=values.size, replace=True).mean()
    means.sort()
    return {
        "n_patients": int(values.size),
        "mean_nll_drop": float(values.mean()),
        "ci95_low": float(means[int(0.025 * (draws - 1))]),
        "ci95_high": float(means[int(0.975 * (draws - 1))]),
    }


def _bootstrap_advantage(per_patient: dict[str, dict[str, list[float]]], draws: int = 1000) -> dict:
    if not per_patient:
        return {"n_patients": 0}
    careo = np.array([float(np.mean(item["careo_pwm"])) for item in per_patient.values()], dtype=np.float64)
    tabular = np.array([float(np.mean(item["tabular"])) for item in per_patient.values()], dtype=np.float64)
    rng = np.random.default_rng(20261206)
    return {
        "careo_pwm": _bootstrap_values(careo, draws, rng),
        "tabular": _bootstrap_values(tabular, draws, np.random.default_rng(20261206)),
        "advantage": _bootstrap_values(careo - tabular, draws, np.random.default_rng(20261206)),
    }


if __name__ == "__main__":
    main()
