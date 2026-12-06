from __future__ import annotations


def assign_splits(
    patient_ids: list[str],
    *,
    train: float = 0.8,
    calib: float = 0.1,
) -> dict[str, str]:
    """按匿名患者标识排序后切分。同一标识的全部访视落在同一集合。"""
    ordered = sorted(set(patient_ids))
    count = len(ordered)
    n_train = int(count * train)
    n_calib = int(count * calib)
    assigned: dict[str, str] = {}
    for index, patient_id in enumerate(ordered):
        if index < n_train:
            assigned[patient_id] = "train"
        elif index < n_train + n_calib:
            assigned[patient_id] = "calib"
        else:
            assigned[patient_id] = "test"
    return assigned


def choose_review_ids(
    summaries: list[dict],
    count: int,
    seed: int,
) -> list[str]:
    """审阅样本按单次/多次和性别分层，避免只抽到男性单次体检。"""
    import random

    buckets: dict[str, list[str]] = {
        "single_male": [],
        "single_female": [],
        "multi_male": [],
        "multi_female": [],
        "other": [],
    }
    for item in summaries:
        sex = item["sex"]
        multi = "multi" if item["n_encounters"] >= 2 else "single"
        if sex not in {"male", "female"}:
            key = "other"
        else:
            key = f"{multi}_{'male' if sex == 'male' else 'female'}"
        buckets[key].append(item["patient_id"])
    rng = random.Random(seed)
    for values in buckets.values():
        rng.shuffle(values)
    quota = {
        "single_male": 25,
        "single_female": 15,
        "multi_male": 40,
        "multi_female": 20,
    }
    chosen: list[str] = []
    seen: set[str] = set()
    for key, size in quota.items():
        taken = 0
        for patient_id in buckets[key]:
            if len(chosen) >= count or taken >= size:
                break
            chosen.append(patient_id)
            seen.add(patient_id)
            taken += 1
    if len(chosen) < count:
        rest = [item["patient_id"] for item in summaries if item["patient_id"] not in seen]
        rng.shuffle(rest)
        chosen.extend(rest[: count - len(chosen)])
    return chosen[:count]
