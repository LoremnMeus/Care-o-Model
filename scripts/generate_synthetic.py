import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from careo.data.synthetic import SyntheticClinic


def main() -> None:
    clinic = SyntheticClinic(seed=7)
    batch = clinic.sample_batch(2, prefix_len=4, heldout=4, include_truth=True)
    summary = {
        "batch": 2,
        "visible_tokens": int(batch["token_concept"].shape[1]),
        "steps": int(batch["action_target"].shape[1]),
        "heldout": int(batch["held_action_target"].shape[1]),
        "factors": int(batch["truth_factors"].shape[1]),
        "continuous": int(batch["truth_cont"].shape[1]),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
