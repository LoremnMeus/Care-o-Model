"""打印一份本地患者档案的模板文本。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from careo.data.concepts import load_concepts
from careo.data.preparation.rendering import render_case
from careo.schemas.patient_case import patient_case_from_dict


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("case", type=Path)
    args = parser.parse_args()
    case = patient_case_from_dict(json.loads(args.case.read_text(encoding="utf-8")))
    print(render_case(case, load_concepts()))


if __name__ == "__main__":
    main()
