from __future__ import annotations

import math
import re
from dataclasses import dataclass
from datetime import date, datetime, timedelta

_NOT_DONE = {"改日做", "未做", "未查", "未检", "拒查", "未测"}
_MISSING = {"", "nan", "none", "null", "na", "n/a", "."}


@dataclass(frozen=True)
class ParsedCell:
    kind: str
    column: str
    number: float | None = None
    token: str | None = None
    detail: str = ""


def normalize_token(text: str) -> str:
    token = text.strip().lower()
    token = token.replace(" ", "").replace("\u3000", "")
    token = token.replace("（", "(").replace("）", ")")
    for source, target in (("＋", "+"), ("－", "-"), ("—", "-"), ("–", "-"), ("−", "-")):
        token = token.replace(source, target)
    return token


def parse_datetime(value: object) -> datetime | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, datetime):
        return value
    if isinstance(value, date):
        return datetime(value.year, value.month, value.day)
    if isinstance(value, (int, float)):
        if isinstance(value, float) and math.isnan(value):
            return None
        serial = float(value)
        if 20000 <= serial <= 80000:
            return datetime(1899, 12, 30) + timedelta(days=serial)
        return None
    text = str(value).strip()
    if not text or text.lower() in _MISSING:
        return None
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d"):
        try:
            return datetime.strptime(text, fmt)
        except ValueError:
            continue
    return None


def completed_years(birth: datetime, exam: datetime) -> int | None:
    if exam.date() < birth.date():
        return None
    years = exam.year - birth.year
    if (exam.month, exam.day) < (birth.month, birth.day):
        years -= 1
    if years < 0 or years > 110:
        return None
    return years


def is_blank(value: object) -> bool:
    if value is None or isinstance(value, bool):
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    if isinstance(value, str) and value.strip().lower() in _MISSING:
        return True
    return False


def parse_sex(value: object) -> str | None:
    """返回 male、female、invalid 或 None。None 表示单元格为空。"""
    if is_blank(value):
        return None
    text = str(value).strip()
    if text in {"男", "male", "Male", "M", "m"}:
        return "male"
    if text in {"女", "female", "Female", "F", "f"}:
        return "female"
    return "invalid"


def parse_measurement(value: object, column: str, parser: str) -> ParsedCell | None:
    if is_blank(value):
        return None
    if parser == "number" and isinstance(value, (int, float)) and not isinstance(value, bool):
        return ParsedCell("number", column, number=float(value))
    text = str(value).strip()
    if parser == "number":
        return _parse_number(text, column)
    if parser == "dipstick":
        return _parse_dipstick(text, column)
    if parser == "hepatitis":
        return _parse_hepatitis(text, column)
    return ParsedCell("unparsed", column, detail=text[:40])


def canonicalize_number(number: float, rescale: str | None) -> tuple[float, bool]:
    if rescale == "specific_gravity" and 1000 <= number <= 1040:
        return number / 1000.0, True
    return number, False


def numbers_agree(numbers: list[float]) -> bool:
    span = max(numbers) - min(numbers)
    scale = max(abs(number) for number in numbers)
    return span <= max(1e-3, 1e-4 * max(scale, 1.0))


def in_range(number: float, low: float | None, high: float | None) -> bool:
    if low is not None and number < low:
        return False
    if high is not None and number > high:
        return False
    return True


def _parse_number(text: str, column: str) -> ParsedCell | None:
    token = text.replace(",", "").replace("，", "").strip()
    if token.lower() in _MISSING or token in {"-", "—"}:
        return None
    if token in _NOT_DONE:
        return ParsedCell("not_performed", column, detail=token)
    if token[:1] in {"<", ">", "＜", "＞"}:
        return ParsedCell("censored", column, detail=token[:40])
    try:
        return ParsedCell("number", column, number=float(token))
    except ValueError:
        return ParsedCell("unparsed", column, detail=token[:40])


def _parse_dipstick(text: str, column: str) -> ParsedCell:
    if text.strip() in _NOT_DONE:
        return ParsedCell("not_performed", column, detail=text.strip())
    token = normalize_token(text)
    mapped = {
        "-": "negative",
        "阴性": "negative",
        "阴性(-)": "negative",
        "(-)": "negative",
        "neg": "negative",
        "negative": "negative",
        "±": "trace",
        "+-": "trace",
        "+/-": "trace",
        "弱阳性": "trace",
        "trace": "trace",
        # 源表把 ± 导出成了这两个字符，和阴性、-、+ 并列出现。
        "?à": "trace",
        "+": "1+",
        "1+": "1+",
        "阳性": "1+",
        "阳性(+)": "1+",
        "(+)": "1+",
        "pos": "1+",
        "positive": "1+",
        "++": "2+",
        "2+": "2+",
        "+++": "3+",
        "3+": "3+",
        "++++": "4+",
        "4+": "4+",
    }.get(token)
    if mapped is None:
        return ParsedCell("unparsed", column, detail=text.strip()[:40])
    return ParsedCell("token", column, token=mapped)


def _parse_hepatitis(text: str, column: str) -> ParsedCell:
    if text.strip() in _NOT_DONE:
        return ParsedCell("not_performed", column, detail=text.strip())
    token = normalize_token(text)
    if token in {"-", "阴性", "阴性(-)", "(-)", "neg", "negative"}:
        return ParsedCell("token", column, token="negative")
    if token in {"弱阳性", "弱阳"}:
        return ParsedCell("token", column, token="weak_positive")
    if token in {"+", "阳性", "阳性(+)", "(+)", "pos", "positive"}:
        return ParsedCell("token", column, token="positive")
    if token[:1] in {"<", ">", "＜", "＞"} or re.fullmatch(r"[+-]?\d+(\.\d+)?", token):
        return ParsedCell("censored", column, detail=text.strip()[:40])
    return ParsedCell("unparsed", column, detail=text.strip()[:40])
