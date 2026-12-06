from __future__ import annotations

import hashlib
import hmac
import secrets
from pathlib import Path


def load_or_create_key(path: Path) -> bytes:
    """本地密钥只用于确定性匿名化。不要把密钥或原始疗养号对照表提交到仓库。"""
    if path.exists():
        key = path.read_bytes()
        if len(key) < 16:
            raise ValueError(f"匿名密钥过短: {path}")
        return key
    path.parent.mkdir(parents=True, exist_ok=True)
    key = secrets.token_bytes(32)
    path.write_bytes(key)
    return key


def anonymize(raw_id: str, key: bytes, *, domain: str, prefix: str) -> str:
    digest = hmac.new(key, f"{domain}\n{raw_id}".encode("utf-8"), hashlib.sha256).hexdigest()
    return prefix + digest[:20]


def normalize_person_key(value: object) -> str | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, float):
        if value != value or not value.is_integer():
            return None
        return str(int(value))
    if isinstance(value, int):
        return str(value)
    text = str(value).strip()
    if text.endswith(".0") and text[:-2].isdigit():
        text = text[:-2]
    if not text or text.lower() in {"nan", "none"}:
        return None
    return text
