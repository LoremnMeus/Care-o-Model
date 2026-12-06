from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONCEPTS = REPO_ROOT / "configs" / "data" / "concepts.yaml"
DEFAULT_PROFILES = REPO_ROOT / "configs" / "data" / "resource_profiles.yaml"


@dataclass(frozen=True)
class Concept:
    id: str
    name_zh: str
    value_type: str
    canonical_unit: str | None
    group: str
    resource: str
    provenance: str
    role: str
    parser: str
    valid_min: float | None
    valid_max: float | None
    levels: tuple[str, ...]
    derived_from: tuple[str, ...]
    rescale: str | None
    columns: tuple[str, ...]


@dataclass(frozen=True)
class ResourceProfile:
    name: str
    description: str
    visible: frozenset[str]
    hidden: frozenset[str]


class ConceptRegistry:
    def __init__(self, concepts: tuple[Concept, ...], version: int) -> None:
        ids = [item.id for item in concepts]
        if len(ids) != len(set(ids)):
            raise ValueError("概念 id 重复")
        known = set(ids)
        owners: dict[str, str] = {}
        for item in concepts:
            if item.derived_from and any(parent not in known for parent in item.derived_from):
                raise ValueError(f"{item.id} 的衍生来源不在注册表中")
            for column in item.columns:
                if column in owners:
                    raise ValueError(f"列 {column} 同时映射到 {owners[column]} 和 {item.id}")
                owners[column] = item.id
        self.concepts = concepts
        self.version = version
        self._by_id = {item.id: item for item in concepts}

    def __len__(self) -> int:
        return len(self.concepts)

    def __contains__(self, concept_id: str) -> bool:
        return concept_id in self._by_id

    def get(self, concept_id: str) -> Concept:
        return self._by_id[concept_id]

    @property
    def ids(self) -> tuple[str, ...]:
        return tuple(item.id for item in self.concepts)

    def measurements(self) -> tuple[Concept, ...]:
        return tuple(item for item in self.concepts if item.role == "measurement")

    def units(self) -> tuple[str, ...]:
        found: list[str] = []
        for item in self.concepts:
            unit = item.canonical_unit or ""
            if unit not in found:
                found.append(unit)
        return tuple(found)

    def provenances(self) -> tuple[str, ...]:
        found: list[str] = []
        for item in self.concepts:
            if item.provenance not in found:
                found.append(item.provenance)
        return tuple(found)

    def level_index(self, concept_id: str, token: str) -> int:
        levels = self.get(concept_id).levels
        if token not in levels:
            raise KeyError(token)
        return levels.index(token)


def load_concepts(path: Path | None = None) -> ConceptRegistry:
    source = Path(path) if path is not None else DEFAULT_CONCEPTS
    payload = yaml.safe_load(source.read_text(encoding="utf-8"))
    concepts = tuple(_concept(item) for item in payload["concepts"])
    return ConceptRegistry(concepts, version=int(payload.get("version", 1)))


def load_resource_profiles(path: Path | None = None) -> dict[str, ResourceProfile]:
    source = Path(path) if path is not None else DEFAULT_PROFILES
    payload = yaml.safe_load(source.read_text(encoding="utf-8"))
    profiles = {}
    for name, item in payload["profiles"].items():
        profiles[name] = ResourceProfile(
            name=name,
            description=str(item.get("description", "")),
            visible=frozenset(item["visible"]),
            hidden=frozenset(item["hidden"]),
        )
    return profiles


def _concept(item: dict) -> Concept:
    value_type = str(item["value_type"])
    if value_type not in {"continuous", "ordinal", "categorical"}:
        raise ValueError(f"{item['id']} 的值类型无法识别")
    role = str(item.get("role", "measurement"))
    mappings = item.get("mappings", {}).get("hualiao", {})
    columns = tuple(str(column) for column in mappings.get("columns", []))
    levels = tuple(str(level) for level in item.get("levels", []))
    if value_type in {"ordinal", "categorical"} and role == "measurement" and not levels:
        raise ValueError(f"{item['id']} 缺少取值等级")
    return Concept(
        id=str(item["id"]),
        name_zh=str(item["name_zh"]),
        value_type=value_type,
        canonical_unit=item.get("canonical_unit"),
        group=str(item["group"]),
        resource=str(item["resource"]),
        provenance=str(item["provenance"]),
        role=role,
        parser=str(item.get("parser", "number" if value_type == "continuous" else value_type)),
        valid_min=None if item.get("valid_min") is None else float(item["valid_min"]),
        valid_max=None if item.get("valid_max") is None else float(item["valid_max"]),
        levels=levels,
        derived_from=tuple(str(parent) for parent in item.get("derived_from", [])),
        rescale=item.get("rescale"),
        columns=columns,
    )
