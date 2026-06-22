from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass
class RegistrySource:
    url: str
    kind: str
    max_links: int = 3
    include_patterns: list[str] | None = None
    exclude_patterns: list[str] | None = None
    allowed_domains: list[str] | None = None


@dataclass
class RegistryFund:
    name: str
    language: str
    enabled: bool
    notes: str
    sources: list[RegistrySource]


def load_registry(path: Path) -> list[RegistryFund]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    funds = []
    for item in payload["funds"]:
        sources = [
            RegistrySource(
                url=source["url"],
                kind=source["kind"],
                max_links=int(source.get("max_links", 3)),
                include_patterns=source.get("include_patterns"),
                exclude_patterns=source.get("exclude_patterns"),
                allowed_domains=source.get("allowed_domains"),
            )
            for source in item.get("sources", [])
        ]
        funds.append(
            RegistryFund(
                name=item["name"],
                language=item["language"],
                enabled=bool(item.get("enabled", True)),
                notes=item.get("notes", ""),
                sources=sources,
            )
        )
    return funds


def find_fund(path: Path, fund_name: str) -> RegistryFund:
    normalized = fund_name.strip().lower()
    for fund in load_registry(path):
        if fund.name.lower() == normalized:
            return fund
    raise KeyError(f"Fund not found in registry: {fund_name}")
