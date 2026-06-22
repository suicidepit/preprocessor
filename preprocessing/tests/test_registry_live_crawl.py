from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from quant_insight_agent.crawler import crawl_url, discover_links
from quant_insight_agent.registry import find_fund


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Registry-based live crawl inspection test")
    parser.add_argument("--registry", type=Path, default=ROOT / "registry" / "fund_registry.json")
    parser.add_argument("--fund", required=True, help="Fund name in the registry")
    parser.add_argument("--timeout", type=float, default=20.0)
    parser.add_argument("--max-docs", type=int, default=2)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    fund = find_fund(args.registry, args.fund)
    if not fund.enabled:
        print(f"FAIL: fund is disabled in registry: {fund.notes}")
        return 1
    if not fund.sources:
        print("FAIL: fund has no configured sources")
        return 1

    discovered: list[str] = []
    for source in fund.sources:
        if source.kind in {"page", "pdf"}:
            discovered.append(source.url)
        elif source.kind == "page_with_links":
            discovered.extend(
                discover_links(
                    source.url,
                    timeout=args.timeout,
                    allowed_domains=source.allowed_domains,
                    include_patterns=source.include_patterns,
                    exclude_patterns=source.exclude_patterns,
                    max_links=source.max_links,
                )
            )
        if len(discovered) >= args.max_docs:
            break

    discovered = discovered[: args.max_docs]
    if not discovered:
        print("FAIL: no candidate URLs discovered")
        return 1

    print("REGISTRY LIVE CRAWL OK")
    print(f"Fund: {fund.name}")
    for url in discovered:
        result = crawl_url(url, timeout=args.timeout)
        print(f"- {result.url} | {result.source_type} | {result.title} | chars={len(result.text)}")
        if not result.text.strip():
            print(f"FAIL: no text extracted from {result.url}")
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
