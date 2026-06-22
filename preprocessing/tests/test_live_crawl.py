from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from quant_insight_agent.crawler import crawl_url


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Live crawl inspection test")
    parser.add_argument("--url", required=True, help="Live HTML or PDF URL to inspect")
    parser.add_argument("--timeout", type=float, default=20.0, help="Request timeout in seconds")
    parser.add_argument("--preview-chars", type=int, default=600, help="Preview length")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    result = crawl_url(args.url, timeout=args.timeout)

    print("LIVE CRAWL OK")
    print(f"URL: {result.url}")
    print(f"Source type: {result.source_type}")
    print(f"Content-Type: {result.content_type}")
    print(f"Title: {result.title}")
    print(f"Bytes: {result.content_length}")
    print(f"Extracted chars: {len(result.text)}")
    print("Preview:")
    print(result.text[: args.preview_chars] or "[no text extracted]")

    if result.content_length <= 0:
        print("FAIL: response was empty")
        return 1
    if not result.text.strip():
        print("FAIL: crawler did not extract any text")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
