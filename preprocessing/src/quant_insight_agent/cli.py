from __future__ import annotations

import argparse
from pathlib import Path

from .config import DEFAULT_DB_PATH, DEFAULT_REGISTRY_PATH
from .crawler import crawl_url, discover_links
from .db import connect, document_exists, init_db, insert_document, list_documents, search_documents, upsert_fund
from .llm import DEFAULT_MODEL, interpret_question
from .preprocess import DocumentQualityError, summarize_document
from .registry import RegistryFund, RegistrySource, find_fund, load_registry


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Quant Insight Agent MVP")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB_PATH, help="Path to SQLite database file")
    parser.add_argument(
        "--registry",
        type=Path,
        default=DEFAULT_REGISTRY_PATH,
        help="Path to fund registry JSON"
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("init-db", help="Create the SQLite schema")
    subparsers.add_parser("reset-db", help="Delete and recreate the SQLite database")

    ingest = subparsers.add_parser("ingest-file", help="Ingest a text or markdown file")
    ingest.add_argument("--fund", required=True, help="Fund name")
    ingest.add_argument("--language", required=True, choices=["en", "de"], help="Document language")
    ingest.add_argument("--title", required=True, help="Document title")
    ingest.add_argument("--path", type=Path, required=True, help="Path to a .txt or .md document")

    ingest_url = subparsers.add_parser("ingest-url", help="Fetch an HTML/PDF URL and ingest it")
    ingest_url.add_argument("--fund", required=True, help="Fund name")
    ingest_url.add_argument("--language", required=True, choices=["en", "de"], help="Document language")
    ingest_url.add_argument("--url", required=True, help="Live URL to crawl")
    ingest_url.add_argument("--title", help="Optional document title override")
    ingest_url.add_argument("--timeout", type=float, default=20.0, help="Request timeout in seconds")

    subparsers.add_parser("list-docs", help="List ingested documents")

    inspect = subparsers.add_parser("crawl-inspect", help="Fetch a live URL and print crawl diagnostics")
    inspect.add_argument("--url", required=True, help="Live URL to inspect")
    inspect.add_argument("--timeout", type=float, default=20.0, help="Request timeout in seconds")
    inspect.add_argument("--preview-chars", type=int, default=600, help="Preview length for extracted text")

    subparsers.add_parser("list-registry", help="List registry funds and crawl status")

    crawl_fund = subparsers.add_parser("crawl-fund", help="Crawl one fund from the registry")
    crawl_fund.add_argument("--fund", required=True, help="Fund name from the registry")
    crawl_fund.add_argument("--timeout", type=float, default=20.0, help="Request timeout in seconds")
    crawl_fund.add_argument("--max-docs", type=int, default=3, help="Maximum documents to ingest")
    crawl_fund.add_argument("--inspect-only", action="store_true", help="Discover and print URLs without ingesting")

    crawl_all = subparsers.add_parser("crawl-all", help="Crawl all enabled funds from the registry")
    crawl_all.add_argument("--timeout", type=float, default=20.0, help="Request timeout in seconds")
    crawl_all.add_argument("--max-docs-per-fund", type=int, default=2, help="Maximum documents to ingest per fund")
    crawl_all.add_argument("--limit-funds", type=int, default=0, help="Optional cap on enabled funds to crawl")

    ask = subparsers.add_parser("ask", help="Search stored documents and print a lightweight answer")
    ask.add_argument("query", help="User question or keyword query")
    ask.add_argument("--limit", type=int, default=3, help="Maximum number of matched documents")

    ask_llm = subparsers.add_parser("ask-llm", help="Retrieve DB evidence and ask the OpenAI model for an answer")
    ask_llm.add_argument("query", help="User question")
    ask_llm.add_argument("--limit", type=int, default=3, help="Maximum number of matched documents")
    ask_llm.add_argument("--model", default=DEFAULT_MODEL, help="OpenAI model name")
    ask_llm.add_argument("--show-context", action="store_true", help="Print retrieved DB context before the answer")

    return parser


def cmd_init_db(db_path: Path) -> None:
    with connect(db_path) as conn:
        init_db(conn)
    print(f"Initialized database at {db_path}")


def cmd_reset_db(db_path: Path) -> None:
    if db_path.exists():
        db_path.unlink()
        print(f"Deleted database at {db_path}")
    with connect(db_path) as conn:
        init_db(conn)
    print(f"Initialized database at {db_path}")


def cmd_ingest_file(db_path: Path, *, fund: str, language: str, title: str, path: Path) -> None:
    raw_text = path.read_text(encoding="utf-8")
    _store_document(
        db_path,
        fund=fund,
        language=language,
        title=title,
        source_path=str(path),
        raw_text=raw_text,
    )


def _store_document(
    db_path: Path,
    *,
    fund: str,
    language: str,
    title: str,
    source_path: str,
    raw_text: str,
) -> None:
    summary = summarize_document(raw_text, language=language)

    with connect(db_path) as conn:
        init_db(conn)
        fund_id = upsert_fund(conn, fund, language)
        document_id = insert_document(
            conn,
            fund_id=fund_id,
            title=title,
            source_path=source_path,
            raw_text=raw_text,
            original_text=raw_text,
            cleaned_text=str(summary["cleaned_text"]),
            sentiment_label=str(summary["sentiment_label"]),
            sentiment_score=float(summary["sentiment_score"]),
            keywords=list(summary["keywords"]),
            entities=list(summary["entities"]),
            chunks=list(summary["chunks"]),
        )

    print(f"Ingested document {document_id} for {fund}")
    print(f"Sentiment: {summary['sentiment_label']} ({summary['sentiment_score']})")
    print(f"Keywords: {', '.join(summary['keywords']) or 'n/a'}")


def cmd_ingest_url(
    db_path: Path,
    *,
    fund: str,
    language: str,
    url: str,
    title: str | None,
    timeout: float,
) -> None:
    result = crawl_url(url, timeout=timeout)
    effective_title = title or result.title
    _store_document(
        db_path,
        fund=fund,
        language=language,
        title=effective_title,
        source_path=result.url,
        raw_text=result.text,
    )
    print(f"Fetched {result.source_type} from {result.url}")
    print(f"Content-Type: {result.content_type}")
    print(f"Bytes: {result.content_length}")


def cmd_crawl_inspect(*, url: str, timeout: float, preview_chars: int) -> None:
    result = crawl_url(url, timeout=timeout)
    preview = result.text[:preview_chars]
    print(f"URL: {result.url}")
    print(f"Source type: {result.source_type}")
    print(f"Content-Type: {result.content_type}")
    print(f"Title: {result.title}")
    print(f"Bytes: {result.content_length}")
    print(f"Extracted chars: {len(result.text)}")
    print("Preview:")
    print(preview or "[no text extracted]")


def cmd_list_registry(registry_path: Path) -> None:
    funds = load_registry(registry_path)
    for fund in funds:
        status = "enabled" if fund.enabled else "disabled"
        print(f"{fund.name} ({fund.language}) | {status} | sources: {len(fund.sources)} | {fund.notes}")


def _discover_registry_urls(fund: RegistryFund, timeout: float, max_docs: int) -> list[str]:
    discovered: list[str] = []
    for source in fund.sources:
        if source.kind == "page":
            discovered.append(source.url)
        elif source.kind == "pdf":
            discovered.append(source.url)
        elif source.kind == "page_with_links":
            links = discover_links(
                source.url,
                timeout=timeout,
                allowed_domains=source.allowed_domains,
                include_patterns=source.include_patterns,
                exclude_patterns=source.exclude_patterns,
                max_links=source.max_links,
            )
            discovered.extend(links)
        if len(discovered) >= max_docs:
            break
    unique = []
    for url in discovered:
        if url not in unique:
            unique.append(url)
        if len(unique) >= max_docs:
            break
    return unique


def _ingest_registry_url(db_path: Path, fund: RegistryFund, url: str, timeout: float) -> str:
    result = crawl_url(url, timeout=timeout)
    _store_document(
        db_path,
        fund=fund.name,
        language=fund.language,
        title=result.title,
        source_path=result.url,
        raw_text=result.text,
    )
    return result.source_type


def cmd_crawl_fund(
    db_path: Path,
    registry_path: Path,
    *,
    fund_name: str,
    timeout: float,
    max_docs: int,
    inspect_only: bool,
) -> None:
    fund = find_fund(registry_path, fund_name)
    if not fund.enabled:
        print(f"{fund.name} is disabled in the registry: {fund.notes}")
        return
    if not fund.sources:
        print(f"{fund.name} has no configured sources.")
        return

    urls = _discover_registry_urls(fund, timeout=timeout, max_docs=max_docs)
    if not urls:
        print(f"No candidate URLs discovered for {fund.name}")
        return

    print(f"{fund.name} candidates:")
    for url in urls:
        print(f"- {url}")

    if inspect_only:
        return

    ingested = 0
    skipped = 0
    with connect(db_path) as conn:
        init_db(conn)
        existing = {url for url in urls if document_exists(conn, url)}

    for url in urls:
        if url in existing:
            skipped += 1
            print(f"Skipped existing: {url}")
            continue
        try:
            source_type = _ingest_registry_url(db_path, fund, url, timeout)
            ingested += 1
            print(f"Ingested {source_type}: {url}")
        except DocumentQualityError as exc:
            skipped += 1
            print(f"Skipped low-quality content: {url} | {exc}")
        except Exception as exc:
            print(f"Failed: {url} | {exc}")
    print(f"Completed {fund.name}: ingested={ingested}, skipped={skipped}")


def cmd_crawl_all(
    db_path: Path,
    registry_path: Path,
    *,
    timeout: float,
    max_docs_per_fund: int,
    limit_funds: int,
) -> None:
    funds = [fund for fund in load_registry(registry_path) if fund.enabled]
    if limit_funds > 0:
        funds = funds[:limit_funds]
    for fund in funds:
        print(f"=== {fund.name} ===")
        try:
            cmd_crawl_fund(
                db_path,
                registry_path,
                fund_name=fund.name,
                timeout=timeout,
                max_docs=max_docs_per_fund,
                inspect_only=False,
            )
        except Exception as exc:
            print(f"Failed fund {fund.name}: {exc}")


def cmd_list_docs(db_path: Path) -> None:
    with connect(db_path) as conn:
        init_db(conn)
        rows = list_documents(conn)

    if not rows:
        print("No documents ingested yet.")
        return

    for row in rows:
        print(
            f"[{row['id']}] {row['fund_name']} ({row['language']}) | {row['title']} | "
            f"{row['sentiment_label']} {row['sentiment_score']} | keywords: {row['keywords']}"
        )


def cmd_ask(db_path: Path, *, query: str, limit: int) -> None:
    with connect(db_path) as conn:
        init_db(conn)
        rows = search_documents(conn, query, limit=limit)

    if not rows:
        print("No matching documents found.")
        return

    print(f"Question: {query}")
    print("Best matches:")
    for row in rows:
        excerpt = (row["content"] or "")[:220]
        print(
            f"- {row['fund_name']} | {row['title']} | {row['sentiment_label']} {row['sentiment_score']}\n"
            f"  Keywords: {row['keywords']}\n"
            f"  Entities: {row['entities'] or 'n/a'}\n"
            f"  Excerpt: {excerpt}"
        )


def cmd_ask_llm(
    db_path: Path,
    *,
    query: str,
    limit: int,
    model: str,
    show_context: bool,
) -> None:
    with connect(db_path) as conn:
        init_db(conn)
        rows = search_documents(conn, query, limit=limit)
        if not rows:
            print("No matching documents found.")
            return
        try:
            result = interpret_question(conn, query, rows, model=model)
        except RuntimeError as exc:
            print(str(exc))
            return

    if show_context:
        print("Retrieved context:")
        print(result.prompt_context)
        print("")

    print(f"Model: {result.model}")
    print("Answer:")
    print(result.answer)


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "init-db":
        cmd_init_db(args.db)
    elif args.command == "reset-db":
        cmd_reset_db(args.db)
    elif args.command == "ingest-file":
        cmd_ingest_file(args.db, fund=args.fund, language=args.language, title=args.title, path=args.path)
    elif args.command == "ingest-url":
        cmd_ingest_url(
            args.db,
            fund=args.fund,
            language=args.language,
            url=args.url,
            title=args.title,
            timeout=args.timeout,
        )
    elif args.command == "list-docs":
        cmd_list_docs(args.db)
    elif args.command == "crawl-inspect":
        cmd_crawl_inspect(url=args.url, timeout=args.timeout, preview_chars=args.preview_chars)
    elif args.command == "list-registry":
        cmd_list_registry(args.registry)
    elif args.command == "crawl-fund":
        cmd_crawl_fund(
            args.db,
            args.registry,
            fund_name=args.fund,
            timeout=args.timeout,
            max_docs=args.max_docs,
            inspect_only=args.inspect_only,
        )
    elif args.command == "crawl-all":
        cmd_crawl_all(
            args.db,
            args.registry,
            timeout=args.timeout,
            max_docs_per_fund=args.max_docs_per_fund,
            limit_funds=args.limit_funds,
        )
    elif args.command == "ask":
        cmd_ask(args.db, query=args.query, limit=args.limit)
    elif args.command == "ask-llm":
        cmd_ask_llm(
            args.db,
            query=args.query,
            limit=args.limit,
            model=args.model,
            show_context=args.show_context,
        )


if __name__ == "__main__":
    main()
