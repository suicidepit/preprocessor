from __future__ import annotations

import os
from dataclasses import dataclass
import sqlite3
from sqlite3 import Row

from .db import get_document_context


DEFAULT_MODEL = "gpt-5.5"


@dataclass
class InterpretationResult:
    model: str
    answer: str
    prompt_context: str


def _build_context_block(conn: sqlite3.Connection, matches: list[Row], chunk_limit: int = 3) -> str:
    seen_docs: set[int] = set()
    sections: list[str] = []

    if not matches:
        return "No supporting documents were retrieved from the database."

    for row in matches:
        document_id = int(row["id"])
        if document_id in seen_docs:
            continue
        seen_docs.add(document_id)
        context_rows = get_document_context(conn, document_id, limit=chunk_limit)
        chunks = "\n".join(
            f"- chunk {chunk['chunk_index']} [{chunk['sentiment_label']} {chunk['sentiment_score']}]: {chunk['content']}"
            for chunk in context_rows
        )
        sections.append(
            "\n".join(
                [
                    f"Fund: {row['fund_name']}",
                    f"Title: {row['title']}",
                    f"Document sentiment: {row['sentiment_label']} {row['sentiment_score']}",
                    f"Keywords: {row['keywords']}",
                    f"Entities: {row['entities'] or 'n/a'}",
                    "Evidence:",
                    chunks,
                ]
            )
        )

    return "\n\n".join(sections)


def build_prompt(question: str, context_block: str) -> str:
    return (
        "You are a hedge-fund research interpretation assistant.\n"
        "Answer only from the provided database evidence.\n"
        "If the evidence is insufficient, say so plainly.\n"
        "Prefer a concise answer with explicit mention of which fund or document the conclusion comes from.\n\n"
        f"User question:\n{question}\n\n"
        f"Database evidence:\n{context_block}"
    )


def interpret_question(
    conn: sqlite3.Connection,
    question: str,
    matches: list[Row],
    *,
    model: str = DEFAULT_MODEL,
) -> InterpretationResult:
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise RuntimeError("The OpenAI SDK is not installed. Install project dependencies to use ask-llm.") from exc

    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not set.")

    context_block = _build_context_block(conn, matches)
    prompt = build_prompt(question, context_block)

    client = OpenAI(api_key=api_key)
    response = client.responses.create(
        model=model,
        input=prompt,
    )

    return InterpretationResult(
        model=model,
        answer=response.output_text.strip(),
        prompt_context=context_block,
    )
