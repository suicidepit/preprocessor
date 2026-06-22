from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any


SCHEMA = """
CREATE TABLE IF NOT EXISTS funds (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL UNIQUE,
    language TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS documents (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    fund_id INTEGER NOT NULL,
    title TEXT NOT NULL,
    source_path TEXT NOT NULL,
    raw_text TEXT NOT NULL,
    original_text TEXT NOT NULL DEFAULT '',
    cleaned_text TEXT NOT NULL,
    sentiment_label TEXT NOT NULL,
    sentiment_score REAL NOT NULL,
    keywords TEXT NOT NULL,
    entities TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (fund_id) REFERENCES funds(id)
);

CREATE TABLE IF NOT EXISTS document_chunks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    document_id INTEGER NOT NULL,
    chunk_index INTEGER NOT NULL,
    content TEXT NOT NULL,
    sentiment_label TEXT NOT NULL,
    sentiment_score REAL NOT NULL,
    FOREIGN KEY (document_id) REFERENCES documents(id)
);
"""


def connect(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(conn: sqlite3.Connection) -> None:
    conn.executescript(SCHEMA)
    columns = {
        str(row["name"])
        for row in conn.execute("PRAGMA table_info(documents)").fetchall()
    }
    if "original_text" not in columns:
        conn.execute("ALTER TABLE documents ADD COLUMN original_text TEXT NOT NULL DEFAULT ''")
    conn.execute(
        """
        UPDATE documents
        SET original_text = raw_text
        WHERE original_text = ''
        """
    )
    conn.commit()


def upsert_fund(conn: sqlite3.Connection, name: str, language: str) -> int:
    conn.execute(
        """
        INSERT INTO funds (name, language)
        VALUES (?, ?)
        ON CONFLICT(name) DO UPDATE SET language = excluded.language
        """,
        (name, language),
    )
    row = conn.execute("SELECT id FROM funds WHERE name = ?", (name,)).fetchone()
    conn.commit()
    return int(row["id"])


def insert_document(
    conn: sqlite3.Connection,
    *,
    fund_id: int,
    title: str,
    source_path: str,
    raw_text: str,
    original_text: str,
    cleaned_text: str,
    sentiment_label: str,
    sentiment_score: float,
    keywords: list[str],
    entities: list[str],
    chunks: list[dict[str, Any]],
) -> int:
    cursor = conn.execute(
        """
        INSERT INTO documents (
            fund_id,
            title,
            source_path,
            raw_text,
            original_text,
            cleaned_text,
            sentiment_label,
            sentiment_score,
            keywords,
            entities
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            fund_id,
            title,
            source_path,
            raw_text,
            original_text,
            cleaned_text,
            sentiment_label,
            sentiment_score,
            ", ".join(keywords),
            ", ".join(entities),
        ),
    )
    document_id = int(cursor.lastrowid)
    conn.executemany(
        """
        INSERT INTO document_chunks (
            document_id,
            chunk_index,
            content,
            sentiment_label,
            sentiment_score
        )
        VALUES (?, ?, ?, ?, ?)
        """,
        [
            (
                document_id,
                chunk["chunk_index"],
                chunk["content"],
                chunk["sentiment_label"],
                chunk["sentiment_score"],
            )
            for chunk in chunks
        ],
    )
    conn.commit()
    return document_id


def document_exists(conn: sqlite3.Connection, source_path: str) -> bool:
    row = conn.execute("SELECT 1 FROM documents WHERE source_path = ? LIMIT 1", (source_path,)).fetchone()
    return row is not None


def list_documents(conn: sqlite3.Connection) -> list[sqlite3.Row]:
    return conn.execute(
        """
        SELECT d.id, f.name AS fund_name, f.language, d.title, d.sentiment_label,
               d.sentiment_score, d.keywords, d.created_at
        FROM documents d
        JOIN funds f ON f.id = d.fund_id
        ORDER BY d.created_at DESC, d.id DESC
        """
    ).fetchall()


def search_documents(conn: sqlite3.Connection, query: str, limit: int = 3) -> list[sqlite3.Row]:
    terms = [term.strip().lower() for term in query.split() if term.strip()]
    if not terms:
        return []

    clauses = []
    parameters: list[Any] = []
    for term in terms:
        pattern = f"%{term}%"
        clauses.append(
            "(lower(d.cleaned_text) LIKE ? OR lower(d.keywords) LIKE ? OR lower(d.entities) LIKE ? OR lower(c.content) LIKE ?)"
        )
        parameters.extend([pattern, pattern, pattern, pattern])

    return conn.execute(
        f"""
        SELECT d.id, f.name AS fund_name, d.title, d.sentiment_label, d.sentiment_score,
               d.keywords, d.entities, c.content, c.chunk_index
        FROM documents d
        JOIN funds f ON f.id = d.fund_id
        LEFT JOIN document_chunks c ON c.document_id = d.id
        WHERE {" OR ".join(clauses)}
        ORDER BY d.sentiment_score DESC, d.id DESC
        LIMIT ?
        """,
        (*parameters, limit),
    ).fetchall()


def get_document_context(conn: sqlite3.Connection, document_id: int, limit: int = 5) -> list[sqlite3.Row]:
    return conn.execute(
        """
        SELECT chunk_index, content, sentiment_label, sentiment_score
        FROM document_chunks
        WHERE document_id = ?
        ORDER BY ABS(sentiment_score) DESC, chunk_index ASC
        LIMIT ?
        """,
        (document_id, limit),
    ).fetchall()
