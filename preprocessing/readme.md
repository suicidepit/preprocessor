# Quant Insight Agent MVP

Python-only MVP for ingesting hedge fund commentary, preprocessing German and English text, storing structured signals in SQLite, and answering lightweight research queries from stored data.

## Current scope

Three layers:

1. Crawl / ingest
2. Preprocess and store
3. Retrieval for later LLM interpretation

This MVP now supports both local file ingestion and live URL ingestion while keeping the preprocessing and storage path the same.

## Implemented architecture

`src/quant_insight_agent/cli.py`

- package entrypoint is also installed as `quant-agent`
- `init-db`: create SQLite schema
- `ingest-file`: read a `.txt` or `.md` document and store extracted signals
- `ingest-url`: fetch an HTML or PDF URL and store extracted signals
- `crawl-inspect`: fetch a live URL and print crawl diagnostics without writing to the DB
- `list-registry`: show the seeded hedge fund crawl registry
- `crawl-fund`: discover and ingest live sources for one fund from the registry
- `crawl-all`: run the enabled registry entries
- `list-docs`: inspect stored documents
- `ask`: search stored documents and return the best matches
- `ask-llm`: retrieve DB evidence and generate an answer with the OpenAI Responses API

`src/quant_insight_agent/preprocess.py`

- text cleaning
- spaCy-based sentence splitting
- spaCy-based tokenization and lemmatization
- spaCy stopword filtering
- keyword extraction
- entity extraction
- finance-aware sentiment heuristics

`src/quant_insight_agent/db.py`

- stores funds
- stores documents
- stores sentence-level chunks with sentiment

`src/quant_insight_agent/crawler.py`

- fetches live URLs
- extracts text from HTML pages
- extracts text from PDFs when `pypdf` is installed
- feeds crawled text into the same preprocessing path used for local files

`registry/fund_registry.json`

- seeded hedge fund registry derived from the README target list
- stores crawl URLs, discovery mode, domain filters, and per-fund notes

## Why Python only

Python is enough for the first version because it covers:

- crawling and file ingestion
- multilingual text preprocessing
- finance-specific heuristics
- database writes and reads
- later LLM integration

Java is not needed for the MVP. TypeScript is only needed later if you want a web UI.

## LLM interpretation layer

The backend-only LLM layer is implemented with the OpenAI Python SDK and the Responses API.

Requirements:

- set `OPENAI_API_KEY` in your environment
- use the `ask-llm` CLI command

Example:

```bash
export OPENAI_API_KEY=your_key_here
PYTHONPATH=src python3 -m quant_insight_agent.cli ask-llm "What is AQR's recent stance?" --limit 3
```

How it works:

1. search SQLite for relevant documents/chunks
2. build a grounded prompt from stored evidence
3. call the OpenAI Responses API
4. print the model answer in the terminal

## Sentiment rule for finance language

Generic sentiment is not reliable for terms like `premium`.

Examples:

- `trading at a premium` -> usually cautious or negative
- `premium to NAV` -> usually negative
- `equity risk premium remains attractive` -> can be positive
- `premium pricing power` -> positive

The MVP handles this with phrase-level heuristics instead of assigning one fixed polarity to the word itself.

## spaCy preprocessing

Preprocessing now uses `spaCy` as the NLP engine.

Recommended model packages:

- English: `en_core_web_sm`
- German: `de_core_news_sm`

Install example:

```bash
pip install -e .
python3 -m spacy download en_core_web_sm
python3 -m spacy download de_core_news_sm
```

If the model packages are not installed, the code falls back to blank spaCy pipelines for tokenization and sentence splitting. That keeps ingestion runnable, but named entity extraction and lemmatization quality will be weaker.

## Crawl support

The crawler supports:

- HTML pages
- plain text pages
- PDF documents

Notes:

- HTML and plain text crawling work with the Python standard library.
- PDF extraction uses `pypdf`.
- the database schema did not change; crawled text is stored exactly like file-ingested text.
- the registry crawler discovers candidate document URLs from official source pages and then crawls each discovered page or PDF live.

## Registry-driven crawling

The registry is stored at `registry/fund_registry.json`.

Current status:

- seeded and enabled with verified or likely official source pages for `Bridgewater Associates`, `AQR Capital Management`, `Man Group`, and several German managers
- `Citadel` is seeded but may block non-browser requests with Cloudflare
- some funds are intentionally disabled until their publication pages are reviewed

This is deliberate: the registry is executable now, but it stays conservative where official publication paths are unclear.

## Project structure

```text
.
├── pyproject.toml
├── readme.md
├── registry/
│   └── fund_registry.json
├── sample_docs/
│   └── citadel_note.txt
├── tests/
│   ├── test_live_crawl.py
│   └── test_registry_live_crawl.py
└── src/
    └── quant_insight_agent/
        ├── __init__.py
        ├── cli.py
        ├── config.py
        ├── crawler.py
        ├── db.py
        ├── llm.py
        ├── registry.py
        └── preprocess.py
```

## Quick start

Install the package:

```bash
pip install -e .
```

Create the database:

```bash
PYTHONPATH=src python3 -m quant_insight_agent.cli init-db
```

Ingest the sample document:

```bash
PYTHONPATH=src python3 -m quant_insight_agent.cli ingest-file \
  --fund "Citadel" \
  --language en \
  --title "Sample note" \
  --path sample_docs/citadel_note.txt
```

List stored documents:

```bash
PYTHONPATH=src python3 -m quant_insight_agent.cli list-docs
```

Ask a query:

```bash
PYTHONPATH=src python3 -m quant_insight_agent.cli ask "citadel stance premium"
```

Inspect a live crawl without storing anything:

```bash
PYTHONPATH=src python3 -m quant_insight_agent.cli crawl-inspect \
  --url "https://example.com"
```

Ingest a live URL into the database:

```bash
PYTHONPATH=src python3 -m quant_insight_agent.cli ingest-url \
  --fund "Citadel" \
  --language en \
  --title "Example page" \
  --url "https://example.com"
```

You can run the same commands through the installed entrypoint instead of `PYTHONPATH=src python3 -m quant_insight_agent.cli`, for example:

```bash
quant-agent list-registry
```

Run the live crawl test file:

```bash
python3 tests/test_live_crawl.py --url "https://example.com"
```

The live crawl test is intentionally narrow: it only checks that a real URL can be fetched and that non-empty text is extracted.

List the seeded registry:

```bash
PYTHONPATH=src python3 -m quant_insight_agent.cli list-registry
```

Inspect candidate URLs for one fund without writing to the DB:

```bash
PYTHONPATH=src python3 -m quant_insight_agent.cli crawl-fund \
  --fund "Bridgewater Associates" \
  --inspect-only
```

Ingest live documents for one fund from the registry:

```bash
PYTHONPATH=src python3 -m quant_insight_agent.cli crawl-fund \
  --fund "Bridgewater Associates" \
  --max-docs 2
```

Run the registry live crawl test:

```bash
python3 tests/test_registry_live_crawl.py --fund "Bridgewater Associates"
```

## Fixed target funds

German:

- lupus alpha
- feri
- dws
- Allianz Global Investors
- Union Investment
- Quoniam Asset Management
- Acatis Investment
- Flossbach von Storch

English:

- Citadel
- Bridgewater Associates
- AQR Capital Management
- Man Group
- D. E. Shaw
- Two Sigma

## Next steps

The next meaningful additions are:

1. crawl scheduling and per-fund source configuration
2. improve retrieval ranking before LLM synthesis
3. chunk embeddings and semantic retrieval
4. stronger finance-specific classification on top of spaCy
