# Architecture

## From a PDF page to an index

```mermaid
flowchart TD
    pdf["Verified 48-page PDF"] --> layout["PyMuPDF text blocks, glyph positions and bookmarks"]
    layout --> prose["Page and section aware paragraphs"]
    layout --> maths["Whole worked examples and checked equations"]
    layout --> tables["15 cell matrices from the saved page regions"]
    layout --> figures["18 figure crops and their saved descriptions"]
    prose --> chunks["367 chunks with stable IDs and citations"]
    maths --> chunks
    tables --> chunks
    figures --> chunks
    chunks --> index["SQLite: chunk payloads, MiniLM vectors and FTS5 terms"]
```

The extractor reads the printed page number from each header or footer and keeps the one-based PDF position for navigation. The title page is unnumbered, the next three pages use ii–iv, and chapter 1 begins on printed page 1 at PDF position 5. The extractor changes section at the heading on the actual page. Floating tables and figures follow the section encoded in their label. A section may start or end partway down a page. Each reference carries a specific page even when surrounding prose continues over the page boundary.

Each chunk has an ID, text, section, printed page, PDF position, type and label. Tables add rows and a caption. Figures add a crop filename, a caption and searchable descriptions of branches, axes, panel labels or plotted quantities. Formulas use an empty API label. MiniLM vectors are mean-pooled over non-padding tokens and normalized. A dense scan over 367 vectors fits comfortably in memory. Each service process loads one immutable snapshot of the index. Build-time checks compare the PDF, layout maps, extractor and generated files. A matching build reuses the chunk manifest, rendered crops and vector store. If chunk metadata changes while its indexed text stays the same, that passage's vector can be copied into the rebuilt index. Builds publish atomically and serialize file updates. Figure URLs retain the correct crop for their snapshot.

## From a question to an answer

1. FastAPI accepts the same question on the buffered JSON and NDJSON streaming routes. It trims whitespace and enforces the 2,000-character limit.
2. A process-local cache returns completed answers to identical questions. Concurrent callers share one computation and can join after it starts. A disconnected final subscriber cancels outstanding model work. Failures and partial streams stay out of the cache.
3. Search checks the exact reference map or a cached ranking. A first-time general question uses MiniLM and SQLite FTS5. Scoring uses precomputed type and section masks for the immutable index. Exercise prompts rank below explanations unless the request asks for an exercise.
4. Python first tries a structured table lookup, a decision-tree traversal, a supported calculation or a direct glossary entry. Each path needs evidence from the retrieved document. For a model-backed answer, the context is narrower for simple lookups. Comparisons and multi-part reasoning can use the full retrieval budget.
5. A shared HTTP client reads the model's stream. The service emits answer parts only when their evidence checks complete. Proposed arithmetic waits for Python operand validation and evaluation. The JSON route collects the same answer. A mid-stream provider failure sends an error, and the browser discards the incomplete answer.
6. The browser can display a cited page link and start loading its preview while more of the answer is being generated. It reuses evidence it has already fetched. The final response remains the source of truth for chat history.

## Code map

| Location | Responsibility |
| --- | --- |
| `app/ingest.py`, `data/` | PDF extraction, layout and visual transcriptions |
| `app/search.py` | Encoder download, persistent index, hybrid retrieval |
| `app/service.py`, `app/answer.py`, `app/claims.py`, `app/calculations.py` | Shared requests, model interaction, incremental evidence checks and arithmetic |
| `app/tables.py`, `app/tree.py` | Structured reasoning over retrieved cells and branches |
| `app/main.py`, `app/static/` | API contract, health, source previews and web interface |
| `tests/` | Reference questions, HTTP evaluation, contract and concurrency checks |
