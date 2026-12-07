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

The printed chapter pagination starts after the front matter. The extractor uses a one-based PDF index and changes section at the heading on the actual page. Floating tables and figures follow the section encoded in their label. A section may start or end partway down a page. Each reference carries a specific page even when surrounding prose continues over the page boundary.

Each chunk has an ID, text, section, PDF page, type and label. Tables add rows and a caption. Figures add a crop filename, a caption and searchable descriptions of branches, axes, panel labels or plotted quantities. Formulas use an empty API label. MiniLM vectors are mean-pooled over non-padding tokens and normalized. A dense scan over 367 vectors fits comfortably in memory. Both sides of retrieval use the same snapshot of the index.

## From a question to an answer

1. FastAPI validates a nonblank question of up to 2,000 characters.
2. Search combines cosine similarity with keyword rank and an exact-reference boost. Exercise prompts rank below explanatory passages unless the question asks about an exercise. The six highest-ranked chunks carry their original source records. When a question explicitly asks about a table or figure, the answer layer keeps the matching object type or label among those results and repeats table headers beside their cells.
3. Python can project matching table rows, read boolean comparisons, walk the loan tree, or substitute operands into recognized textbook formulas. These paths require the relevant retrieved evidence.
4. For other questions the chat model receives the question and the six excerpts. It proposes a short answer, excerpt IDs and a supporting quotation. For additional arithmetic it can supply a bounded expression. Python checks the allowed operations and operands and calculates the result.
5. The answer layer verifies referenced IDs and normalized quotations. It returns the source metadata stored in the index. Missing support produces an explicit abstention with an empty sources array. A connection or provider failure has a distinct HTTP error.
6. The browser uses the cited metadata to request the relevant table, crop, or passages on the cited page. Each source also opens the original PDF at that page.

## Code map

| Location | Responsibility |
| --- | --- |
| `app/ingest.py`, `data/` | PDF extraction, layout and visual transcriptions |
| `app/search.py` | Encoder download, persistent index, hybrid retrieval |
| `app/answer.py`, `app/calculations.py` | Model interaction, evidence checks and arithmetic |
| `app/tables.py`, `app/tree.py` | Structured reasoning over retrieved cells and branches |
| `app/main.py`, `app/static/` | API contract, health, source previews and web interface |
| `tests/` | Reference questions, HTTP evaluation, contract and concurrency checks |
