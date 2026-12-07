# Machine Learning Essentials · PDF chatbot

Ask a question about the supplied 48-page textbook and inspect the evidence beside the answer. The same FastAPI service powers the browser and the required `POST /ask` endpoint. Citations use the page number in the PDF viewer, starting at 1.

## Run locally

Use Python 3.13, a Python build with SQLite FTS5, and a local or hosted OpenAI-compatible chat model that supports JSON output. Run the following from a fresh checkout.

```sh
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
python -m app.ingest
python -m app.search
```

The first index build downloads the pinned MiniLM encoder and tokenizer (about 91 MB) and verifies their checksums. Rebuilding reuses these files in `build/encoder/`. The reference PDF, search descriptions and table geometry are included in this private repository.

The default model settings target Ollama. With Ollama running on the same computer, download the model once, then start the API.

```sh
ollama pull qwen2.5:3b
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open [the chat](http://127.0.0.1:8000/) or [interactive API docs](http://127.0.0.1:8000/docs). If the Ollama service needs starting, run `ollama serve` in a separate terminal. A different provider can be configured with `LLM_BASE_URL` (including its `/v1` route), `LLM_MODEL` and `LLM_API_KEY` in `.env`. Requests time out after 120 seconds by default. Set `LLM_TIMEOUT_SECONDS` to change this. Secrets belong in the local, ignored `.env`.

The recorded evaluation used Qwen2.5-3B-Instruct Q4_K_M served by llama.cpp. To reproduce that configuration, serve the same GGUF with a 6,144-token context and set `LLM_BASE_URL=http://127.0.0.1:18766/v1` and `LLM_MODEL=qwen2.5:3b`.

```sh
llama-server -m Qwen2.5-3B-Instruct-Q4_K_M.gguf --alias qwen2.5:3b --host 127.0.0.1 --port 18766 -c 6144 -np 1
```

The GGUF is a separate model download. [Model file](https://huggingface.co/bartowski/Qwen2.5-3B-Instruct-GGUF/blob/main/Qwen2.5-3B-Instruct-Q4_K_M.gguf)

## Check it yourself

| Ask | What to check |
| --- | --- |
| Which algorithms are slow to scale to big data? | Look down the “Scales to big data” column. Only k-nearest neighbours and kernel SVM say “slow.” Table A.1.1, PDF p. 47. |
| Loan tree: income above 40k, debt ratio 0.5. Approve? | Reject. Follow the right branch from the root and the yes branch at the debt node. Figure 7.1.1, PDF p. 33. Change 0.5 to 0.45 and it should approve. |
| House-price model: 70 m², 5 years old. Price? | 40 + 2.1 × 70 − 1.5 × 5 = 179.5 thousand dollars, or $179,500. Section 3.2, PDF p. 16. |
| What would the house-price model predict for two houses that are both 5 years old, one of 70 m² and one of 90 m²? | For a house-price question, the same age and two areas yield $179,500 and $221,500. Each substitution should be shown. |
| What DOI does the textbook give for the original dropout paper? | An explicit “I don't know” and an empty sources list. |

```sh
curl -s http://127.0.0.1:8000/ask -H 'Content-Type: application/json' \
  -d '{"question":"Loan tree: income above 40k, debt ratio 0.5. Approve?"}'
```

```json
{"answer":"Reject. Income above 40000? yes. Debt ratio above 0.45? yes.","sources":[{"section":"7.1 Decision Trees","page":33,"type":"figure","label":"Figure 7.1.1"}]}
```

Invalid input returns HTTP 422. An unavailable book index or failed model request returns HTTP 503. `GET /health` checks the search index. Ask a text question such as “What does dropout do during training?” to also test the model connection.

Watch the [3-minute 23-second AI-produced walkthrough](demo/walkthrough.mp4) for an actual API transcript, the source pages and one mistake the first grader missed. It includes synthetic narration.

## How the book is read

- **Text and maths.** Definitions and paragraphs form short evidence units. The longest ordinary text chunk in this edition is 96 whitespace-delimited words. Keeping a complete table, equation or worked example takes precedence over size. The page 16 model stays with its units and coefficients. Four numbered equations have checked transcriptions because the PDF draws fraction bars and positions superscripts separately.
- **Tables.** PyMuPDF supplies text and positions. Small per-table maps identify row bands and column boundaries. Wrapped cell fragments are joined within their cell. The complete matrix, caption, section and page go into one chunk. This preserves the difference between “Needs scaling” and “Scales to big data” in the appendix.
- **Figures.** Each of the 18 vector drawings is rendered from a checked crop. Codex inspected those renders and wrote the committed descriptions in `data/figures.json`. The description and caption are embedded together. The loan diagram also has its thresholds, branch labels and leaves recorded as a tree. Rebuilding requires no vision API.
- **Search and answers.** A 384-dimensional MiniLM embedding finds related passages. SQLite FTS5 also ranks exact words, and explicit table or figure numbers get extra weight. The best six chunks go to the answer layer. Direct table filters, supported calculations and the loan decision use those chunks in Python. Other questions go to the chat model, which must quote its evidence. The server attaches the page metadata.
- **Bonuses.** The browser shows matching tables, figure crops, page links, earlier questions in the current tab and elapsed time. Refreshing clears the history. Questions are independent so a previous topic cannot silently change the meaning of the API request. Docker runs the same service.

## Limits

The layout maps and figure descriptions apply to this edition. Plot descriptions capture the labeled points and comparisons that were transcribed. Arbitrary coordinates read from a curve may be unavailable. Relevance and quote checks can still miss a valid paraphrase or accept an incomplete inference. Python checks the arithmetic of a model-proposed expression, but its choice of formula and operands still matters. Review the cited page when an answer is consequential. The test set was used during development. It measures these questions only.

## Tests and Docker

With the API running on port 8000, run the model-backed evaluation below. The runner saves individual answers, citations and request times. A nonzero exit means at least one case missed its criteria.

```sh
python -m unittest discover -s tests
python -m tests.evaluate --output build/evaluation.json
```

To run the application in Docker with a local Ollama service on the Docker Desktop host:

```sh
docker build -t essentials-chat .
docker run --rm -p 127.0.0.1:8000:8000 --env-file .env \
  -e LLM_BASE_URL=http://host.docker.internal:11434/v1 essentials-chat
```

The Docker image was built and exercised on Linux/arm64 through Docker Desktop. The smoke test covered all four brief examples, a model-backed text answer, table data and a figure image. The model must accept connections from the container. On native Linux, add `--add-host=host.docker.internal:host-gateway` and configure the model listener for that interface. For a hosted provider, use the configured `--env-file .env` and omit the local URL override.

[Architecture](ARCHITECTURE.md) · [Test report and observed failures](TEST_REPORT.md) · [AI use and authorship](AI_USAGE.md)
