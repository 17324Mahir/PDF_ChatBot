"""FastAPI entry point and optional evidence viewer."""
from contextlib import aclosing, asynccontextmanager
import json
import logging
from uuid import uuid4
from pathlib import Path
from typing import Annotated, Literal

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query, Response
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import AliasChoices, BaseModel, ConfigDict, Field, StringConstraints

from .answer import ModelUnavailable
from .service import AnswerService
from .search import BUILD, ROOT, Search

load_dotenv(ROOT / ".env")
STATIC = Path(__file__).with_name("static")
Kind = Literal["text", "table", "figure", "formula"]


class Ask(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: Annotated[str, StringConstraints(strict=True, strip_whitespace=True, min_length=1, max_length=2000)]


class Source(BaseModel):
    section: str
    page: int | str | None = Field(description="Page number printed in the book, or null for an unnumbered page.")
    pdf_page: int = Field(ge=1, le=48, description="One-based file position for opening the PDF.")
    type: Kind
    label: str


class Answer(BaseModel):
    answer: str
    sources: list[Source]


@asynccontextmanager
async def lifespan(server):
    try:
        server.state.book = Search()
        server.state.index_error = None
    except Exception as exc:
        # Keep the API reachable so an operator can distinguish setup from a bad question.
        logging.getLogger("uvicorn.error").error("Could not load the book index: %s", exc)
        server.state.book = None
        server.state.index_error = "Book index unavailable. Run python -m app.ingest and python -m app.search, then restart."
    index = server.state.book
    server.state.book_revision = uuid4().hex
    async with httpx.AsyncClient(timeout=120) as client:
        service = AnswerService(index, client) if index is not None else None
        server.state.answers = service
        try:
            yield
        finally:
            if service is not None:
                await service.close()
                index.close()


app = FastAPI(title="Machine Learning Essentials", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC), name="static")


def book() -> Search:
    if app.state.book is None:
        raise HTTPException(503, app.state.index_error)
    return app.state.book


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(STATIC / "index.html")


@app.get("/health")
def health():
    return {"status": "ready", "chunks": len(book().chunks)}


MODEL_ERROR = "Answer model unavailable. Check its URL, model name and API key."


def answer_service():
    if app.state.answers is None:
        raise HTTPException(503, app.state.index_error)
    return app.state.answers


@app.post("/ask", response_model=Answer)
async def ask(request: Ask, response: Response):
    try:
        async with aclosing(answer_service().events(request.question)) as events:
            async for event in events:
                if event["event"] == "done":
                    timing = event["timing"]
                    response.headers["Server-Timing"] = (
                        f"retrieval;dur={timing['retrieval_ms']:.2f}, generation;dur={timing['generation_ms']:.2f}"
                    )
                    return {"answer": event["answer"], "sources": event["sources"]}
    except ModelUnavailable as exc:
        raise HTTPException(503, MODEL_ERROR) from exc


@app.post("/ask/stream", response_class=StreamingResponse)
async def ask_stream(request: Ask):
    service = answer_service()

    async def lines():
        try:
            async with aclosing(service.events(request.question)) as events:
                async for event in events:
                    yield json.dumps(event, ensure_ascii=False) + "\n"
        except ModelUnavailable:
            yield json.dumps({"event": "error", "message": MODEL_ERROR}) + "\n"
        except Exception:
            logging.getLogger("uvicorn.error").exception("Could not finish the answer stream")
            yield json.dumps({"event": "error", "message": "The server could not finish the answer."}) + "\n"

    return StreamingResponse(lines(), media_type="application/x-ndjson",
                             headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no",
                                      "X-Book-Revision": app.state.book_revision})


@app.get("/evidence")
def evidence(
    section: str,
    pdf_page: Annotated[int, Query(ge=1, le=48, validation_alias=AliasChoices("pdf_page", "page"))],
    type: Kind,
    label: str = "",
):
    found = book().by_source.get((section, pdf_page, type, label))
    if not found:
        raise HTTPException(404, "Source not found")
    first = found[0]
    return {"text": "\n\n".join(c["text"] for c in found), "rows": first.get("rows"),
            "image": f"/figures/{first['image']}" if first.get("image") else None}


@app.get("/figures/{name}", include_in_schema=False)
def figure(name: str):
    # Only serve crops explicitly present in the indexed book.
    filename = book().figure_files.get(name)
    if filename is None or Path(name).name != name:
        raise HTTPException(404, "Figure not found")
    path = BUILD / "figures" / filename
    if not path.is_file():
        raise HTTPException(503, "Figure crop missing. Rebuild the book.")
    return FileResponse(path)


@app.get("/book.pdf", include_in_schema=False)
def original():
    path = ROOT / "data" / "Machine_Learning_Essentials.pdf"
    if not path.is_file():
        raise HTTPException(503, "Reference PDF missing")
    return FileResponse(path, media_type="application/pdf")
