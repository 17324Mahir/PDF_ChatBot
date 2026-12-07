"""FastAPI entry point and optional evidence viewer."""
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, StringConstraints
from starlette.concurrency import run_in_threadpool

from .answer import ModelUnavailable, answer_question
from .search import BUILD, ROOT, Search

load_dotenv(ROOT / ".env")
STATIC = Path(__file__).with_name("static")
Kind = Literal["text", "table", "figure", "formula"]


class Ask(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: Annotated[str, StringConstraints(strict=True, strip_whitespace=True, min_length=1, max_length=2000)]


class Source(BaseModel):
    section: str
    page: int = Field(ge=1, le=48)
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
        import logging
        logging.getLogger("uvicorn.error").error("Could not load the book index: %s", exc)
        server.state.book = None
        server.state.index_error = "Book index unavailable. Run python -m app.ingest and python -m app.search, then restart."
    yield
    if server.state.book is not None:
        server.state.book.close()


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


@app.post("/ask", response_model=Answer)
async def ask(request: Ask):
    chunks = await run_in_threadpool(book().find, request.question)
    try:
        return await answer_question(request.question, chunks)
    except ModelUnavailable as exc:
        raise HTTPException(503, "Answer model unavailable. Check its URL, model name and API key.") from exc


@app.get("/evidence")
def evidence(section: str, page: Annotated[int, Query(ge=1, le=48)], type: Kind, label: str = ""):
    found = book().by_source.get((section, page, type, label))
    if not found:
        raise HTTPException(404, "Source not found")
    first = found[0]
    return {"text": "\n\n".join(c["text"] for c in found), "rows": first.get("rows"),
            "image": f"/figures/{first['image']}" if first.get("image") else None}


@app.get("/figures/{name}", include_in_schema=False)
def figure(name: str):
    # Only serve crops explicitly present in the indexed book.
    if name not in {c.get("image") for c in book().chunks} or Path(name).name != name:
        raise HTTPException(404, "Figure not found")
    path = BUILD / "figures" / name
    if not path.is_file():
        raise HTTPException(503, "Figure crop missing. Rebuild the book.")
    return FileResponse(path)


@app.get("/book.pdf", include_in_schema=False)
def original():
    path = ROOT / "data" / "Machine_Learning_Essentials.pdf"
    if not path.is_file():
        raise HTTPException(503, "Reference PDF missing")
    return FileResponse(path, media_type="application/pdf")
