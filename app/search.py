"""Hybrid search over the single reference book. Build with python -m app.search."""
from contextlib import closing
from functools import lru_cache
import hashlib
import inspect
import json
import os
from pathlib import Path
import re
import sqlite3
import tempfile
from threading import Lock
import unicodedata

import httpx
import numpy as np
import onnxruntime as ort
import pymupdf
from tokenizers import Tokenizer, __version__ as tokenizers_version

from .build_cache import build_lock, file_digest
from .ingest import BOOK
from .page_labels import printed_page_label
from .navigation import page_targets, target_indices

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build"
DATABASE = BUILD / "book.sqlite3"
ENCODER = BUILD / "encoder"
REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
MODEL_URL = f"https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/{REVISION}"
VECTOR_BYTES = 384 * np.dtype("float32").itemsize
FILES = {
    "tokenizer.json": ("tokenizer.json", "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037"),
    "model.onnx": ("onnx/model.onnx", "6fd5d72fe4589f189f8ebc006442dbb529bb7ce38f8082112682524616046452"),
}


def ensure_encoder():
    ENCODER.mkdir(parents=True, exist_ok=True)
    for name, (remote_name, digest) in FILES.items():
        path = ENCODER / name
        if path.exists() and file_digest(path) == digest:
            continue
        with tempfile.NamedTemporaryFile(dir=ENCODER, delete=False) as file:
            temp = Path(file.name)
        try:
            with httpx.stream("GET", f"{MODEL_URL}/{remote_name}", timeout=90, follow_redirects=True) as response:
                response.raise_for_status()
                with temp.open("wb") as file:
                    for part in response.iter_bytes():
                        file.write(part)
            if file_digest(temp) != digest:
                raise ValueError(f"Encoder checksum mismatch for {name}")
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


class Encoder:
    def __init__(self):
        self.tokenizer = Tokenizer.from_file(str(ENCODER / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=256)
        self.tokenizer.enable_padding()
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        self.model = ort.InferenceSession(str(ENCODER / "model.onnx"), options,
                                          providers=["CPUExecutionProvider"])

    def encode(self, texts):
        encoded = self.tokenizer.encode_batch(texts)
        inputs = {name: np.array([getattr(e, attr) for e in encoded], dtype=np.int64)
                  for name, attr in (("input_ids", "ids"), ("attention_mask", "attention_mask"),
                                     ("token_type_ids", "type_ids"))}
        states = self.model.run(None, inputs)[0]
        mask = inputs["attention_mask"][:, :, None]
        pooled = (states * mask).sum(axis=1) / mask.sum(axis=1).clip(min=1)
        return (pooled / np.linalg.norm(pooled, axis=1, keepdims=True).clip(min=1e-12)).astype("float32")


def index_text(chunk):
    return " ".join([chunk["section"], chunk["label"], chunk["text"]])


def cached_vectors(database, encoder_key, input_hash, count):
    """Return (is_current, reusable_vectors); handle pre-cache indexes on rebuild."""
    if database.is_file():
        try:
            with closing(sqlite3.connect(f"{database.as_uri()}?mode=ro", uri=True)) as db:
                key, digest = db.execute("SELECT encoder, inputs FROM build_info").fetchone()
                if key != encoder_key or db.execute("PRAGMA quick_check").fetchone() != ("ok",):
                    return False, {}
                if digest == input_hash:
                    # SQLite's structural integrity check accepts truncated but valid BLOBs.
                    total, valid = db.execute("SELECT count(*), sum(length(vector) = ?) FROM chunks",
                                              (VECTOR_BYTES,)).fetchone()
                    if total == valid == count and db.execute("SELECT count(*) FROM terms").fetchone()[0] == count:
                        return True, {}
                rows = db.execute("SELECT payload, vector FROM chunks")
                return False, {index_text(json.loads(payload)): vec for payload, vec in rows
                               if len(vec) == VECTOR_BYTES}
        except (sqlite3.DatabaseError, TypeError, ValueError, KeyError):
            pass
    return False, {}


def build_index():
    with build_lock(BUILD):
        content = (BUILD / "chunks.json").read_bytes()
        chunks = json.loads(content)
        if not chunks or len({c["id"] for c in chunks}) != len(chunks):
            raise ValueError("Expected nonempty chunks with unique IDs")
        ensure_encoder()
        # The stored vector depends on tokenization, pooling and model weights.
        spec = [REVISION, FILES, inspect.getsource(Encoder), tokenizers_version, ort.__version__, np.__version__]
        encoder_key = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
        input_hash = hashlib.sha256(content + inspect.getsource(index_text).encode() + b"fts5-porter-v1").hexdigest()
        current, vectors = cached_vectors(DATABASE, encoder_key, input_hash, len(chunks))
        if current:
            print(f"Reused complete index for {len(chunks)} chunks")
            return

        texts = [index_text(chunk) for chunk in chunks]
        missing = list(dict.fromkeys(words for words in texts if words not in vectors))
        if missing:
            encoder = Encoder()
            for start in range(0, len(missing), 16):
                batch = missing[start:start + 16]
                vectors.update((words, vector.tobytes()) for words, vector in zip(batch, encoder.encode(batch)))

        fd, name = tempfile.mkstemp(dir=BUILD, suffix=".sqlite3")
        os.close(fd)
        temp = Path(name)
        try:
            with closing(sqlite3.connect(temp)) as db, db:
                db.execute("CREATE TABLE build_info (encoder TEXT NOT NULL, inputs TEXT NOT NULL)")
                db.execute("INSERT INTO build_info VALUES (?,?)", (encoder_key, input_hash))
                db.execute("CREATE TABLE chunks (payload TEXT NOT NULL, vector BLOB NOT NULL)")
                db.execute("CREATE VIRTUAL TABLE terms USING fts5(body, tokenize='porter unicode61')")
                db.executemany("INSERT INTO chunks VALUES (?,?)",
                               ((json.dumps(c, ensure_ascii=False), vectors[t]) for c, t in zip(chunks, texts)))
                db.executemany("INSERT INTO terms (rowid,body) VALUES (?,?)", enumerate(texts, 1))
            temp.replace(DATABASE)
        finally:
            temp.unlink(missing_ok=True)
    print(f"Indexed {len(chunks)} chunks in {DATABASE.name}; embedded {len(missing)} distinct passages")


STOP = set("a an and are as at be book by can do does for from how i in into is it me of on or should that the their there these this to was what which with would you".split())
REF = re.compile(r"\b(table|figure|fig\.?)\s+([a-z0-9]+\.\d+\.\d+)\b", re.I)


def upgrade_legacy_pages(chunks):
    """Resolve printed labels in memory when an older index stores only PDF positions."""
    legacy = [chunk for chunk in chunks if "pdf_page" not in chunk]
    if legacy:
        with pymupdf.open(BOOK) as book:
            positions = {chunk["page"] for chunk in legacy}
            labels = {n: printed_page_label(book[n - 1]) for n in positions}
        for chunk in legacy:
            position = chunk["page"]
            chunk.update(pdf_page=position, page=labels[position])


class Search:
    def __init__(self):
        self.encoder = Encoder()
        # Retain one immutable snapshot for both lexical and dense rankings while
        # a fresh index may be atomically published on disk.
        self.read_lock = Lock()
        self.db = sqlite3.connect(":memory:", check_same_thread=False)
        with closing(sqlite3.connect(f"{DATABASE.as_uri()}?mode=ro", uri=True)) as disk:
            disk.backup(self.db)
        self.db.execute("PRAGMA query_only=ON")
        rows = self.db.execute("SELECT payload,vector FROM chunks ORDER BY rowid").fetchall()
        self.chunks = [json.loads(row[0]) for row in rows]
        upgrade_legacy_pages(self.chunks)
        self.matrix = np.vstack([np.frombuffer(row[1], dtype="float32") for row in rows])
        self.by_source = {}
        self.figure_files = {}
        self.label_indices = {}
        self.type_masks = {kind: np.array([c["type"] == kind for c in self.chunks])
                           for kind in ("table", "figure", "formula")}
        self.structured = self.type_masks["table"] | self.type_masks["figure"] | self.type_masks["formula"]
        sections = [c["section"].lower() for c in self.chunks]
        self.exercises = np.array(["exercises" in section for section in sections])
        self.front_matter = np.array([section in {"contents", "title page"} for section in sections])
        self.title_indices = tuple(i for i, section in enumerate(sections) if section == "title page")
        self.preface = np.array([section == "preface" for section in sections])
        for index, chunk in enumerate(self.chunks):
            if chunk["label"]:
                self.label_indices[chunk["label"].lower()] = index
            if chunk.get("image"):
                self.figure_files[chunk["image"]] = chunk["image"]
                self.figure_files[f"{chunk['id']}.png"] = chunk["image"]
            key = (chunk["section"], chunk["pdf_page"], chunk["type"], chunk["label"])
            self.by_source.setdefault(key, []).append(chunk)

        # Exact strings preserve distinctions in units, signs, and reference IDs.
        # Bound to this Search instance so a new index has an empty result cache.
        self._cached_rank = lru_cache(maxsize=256)(self._rank)
        # Coalesce concurrent misses for one key without locking all queries.
        self.query_locks = [Lock() for _ in range(32)]

    def close(self):
        self._cached_rank.cache_clear()
        self.db.close()

    def find(self, question: str, limit=6):
        with self.query_locks[hash(question) % len(self.query_locks)]:
            indices = self._cached_rank(question)
        return [self.chunks[i] for i in indices[:limit]]

    def _rank(self, question):
        targets = page_targets(question)
        if targets:
            return tuple(target_indices(targets, self.chunks))
        # Named references scope the answer to those objects. Resolving them
        # directly also avoids losing the second reference in a comparison.
        references = REF.findall(question)
        if references:
            labels = dict.fromkeys(("table" if kind.lower() == "table" else "figure") + " " + code.lower()
                                   for kind, code in references)
            return tuple(self.label_indices[label] for label in labels if label in self.label_indices)
        normalized = unicodedata.normalize("NFKC", question).lower()
        # A subtitle need not contain the word "subtitle". Preserve the reading
        # order of the cover lines so the reader can identify their roles.
        cover_question = re.search(
            r"\b(?:title page|front cover|(?:book|textbook)(?:['’]s)? (?:title|subtitle)"
            r"|(?:title|subtitle) of (?:this |the )?(?:book|textbook))\b", normalized
        )
        if self.title_indices and cover_question:
            return self.title_indices
        words = list(dict.fromkeys(w for w in re.findall(r"[^\W_]+", normalized) if w not in STOP))
        dense = self.matrix @ self.encoder.encode([question])[0]
        scores = dense.astype(float)
        if words:
            expression = " OR ".join(f'"{word}"' for word in words)
            # Concurrent FTS cursors on one Python connection can mix result rows.
            with self.read_lock:
                hits = self.db.execute("SELECT rowid FROM terms WHERE terms MATCH ? ORDER BY rank LIMIT 30",
                                       (expression,)).fetchall()
            for rank, (rowid,) in enumerate(hits):
                scores[rowid - 1] += 0.27 / (1 + rank / 7)
        scores[self.structured] += 0.035
        if not re.search(r"\bexercises?\b", normalized):
            scores[self.exercises] -= 0.22
        if re.search(r"\b(tables?|figures?|diagram|plot|chart|tree)\b", normalized):
            if "table" in normalized:
                scores[self.type_masks["table"]] += 0.06
            if re.search(r"figure|diagram|plot|chart|tree", normalized):
                scores[self.type_masks["figure"]] += 0.06
        scores[self.front_matter] -= 0.25
        if re.search(r"\bpreface\b", normalized):
            scores[self.preface] += 0.5
        return np.argsort(-scores)



if __name__ == "__main__":
    try:
        build_index()
    except (OSError, ValueError, RuntimeError, httpx.HTTPError, sqlite3.Error) as error:
        raise SystemExit(f"Could not build the search index: {error}") from error
