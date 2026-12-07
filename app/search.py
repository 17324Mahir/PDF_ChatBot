"""Hybrid search over the single reference book. Build with python -m app.search."""
from contextlib import closing
import hashlib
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
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build"
DATABASE = BUILD / "book.sqlite3"
ENCODER = BUILD / "encoder"
REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
MODEL_URL = f"https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/{REVISION}"
FILES = {
    "tokenizer.json": ("tokenizer.json", "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037"),
    "model.onnx": ("onnx/model.onnx", "6fd5d72fe4589f189f8ebc006442dbb529bb7ce38f8082112682524616046452"),
}


def ensure_encoder():
    ENCODER.mkdir(parents=True, exist_ok=True)
    for name, (remote_name, digest) in FILES.items():
        path = ENCODER / name
        if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == digest:
            continue
        with tempfile.NamedTemporaryFile(dir=ENCODER, delete=False) as file:
            temp = Path(file.name)
        try:
            with httpx.stream("GET", f"{MODEL_URL}/{remote_name}", timeout=90, follow_redirects=True) as response:
                response.raise_for_status()
                with temp.open("wb") as file:
                    for part in response.iter_bytes():
                        file.write(part)
            if hashlib.sha256(temp.read_bytes()).hexdigest() != digest:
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


def build_index():
    chunks = json.loads((BUILD / "chunks.json").read_text())
    if not chunks or len({c["id"] for c in chunks}) != len(chunks):
        raise ValueError("Expected nonempty chunks with unique IDs")
    ensure_encoder()
    encoder = Encoder()
    fd, name = tempfile.mkstemp(dir=BUILD, suffix=".sqlite3")
    os.close(fd)
    temp = Path(name)
    try:
        with closing(sqlite3.connect(temp)) as db, db:
            db.execute("CREATE TABLE chunks (payload TEXT NOT NULL, vector BLOB NOT NULL)")
            db.execute("CREATE VIRTUAL TABLE terms USING fts5(body, tokenize='porter unicode61')")
            for start in range(0, len(chunks), 16):
                batch = chunks[start:start + 16]
                texts = [index_text(chunk) for chunk in batch]
                for chunk, vector, words in zip(batch, encoder.encode(texts), texts):
                    row = db.execute("INSERT INTO chunks VALUES (?,?)",
                                     (json.dumps(chunk, ensure_ascii=False), vector.tobytes()))
                    db.execute("INSERT INTO terms (rowid,body) VALUES (?,?)", (row.lastrowid, words))
        temp.replace(DATABASE)
    finally:
        temp.unlink(missing_ok=True)
    print(f"Indexed {len(chunks)} chunks in {DATABASE.name}")


STOP = set("a an and are as at be book by can do does for from how i in into is it me of on or should that the their there these this to was what which with would you".split())
REF = re.compile(r"\b(table|figure|fig\.?)\s+([A\d]+\.\d+\.\d+)\b", re.I)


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
        self.matrix = np.vstack([np.frombuffer(row[1], dtype="float32") for row in rows])
        self.by_source = {}
        for chunk in self.chunks:
            key = (chunk["section"], chunk["page"], chunk["type"], chunk["label"])
            self.by_source.setdefault(key, []).append(chunk)

    def close(self):
        self.db.close()

    def find(self, question: str, limit=6):
        normalized = unicodedata.normalize("NFKC", question).lower()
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
        labels = {("table" if kind.lower() == "table" else "figure") + " " + number.lower()
                  for kind, number in REF.findall(question)}
        for i, chunk in enumerate(self.chunks):
            if chunk["label"] and chunk["label"].lower() in labels:
                scores[i] += 1
            if chunk["type"] in {"figure", "table", "formula"}:
                scores[i] += 0.035
            if "exercises" in chunk["section"].lower() and not re.search(r"\bexercises?\b", normalized):
                scores[i] -= 0.22
            if re.search(r"\b(tables?|figures?|diagram|plot|chart|tree)\b", normalized):
                preferred = (chunk["type"] == "table" and "table" in normalized
                             or chunk["type"] == "figure" and re.search(r"figure|diagram|plot|chart|tree", normalized))
                if preferred:
                    scores[i] += 0.06
            if chunk["section"].lower() in {"contents", "title page"}:
                scores[i] -= 0.25
        return [self.chunks[i] for i in np.argsort(-scores)[:limit]]


if __name__ == "__main__":
    try:
        build_index()
    except (OSError, ValueError, RuntimeError, httpx.HTTPError, sqlite3.Error) as error:
        raise SystemExit(f"Could not build the search index: {error}") from error
