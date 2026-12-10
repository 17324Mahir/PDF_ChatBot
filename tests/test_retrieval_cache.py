"""Check invalidation, concurrent requests, and reuse of unchanged book artifacts."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from app import ingest, search


class CountingEncoder:
    batches = []

    def encode(self, texts):
        self.batches.append(tuple(texts))
        return np.ones((len(texts), 384), dtype=np.float32)


class DocumentCacheTests(TestCase):
    def test_legacy_index_returns_printed_pages_and_keeps_physical_source_lookup(self):
        chunks = [
            dict(id="p1-1", page=1, section="Title page", type="text", label=""),
            dict(id="p2-1", page=2, section="Preface", type="text", label=""),
            dict(id="figure-1.5.1", page=8, section="1.5 Workflow", type="figure",
                 label="Figure 1.5.1", image="figure-1.5.1-123.png"),
        ]
        vector = np.zeros(384, dtype=np.float32).tobytes()
        with TemporaryDirectory() as directory:
            database = Path(directory) / "book.sqlite3"
            with closing(sqlite3.connect(database)) as db, db:
                db.execute("CREATE TABLE chunks (payload TEXT, vector BLOB)")
                db.executemany("INSERT INTO chunks VALUES (?,?)",
                               [(json.dumps(chunk), vector) for chunk in chunks])
            with patch.object(search, "DATABASE", database), patch.object(search, "Encoder", CountingEncoder):
                with closing(search.Search()) as index:
                    self.assertEqual([(None, 1), ("ii", 2), (4, 8)],
                                     [(c["page"], c["pdf_page"]) for c in index.chunks])
                    figure = index.find("Show Figure 1.5.1")
                    self.assertEqual(figure, index.by_source["1.5 Workflow", 8, "figure", "Figure 1.5.1"])
                    self.assertEqual("figure-1.5.1-123.png", figure[0]["image"])

    def test_unchanged_extraction_skips_pdf_and_repairs_damaged_crops(self):
        with TemporaryDirectory() as directory:
            build = Path(directory)
            chunks = ingest.build_chunks(ingest.BOOK, build)
            with patch.object(ingest.pymupdf, "open", side_effect=AssertionError("unexpected PDF extraction")):
                self.assertEqual(chunks, ingest.build_chunks(ingest.BOOK, build))
            name = next(c["image"] for c in chunks if c.get("image"))
            crop = build / "figures" / name
            original = crop.read_bytes()
            crop.write_bytes(b"damaged")
            self.assertEqual(chunks, ingest.build_chunks(ingest.BOOK, build))
            self.assertEqual(original, crop.read_bytes())

    def test_changed_and_removed_chunks_reuse_only_compatible_vectors(self):
        def chunk(key, text):
            return dict(id=key, text=text, label="", section="Test")

        with TemporaryDirectory() as directory:
            build = Path(directory)
            database = build / "book.sqlite3"
            file = build / "chunks.json"
            file.write_text(json.dumps([chunk("1", "old"), chunk("2", "keep"), chunk("3", "remove")]))
            with (patch.object(search, "BUILD", build), patch.object(search, "DATABASE", database),
                  patch.object(search, "ensure_encoder"), patch.object(search, "Encoder", CountingEncoder),
                  patch.object(CountingEncoder, "batches", [])):
                search.build_index()
                first = database.stat().st_mtime_ns
                self.assertEqual(1, len(CountingEncoder.batches))
                search.build_index()
                self.assertEqual(1, len(CountingEncoder.batches))
                self.assertEqual(first, database.stat().st_mtime_ns)
                saved = [chunk("1", "new"), dict(chunk("2", "keep"), page=2)]
                file.write_text(json.dumps(saved))
                search.build_index()
                self.assertEqual(("Test  new",), CountingEncoder.batches[-1])
                with closing(sqlite3.connect(database)) as db:
                    rows = db.execute("SELECT payload FROM chunks ORDER BY rowid").fetchall()
                    self.assertEqual(saved, [json.loads(row[0]) for row in rows])
                    self.assertFalse(db.execute("SELECT rowid FROM terms WHERE terms MATCH 'remove'").fetchall())
                    db.execute("UPDATE chunks SET vector = ? WHERE rowid = 2", (b"truncated",))
                    db.commit()
                search.build_index()
                self.assertEqual(("Test  keep",), CountingEncoder.batches[-1])
                with closing(sqlite3.connect(database)) as db:
                    self.assertEqual((search.VECTOR_BYTES,), db.execute(
                        "SELECT length(vector) FROM chunks WHERE rowid = 2").fetchone())


class RequestCacheTests(TestCase):
    def test_concurrent_repeats_encode_once_and_respect_limit(self):
        if not search.DATABASE.exists():
            self.skipTest("Build the index for the request-cache check.")
        index = search.Search()
        self.addCleanup(index.close)
        with patch.object(index.encoder, "encode", side_effect=AssertionError("unnecessary vector search")):
            found = index.find("Compare Fig. 7.1.1 and Table A.1.1.")
            self.assertEqual(["Figure 7.1.1", "Table A.1.1"], [c["label"] for c in found])
            self.assertEqual([], index.find("What does Table 99.9.9 show?"))
        question = "What is a sigmoid?"
        with patch.object(index.encoder, "encode", wraps=index.encoder.encode) as encode:
            with ThreadPoolExecutor(max_workers=4) as pool:
                results = list(pool.map(index.find, [question] * 8))
            self.assertTrue(all(r == results[0] for r in results))
            self.assertEqual(results[0][:2], index.find(question, 2))
            encode.assert_called_once_with([question])
