"""API contract checks that run without a model download or an API key."""
from unittest import TestCase
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient

from app.answer import ModelUnavailable
from app.main import app


class ContractTests(TestCase):
    def setUp(self):
        chunk = {"id": "chapter-1", "text": "Feature. A feature is a measurable property.",
                 "section": "1.2 Data, Features and Targets", "page": 1, "pdf_page": 5, "type": "text", "label": ""}
        self.index = Mock(chunks=[chunk], by_source={(chunk["section"], 5, "text", ""): [chunk]})
        self.index.find.return_value = [chunk]
        search = patch("app.main.Search", return_value=self.index)
        search.start()
        self.addCleanup(search.stop)
        self.client = self.enterContext(TestClient(app))

    def test_citation_shows_book_page_and_opens_matching_evidence(self):
        response = self.client.post("/ask", json={"question": "What is a feature?"})
        self.assertEqual(200, response.status_code)
        citation, = response.json()["sources"]
        self.assertEqual((1, 5), (citation["page"], citation["pdf_page"]))
        preview = self.client.get("/evidence", params=citation)
        self.assertEqual(200, preview.status_code)
        self.assertIn("A feature is a measurable property.", preview.json()["text"])
        # Old clients sent the file position in the page query parameter.
        legacy = {**citation, "page": citation["pdf_page"]}
        del legacy["pdf_page"]
        self.assertEqual(preview.json(), self.client.get("/evidence", params=legacy).json())

    def test_blank_wrong_type_and_oversize_questions(self):
        for payload in ({}, {"question": "   "}, {"question": None},
                        {"question": 27}, {"question": "a" * 2001}):
            with self.subTest(payload=str(payload)[:30]):
                self.assertEqual(422, self.client.post("/ask", json=payload).status_code)
        self.index.find.assert_not_called()

    def test_model_failure_has_distinct_status(self):
        async def failed(*args):
            raise ModelUnavailable("provider failure")
            yield  # async stream whose provider fails before its first answer

        with patch("app.service.stream_answer", failed):
            response = self.client.post("/ask", json={"question": "What is a feature?"})
            stream = self.client.post("/ask/stream", json={"question": "What is a feature?"})
            self.assertEqual("error", stream.json()["event"])
        self.assertEqual(503, response.status_code)

    def test_model_abstention_keeps_empty_sources(self):
        reply = {"answer": "I don't know.", "sources": []}
        async def abstain(*args):
            yield {"event": "done", **reply}

        with patch("app.service.stream_answer", abstain):
            response = self.client.post("/ask", json={"question": "  What is missing? "})
            cached = self.client.post("/ask/stream", json={"question": "What is missing?"}).json()
            self.assertTrue(cached["timing"]["cached"])
            self.assertEqual([], cached["sources"])
        self.assertEqual(reply, response.json())
        self.index.find.assert_called_once_with("What is missing?")

    def test_missing_index_reports_setup_error(self):
        with patch("app.main.Search", side_effect=FileNotFoundError("missing index")), TestClient(app) as client:
            response = client.post("/ask", json={"question": "What is a feature?"})
            self.assertEqual(503, response.status_code)
            self.assertIn("index unavailable", response.json()["detail"])


class ConcurrentRetrievalTest(TestCase):
    def test_concurrent_requests_match_sequential_rankings(self):
        from concurrent.futures import ThreadPoolExecutor
        from app.search import DATABASE, Search

        if not DATABASE.exists():
            self.skipTest("Build the book index to exercise concurrent search.")
        index = Search()
        self.addCleanup(index.close)
        questions = ["Which algorithms scale slowly?", "What are the loan decision rules?",
                     "What is leakage?", "What is softmax?"] * 5
        expected = {q: [c["id"] for c in index.find(q)] for q in set(questions)}
        with ThreadPoolExecutor(max_workers=5) as pool:
            for question, hits in zip(questions, pool.map(index.find, questions)):
                self.assertEqual(expected[question], [c["id"] for c in hits])
