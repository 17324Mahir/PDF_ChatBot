"""Regression tests for the house-price calculator and its API fallback."""
import json
from unittest import TestCase
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient

from app.calculations import calculate
from app.main import app


EVIDENCE = {"type": "formula", "page": 12, "pdf_page": 16, "section": "3.2 Fitting by Least Squares", "label": "",
            "text": "A model for house prices (in thousands of dollars) learns an intercept of 40, "
                    "a weight of 2.1 on area in square metres, and a weight of −1.5 on age in years. "
                    "A 100 m² house aged 20 years is therefore predicted at 220 thousand dollars."}


class HousingTests(TestCase):
    def test_shared_age(self):
        questions = (
            "What would the house-price model predict for two houses that are both 5 years old, "
            "one of 70 m² and one of 90 m²? Give both prices.",
            "Predict prices for 70 and 90 m² houses, 5 years old each.",
            "Predict prices for two houses of 70 and 90 m² with a shared age of 5 years.",
            "Predict prices for two houses with different areas of 70 and 90 m². Each of the two houses is 5 years old.",
            "Predict prices for two houses aged 5 years with areas of 70 and 90 m².",
            "Predict prices for 2 5-year-old houses of 70 and 90 square metres.",
        )
        for question in questions:
            with self.subTest(question=question):
                answer, source = calculate(question, [EVIDENCE])
                self.assertEqual(source, EVIDENCE)
                self.assertIn("$179,500", answer)
                self.assertIn("$221,500", answer)

    def test_shared_area(self):
        answer, _ = calculate("Predict prices for two houses, both 70 m², aged 5 and 10 years.", [EVIDENCE])
        self.assertIn("$179,500", answer)
        self.assertIn("$172,000", answer)

    def test_single_house_with_explicit_zero_age(self):
        answer, _ = calculate("House-price model: 70 m², 0 years old. Price?", [EVIDENCE])
        self.assertIn("$187,000", answer)

    def test_single_age_must_explicitly_apply_to_all_houses(self):
        questions = (
            "Predict prices for two houses with areas of 70 and 90 m² and an age of 5 years.",
            "Predict prices for houses of 70 m² and 90 m². One is 5 years old. Give both estimated prices.",
            "Predict prices for both houses of 70 and 90 m². The first house is 5 years old.",
            "Predict prices for 70 and 90 m² houses. One of the two houses is 5 years old.",
        )
        for question in questions:
            with self.subTest(question=question):
                self.assertIsNone(calculate(question, [EVIDENCE]))


class HousingAPITests(TestCase):
    def test_missing_ages_ask_for_clarification_without_calling_the_model(self):
        questions = (
            "Calculate the predicted price of a 70 m² house.",
            "Predict prices for two houses, 70 m² and 90 m². One is 5 years old.",
            "What would the model predict for a 70 m² house that was renovated 5 years ago?",
            "What is the predicted price of a 70 m² house where I have lived for 5 years?",
        )
        index = Mock(chunks=[EVIDENCE])
        index.find.return_value = [EVIDENCE]
        with (patch("app.main.Search", return_value=index),
              patch("app.answer.model_tokens", side_effect=AssertionError("unexpected model call")) as model,
              TestClient(app) as client):
            for question in questions:
                with self.subTest(question=question):
                    payload = {"question": question}
                    streamed = client.post("/ask/stream", json=payload)
                    self.assertEqual(200, streamed.status_code)
                    delta, done = [json.loads(line) for line in streamed.text.splitlines()]
                    self.assertEqual(["delta", "done"], [delta["event"], done["event"]])
                    self.assertEqual(done["answer"], delta["text"])
                    buffered = client.post("/ask", json=payload)
                    self.assertEqual(200, buffered.status_code)
                    answer = buffered.json()
                    self.assertIn("age", answer["answer"].lower())
                    self.assertIn("please provide", answer["answer"].lower())
                    self.assertNotIn("$", answer["answer"])
                    self.assertEqual([], answer["sources"])
                    self.assertEqual(answer, {key: done[key] for key in answer})
            model.assert_not_called()
