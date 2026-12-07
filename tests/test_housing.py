"""Regression for a two-house request that originally produced invented prices."""
from unittest import TestCase

from app.calculations import calculate


class HousingTests(TestCase):
    evidence = {"type": "formula", "page": 16, "section": "3.2 Fitting by Least Squares", "label": "",
                "text": "A model for house prices (in thousands of dollars) learns an intercept of 40, "
                        "a weight of 2.1 on area in square metres, and a weight of −1.5 on age in years."}

    def test_shared_age(self):
        question = ("What would the house-price model predict for two houses that are both 5 years old, "
                    "one of 70 m² and one of 90 m²? Give both prices.")
        result = calculate(question, [self.evidence])
        self.assertIsNotNone(result)
        answer, source = result
        self.assertEqual(source, self.evidence)
        self.assertIn("$179,500", answer)
        self.assertIn("$221,500", answer)
