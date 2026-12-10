"""Protect important distinctions in the independent 50-case acceptance suite."""
from dataclasses import asdict
import unittest

from tests.evaluate import PRINTED_PAGES, grade, load_book50
from tests.questions import CASES


class Book50RubricTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.book = {case.id: case for case in load_book50()}

    def assess(self, key, answer):
        case = self.book[key]
        source = asdict(case.sources[0])
        source["pdf_page"] = PRINTED_PAGES.index(source["page"]) + 1
        return grade(case, {"answer": answer, "sources": [source]})

    def test_incidental_quotes_preserve_the_required_activation_and_effect(self):
        for term in ("“dead”", '"dead"', "'dead'", "‘dead’"):
            with self.subTest(term=term):
                self.assertFalse(self.assess("V01", f"Leaky ReLU. A small slope for negatives avoids {term} units."))
        self.assertTrue(self.assess("V01", "Leaky ReLU has a small slope for negative inputs."))

    def test_smoothing_requires_a_count_and_prevention_of_zero_probability(self):
        case = next(c for c in CASES if c.id == "text-02")
        source = {**asdict(case.sources[0]), "pdf_page": 31}
        count = "Laplace (add-one) smoothing adds a small imaginary count to every feature value in every class."
        consequence = ("It prevents a value never seen with a class in training from receiving a probability of "
                       "exactly zero, which would otherwise veto that class outright.")
        self.assertFalse(grade(case, {"answer": count + " " + consequence, "sources": [source]}))
        for incorrect in (count, consequence, count + " Unseen values receive zero probability.",
                          count + " " + consequence.replace("prevents", "does not prevent")):
            with self.subTest(answer=incorrect):
                self.assertTrue(grade(case, {"answer": incorrect, "sources": [source]}))

    def test_original_suite_and_frozen_cases_are_distinct(self):
        self.assertEqual(25, len(CASES))
        self.assertEqual(50, len(self.book))
        self.assertFalse(set(c.question for c in CASES) & set(c.question for c in self.book.values()))

    def test_requested_rounding_and_work_are_required(self):
        for key, bare, complete in [
            ("C03", "Probability = 0.182426.", "Rounded, the probability is 0.18."),
            ("C09", "The posterior is 31.14%.", "The posterior is 31% to a whole percent."),
            ("C05", "9", "(2 × 1) + (-3 × 6) + (5 × 5) = 9."),
            ("C06", "18", "(4 + 25 + 25) / 3 = 18."),
        ]:
            with self.subTest(key=key):
                self.assertTrue(self.assess(key, bare))
                self.assertFalse(self.assess(key, complete))

    def test_correct_source_alone_cannot_answer_a_page_request(self):
        self.assertTrue(self.assess("E01", "The diagram shows two hidden layers."))
        self.assertTrue(self.assess("E01", "See page 39."))
        self.assertFalse(self.assess("E01", "See printed page 35."))

    def test_wrong_loan_verdict_and_incomplete_comparison_fail(self):
        self.assertTrue(self.assess("C07", "Reject. Income above 40000? No. Has a guarantor? Yes."))
        self.assertTrue(self.assess("V11", "The caption includes approve and reject leaves."))
        self.assertTrue(self.assess("V08", "Bagging uses shallow trees and boosting uses deep trees."))
        self.assertTrue(self.assess("V04", "Ridge uses squared weights."))
        self.assertFalse(self.assess("V08", "Bagging uses deep trees and gradient boosting uses shallow trees."))

    def test_roman_unnumbered_and_refusal_cases(self):
        for key, label in [("P15", "ii"), ("P16", None)]:
            case = self.book[key]
            self.assertEqual(label, case.sources[0].page)
            self.assertFalse(self.assess(key, case.expected))
        missing = self.book["E06"]
        self.assertFalse(grade(missing, {"answer": "The book does not specify a seed.", "sources": []}))
        self.assertTrue(grade(missing, {"answer": "I don't know, but the seed was 42.", "sources": []}))
