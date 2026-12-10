"""Operand parsing, book evidence and requested precision for textbook arithmetic."""
import unittest

from app.calculations import calculate


class CalculationRuleTests(unittest.TestCase):
    def test_numerical_rules_require_matching_evidence(self):
        examples = [
            ("Compute the dot product of (2, -3) and [5, 4].", "multiplying their corresponding entries and adding", "= -2."),
            ("Find the MSE for residuals [3, -1, 2].", "average of the squared residuals", "/ 3 = 4.66667."),
            ("Apply ReLU to [-4, 0, 1.5].", "outputs its input unchanged when it is positive and zero otherwise",
             "ReLU(-4) = 0, ReLU(0) = 0, ReLU(1.5) = 1.5"),
            ("Find the information gain. Parent entropy is 1 bit; 3 samples with entropy 0 and 9 samples with entropy 1.",
             "minus the size-weighted average impurity", "= 0.25 bits."),
        ]
        for question, evidence, expected in examples:
            with self.subTest(question=question):
                self.assertIsNone(calculate(question, [{"text": "Unrelated question."}]))
                chunk = {"text": evidence}
                answer, citation = calculate(question, [chunk])
                self.assertIn(expected, answer)
                self.assertIs(citation, chunk)

    def test_incomplete_and_inapplicable_inputs_decline(self):
        data = [{"text": "multiplying their corresponding entries and adding; average of the squared residuals; "
                         "outputs its input unchanged when it is positive and zero otherwise; "
                         "minus the size-weighted average impurity"}]
        questions = [
            "Find the dot product of [1, 2, 3] and [3, 6].",
            "What is the dot product of [1,x] and [3,6]?",
            "MSE for residuals [1,2,unknown]?",
            "Find the root mean squared error for residuals [1, 2].",
            "What is the derivative of ReLU at -4?",
            "Apply leaky ReLU to -3 and 4.",
            "What is the information gain? Parent entropy is 1, -3 samples with entropy 0 and 9 samples with entropy 1.",
            "What is the information gain? Parent entropy is 1, 3 samples with entropy 0 and 9 samples.",
        ]
        for question in questions:
            with self.subTest(question=question):
                self.assertIsNone(calculate(question, data))

    def test_preserves_units_and_requested_rounding(self):
        sigmoid = {"text": "Sigmoid equation 4.1.1: sigmoid(z) = 1 / (1 + exp(-z))."}
        metrics = {"text": "Recall: TP/(TP+FN). Precision: TP/(TP+FP). F1: harmonic mean."}
        for question, evidence, expected in [
            ("Evaluate sigmoid(-1.5) to 2 decimal places.", sigmoid, "0.18."),
            ("Evaluate sigmoid(1) as a percentage to one decimal place.", sigmoid, "73.1%."),
            ("What is recall with 8 true positives and 12 false negatives, to the nearest percent?", metrics, "40%."),
            ("What is recall as a decimal to three decimal places with TP=2 and FN=1?", metrics, "0.667."),
        ]:
            with self.subTest(question=question):
                self.assertTrue(calculate(question, [evidence])[0].endswith(expected))
