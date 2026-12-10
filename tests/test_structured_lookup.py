"""Evidence selection for table cells, directional plots and decision paths."""
from unittest import TestCase

from app.figures import figure_lookup
from app.tables import table_lookup
from app.tree import decide_loan


def table(headers, *rows):
    return {"section": "A.1 Examples", "caption": "Table A.1.1. A guide to methods.",
            "label": "Table A.1.1", "type": "table", "rows": [headers, *rows]}


class StructuredLookupTests(TestCase):
    def test_find_row_by_description_and_return_another_column(self):
        chunk = table(["Method", "Cost", "Typical use"], ["Alpha", "low", "fast lookup"],
                      ["Beta", "high", "continuous signals"])
        result, source = table_lookup("Which method does the guide list for continuous signals and what is its cost?",
                                      [chunk])
        self.assertIn("Method: Beta", result)
        self.assertIn("Cost: high", result)
        self.assertIs(source, chunk)
        for question in ("Which method does the guide list for continuous signals and what is its license?",
                         "Which method does the guide list for low cost and continuous signals?"):
            self.assertIsNone(table_lookup(question, [chunk]))

    def test_identical_descriptions_do_not_choose_an_arbitrary_row(self):
        chunk = table(["Method", "Use"], ["One", "continuous signals"], ["Two", "continuous signals"])
        self.assertIsNone(table_lookup("Which method does Table A.1.1 list for continuous signals?", [chunk]))

    def test_transposed_table_reads_one_attribute_across_named_columns(self):
        chunk = table(["", "Bagging", "Gradient boosting"], ["Typical base learner", "deep trees", "shallow trees"],
                      ["Typical training order", "parallel", "sequential"])
        result, _ = table_lookup("What base trees do bagging and gradient boosting use in the comparison table?", [chunk])
        self.assertIn("Bagging: deep trees", result)
        self.assertIn("Gradient boosting: shallow trees", result)

    def test_direction_requires_both_the_subject_and_the_requested_measure(self):
        caption = "Contours for Gaussian distributions."
        fig = {"type": "figure", "caption": caption,
               "text": caption + " The contours tilt downwards with negative correlation, rho = -0.4."}
        result, _ = figure_lookup("In the Gaussian diagram, do the contours slope upward or downward, "
                                  "and what correlation is shown?", [fig])
        self.assertIn("downwards", result)
        self.assertIn("-0.4", result)
        self.assertIsNone(figure_lookup("Do the contours in the diagram slope upward or downward, "
                                        "and what is the runtime in seconds?", [fig]))

    def test_earnings_route_a_borrower_to_the_guarantor_branch(self):
        chunk = {"tree": {"field": "income", "above": 40000, "yes": "High branch",
                          "no": {"field": "guarantor", "yes": "Approve", "no": "Reject"}}}
        result, _ = decide_loan("A borrower earns $39,500 and has no guarantor. Does the loan tree approve?", [chunk])
        self.assertTrue(result.startswith("Reject."))
        for question in ("A borrower earns below 50k and has a guarantor. Does the loan tree approve?",
                         "The borrower earns 36k and has a guarantor. What street address does the loan tree list?"):
            self.assertIsNone(decide_loan(question, [chunk]))
