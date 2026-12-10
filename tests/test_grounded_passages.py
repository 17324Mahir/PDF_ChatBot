"""Grounded lookups use a whole book entry and retain its original page information."""
import unittest
from unittest import TestCase
from unittest.mock import patch

from app.answer import ModelUnavailable, select_book_entry

from app.claims import grounded_passage, passage_lookup


def passage(text, section="Chapter 3", page=8):
    return {"type": "text", "section": section, "text": text, "page": page, "label": ""}


class PassageTests(TestCase):
    def test_cover_roles_follow_reading_order(self):
        cover = [
            passage("Learning from Examples", "Title page", None),
            passage("Theory and Practice", "Title page", None),
        ]
        self.assertEqual(("Theory and Practice", cover[1]), grounded_passage(
            "What is the subtitle on the title page of Learning from Examples?", cover))
        self.assertEqual(("Learning from Examples", cover[0]), grounded_passage(
            "What is the title of this book?", cover))
        self.assertIsNone(grounded_passage("What is the subtitle of Unrelated Work?", cover))
        self.assertIsNone(grounded_passage("Which author wrote the subtitle on the title page?", cover))

    def test_topic_alone_cannot_establish_a_missing_detail(self):
        chunk = passage("Class balance. Class balance is the proportion of examples in each class.")
        self.assertEqual(("Class balance is the proportion of examples in each class.", chunk),
                         grounded_passage("What is class balance?", [chunk]))
        self.assertIsNone(grounded_passage("What exact year was class balance introduced?", [chunk]))
        self.assertIsNone(grounded_passage("Is class balance always 77%?", [chunk]))

    def test_functional_definition_keeps_both_sides_of_a_transformation(self):
        chunk = passage("Score. A score predicts a label from counts and returns it.")
        self.assertEqual(("A score predicts a label from counts and returns it.", chunk),
                         grounded_passage("How does a score turn counts into a label prediction?", [chunk]))
        self.assertIsNone(grounded_passage("How does a score turn counts into a salary prediction?", [chunk]))

    def test_nested_definition_name_can_be_presented_for_verification(self):
        matched = passage("Definition 1.2.3 (Gaussian (normal) distribution). "
                          "The mean sets its centre and the standard deviation sets its spread.")
        self.assertTrue(passage_lookup("How do the mean and standard deviation affect a Gaussian distribution?",
                                       [matched]))
        unrelated = passage("Values are randomly collected throughout the season. They are recorded each day.")
        self.assertFalse(passage_lookup("How do these values change during the season?", [unrelated]))


class SelectedEntryTests(unittest.IsolatedAsyncioTestCase):
    async def test_missing_selection_field_is_a_provider_error(self):
        entry = passage("Padding. Padding extends a sequence to a common length.")
        async def broken(*args):
            yield '[]'
        with patch("app.answer.model_tokens", broken):
            with self.assertRaises(ModelUnavailable):
                await select_book_entry("Which length does padding use?", [entry], None)
