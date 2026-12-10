from unittest import TestCase

from app.answer import verified_claim
from app.navigation import location_answer, page_targets, target_indices


def chunk(section, printed, physical, kind="text", label=""):
    return {"section": section, "page": printed, "pdf_page": physical, "type": kind, "label": label}


class PageQuestionTests(TestCase):
    def setUp(self):
        self.chunks = [
            chunk("9.1 Clustering", 40, 44),
            chunk("9 Unsupervised Learning", 39, 43),
            chunk("9.1 Clustering", 39, 43, "figure", "Figure 9.1.1"),
            chunk("Title page", None, 1),
            chunk("Preface", "ii", 2),
        ]

    def test_chapter_uses_opening_page_and_preserves_book_and_file_numbers(self):
        targets = page_targets("Which printed page does chapter 9 start on?")
        text, evidence = location_answer(targets, self.chunks)
        self.assertEqual([self.chunks[1]], evidence)
        self.assertIn("printed page 39 (PDF page 43)", text)

    def test_front_matter_labels_and_multiple_targets(self):
        targets = page_targets("Give me the page numbers for the title page and preface.")
        text, evidence = location_answer(targets, self.chunks)
        self.assertEqual(self.chunks[3:], evidence)
        self.assertIn("unnumbered", text)
        self.assertIn("printed page ii", text)

    def test_specific_references_and_unknown_section(self):
        targets = page_targets("Where can I find Fig. 9.1.1?")
        self.assertEqual([2], target_indices(targets, self.chunks))
        self.assertEqual([], target_indices(page_targets("What page is section 19.1 on?"), self.chunks))

    def test_question_about_figure_contents_is_not_a_page_lookup(self):
        self.assertEqual([], page_targets("Where is the central peak in Figure 9.1.1?"))
        self.assertEqual([], page_targets("On page 39, what do the black crosses mark?"))
        self.assertEqual([], page_targets("What page lists the GPU runtime for Figure 9.1.1?"))


class ProviderCitationTests(TestCase):
    def test_accepts_unambiguous_existing_passage_ids_only(self):
        statement = "The network uses all units at prediction time."
        evidence = chunk("Networks", 37, 41)
        refs = {1: (statement, evidence)}
        for raw in ("[1]", "1", [1]):
            with self.subTest(raw=raw):
                answer = verified_claim({"refs":[raw], "text":statement}, refs, "Which units are used?")
                self.assertEqual([evidence], answer["sources"])
        for raw in ([1, 2], "one", "[23]", True, 1.5):
            with self.subTest(raw=raw):
                self.assertIsNone(verified_claim({"refs":[raw], "text":statement}, refs, "Which units are used?"))
