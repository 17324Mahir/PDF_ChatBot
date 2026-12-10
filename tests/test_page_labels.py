"""Check printed folios against the actual first edition, including front matter."""

from unittest import TestCase

import pymupdf

from app.ingest import BOOK
from app.page_labels import printed_page_label


class PrintedPageTests(TestCase):
    def test_all_printed_labels(self):
        # The title page's PDF navigation label is i, but it has no printed folio.
        expected = [None, "ii", "iii", "iv", *range(1, 45)]
        with pymupdf.open(BOOK) as book:
            self.assertEqual(len(expected), len(book))
            for page, label in zip(book, expected):
                with self.subTest(pdf_page=page.number + 1):
                    blocks = [b for b in page.get_text("dict")["blocks"] if "lines" in b]
                    self.assertEqual(label, printed_page_label(page, blocks))
