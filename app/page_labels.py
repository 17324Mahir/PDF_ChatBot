"""Read the printed folio from the supplied edition's header or footer."""

import re


BODY_TOP = 38
BODY_BOTTOM = 677


def printed_page_label(page, blocks=None) -> int | str | None:
    """Preserve Roman front matter and leave the unnumbered title page blank."""
    if blocks is None:
        blocks = page.get_text("dict")["blocks"]
    labels = []
    for block in blocks:
        for line in block.get("lines", ()):
            if BODY_TOP <= line["bbox"][1] < BODY_BOTTOM:
                continue
            text = "".join(span["text"] for span in line["spans"]).strip()
            if re.fullmatch(r"[0-9]+|[ivxlcdm]+", text):
                labels.append(int(text) if text.isdecimal() else text)
    if len(labels) > 1:
        raise ValueError(f"Ambiguous printed page number on PDF page {page.number + 1}")
    return labels[0] if labels else None
