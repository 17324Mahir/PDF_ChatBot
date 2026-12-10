"""Resolve printed-page questions from the same indexed evidence used for citations."""
import re

PAGE_REQUEST = re.compile(
    r"^(?:on\s+)?(?:what|which)\s+(?:(?:printed|book|textbook|pdf)\s+)*pages?\b"
    r"|^(?:what(?:'s| is| are)|give me|tell me)\s+(?:the\s+)?(?:(?:printed|book|textbook|pdf)\s+)*page numbers?\b"
    r"|^where (?:in (?:the|this) (?:book|textbook|pdf) )?(?:can i find|is|are|does) "
    r"(?:the )?(?=(?:fig(?:ure)?\.?|table|chapter|section|appendix|preface|title page|contents)\b)"
    r"|^(?:printed |book |pdf )?page numbers? (?:of|for)\b", re.I)
TARGET = re.compile(r"\b(?:table|figure|fig\.?|chapter|section|appendix)\s+(?:[a-z]|\d+)(?:[.]\d+)*\b"
                    r"|\b(?:preface|title page|(?:table of )?contents)\b", re.I)


def page_targets(question):
    question = question.strip()
    intent = PAGE_REQUEST.match(question)
    if not intent:
        return []
    # A named figure can also appear in a request for an unrelated fact.
    # Resolve only the location of the named objects themselves.
    remainder = TARGET.sub(" ", question[intent.end():])
    wording = set("a an the which what where on in at to for of is are can i we find found see look up "
                  "does do start starts begin begins appear appears located shown and book textbook pdf "
                  "physical printed file page pages number numbers please give me it its opening".split())
    if set(re.findall(r"\w+", remainder.casefold())) - wording:
        return []
    targets = []
    for match in TARGET.finditer(question):
        target = " ".join(match[0].casefold().split())
        target = re.sub(r"^fig\.?\s+", "figure ", target)
        if target == "table of contents":
            target = "contents"
        if target not in targets:
            targets.append(target)
    return targets


def target_indices(targets, chunks):
    """Find each object's opening page, including headings with no separate intro paragraph."""
    indices = []
    for target in targets:
        kind, _, number = target.partition(" ")
        candidates = []
        for i, chunk in enumerate(chunks):
            section = chunk["section"].casefold()
            if kind in {"chapter", "appendix", "section"}:
                code = section.partition(" ")[0]
                matches = code == number or (kind != "section" and code.startswith(number + "."))
            else:
                matches = target == section or target == chunk["label"].casefold()
            if matches:
                candidates.append(i)
        if not candidates:
            return []
        first = min(candidates, key=lambda i: (chunks[i]["pdf_page"], chunks[i]["type"] != "text"))
        indices.append(first)
    return indices


def location_answer(targets, chunks):
    indices = target_indices(targets, chunks)
    lines = []
    for target, i in zip(targets, indices):
        chunk = chunks[i]
        name = chunk["label"] if target == chunk["label"].casefold() else target.capitalize()
        if chunk["page"] is None:
            location = "is unnumbered"
        else:
            verb = "starts on" if target.startswith(("chapter ", "section ", "appendix ")) else "is on"
            location = f"{verb} printed page {chunk['page']}"
        lines.append(f"{name} {location} (PDF page {chunk['pdf_page']}).")
    return " ".join(lines), [chunks[i] for i in indices]
