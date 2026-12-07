"""Answer explicit single-column filters from the retrieved table's cells."""

import re
import unicodedata


REFERENCE = re.compile(r"\btable\s+([A-Z\d]+\.\d+\.\d+)\b", re.I)
REQUEST = re.compile(r"\b(which|what|list|name|identify|show|give)\b", re.I)
# Leave combinations, exclusions, comparisons and explanations to the model.
COMPLEX = re.compile(
    r"\b(and|or|but|except|excluding|without|not|never|only if|compare|versus|than|"
    r"why|explain|most|least|more|less|first|last|top|bottom)\b|n['’]t\b|[<>=;]", re.I
)
WORDS = re.compile(r"[-−+]?\d+(?:\.\d+)?|[^\W_]+")
FORMS = {
    "algorithms": "method", "algorithm": "method", "methods": "method",
    "scales": "scale", "scaling": "scale", "scaled": "scale",
    "slowly": "slow", "large": "big", "datasets": "data", "dataset": "data",
    "needs": "need", "requires": "need", "require": "need", "requiring": "need",
    "rows": "row", "entries": "entry", "values": "value", "sets": "set", "weights": "weight",
}
GRAMMAR = set(
    "a an the all any are is have has be as at on in from to for by with which what list "
    "name identify show give me of table column marked labeled labelled rated listed "
    "row entry whose that where value according book textbook".split()
)


def words(text):
    tokens = WORDS.findall(unicodedata.normalize("NFKC", text).casefold())
    return [FORMS.get(word, word) for word in tokens]


def boolean_row(question, rows, caption):
    """Read a yes/no property across methods arranged as columns."""
    followup = r"[?,.]?\s*(?:and )?which (?:one|method)(?: in the (?:table|comparison))? does(?: so)?\??\s*$"
    question = re.sub(followup, "", question, flags=re.I)
    if not re.search(r"\b(does|do|can|is|are|which)\b", question, re.I):
        return None
    if COMPLEX.search(question) or re.search(r"\b(all|any|every|always)\b", question, re.I):
        return None
    tokens = words(question)
    phrasing = " " + " ".join(tokens) + " "
    names = [h for h in rows[0][1:] if " " + " ".join(words(h)) + " " in phrasing]
    if not names:
        return None
    # A column may omit a family name given in the caption, e.g. Ridge
    # in a regression comparison. Accept that qualifier only after the name.
    for name in names:
        for family in ("regression", "classifier"):
            if family in words(caption):
                phrase = " " + " ".join(words(name)) + " "
                phrasing = phrasing.replace(phrase + family + " ", phrase)
    terms = set(phrasing.split()) - GRAMMAR - {"does", "do", "can", "method", "comparison"}
    terms -= {w for name in names for w in words(name)}
    for row in rows[1:]:
        if terms and set(words(row[0])) - GRAMMAR == terms and set(row[1:]) <= {"yes", "no"}:
            pairs = ", ".join(f"{name} = {value}" for name, value in zip(rows[0][1:], row[1:]))
            return f"For “{row[0]}”, the table gives {pairs}."
    return None


def table_lookup(question, chunks):
    """Return a projection only when one table, header and explicit value fit.

    Require the request to name the row key (or ask for the rows/entries). Every
    meaningful token must be explained by that key, one header, and one value.
    An extra constraint or an unresolved column therefore falls through.
    """
    refs = {ref.casefold() for ref in REFERENCE.findall(question)}
    if len(refs) > 1:
        return None
    query = REFERENCE.sub("", question)
    answers = []
    for chunk in chunks:
        rows = chunk.get("rows")
        if chunk["type"] != "table" or not rows or len(rows) < 2:
            continue
        if refs and chunk["label"].casefold() != "table " + next(iter(refs)):
            continue

        # A location clause may repeat the table's section title in full.
        title = re.sub(r"^[A-Z\d]+\.\d+\s+", "", chunk["section"], flags=re.I)
        scoped = re.sub(r"\b(?:in|from|according to) (?:the )?" + re.escape(title) + r"\b",
                        "", query, flags=re.I)
        if not rows[0][0]:
            answer = boolean_row(scoped, rows, chunk.get("caption", ""))
            if answer:
                answers.append((answer, chunk))
            continue
        if not REQUEST.search(scoped) or COMPLEX.search(scoped):
            continue
        tokens = words(scoped)
        terms = set(tokens)
        key = set(words(rows[0][0])) - GRAMMAR
        if not (key and key <= terms) and not {"row", "entry"}.intersection(terms):
            continue
        content = terms - GRAMMAR - key
        phrasing = " " + " ".join(tokens) + " "
        for col, header in enumerate(rows[0][1:], 1):
            header_terms = set(words(header)) - GRAMMAR
            for value in dict.fromkeys(row[col] for row in rows[1:]):
                value_tokens = words(value)
                value_terms = set(value_tokens) - GRAMMAR
                value_phrase = " " + " ".join(value_tokens) + " "
                if not value_terms or value_phrase not in phrasing:
                    continue
                # Some header evidence must be independent of the requested value.
                if not (content - value_terms) & header_terms or content - value_terms - header_terms:
                    continue
                matches = [row[0] for row in rows[1:] if row[col] == value]
                names = ", ".join(matches[:-1]) + " and " + matches[-1] if len(matches) > 1 else matches[0]
                answer = f"The table lists {names} with “{value}” under “{header}”."
                answers.append((answer, chunk))
    return answers[0] if len(answers) == 1 else None
