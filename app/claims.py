"""Compact evidence references and incremental decoding for model-generated claims."""
import json
import re
from functools import lru_cache

DEFINITION = re.compile(r"^(?:Definition [\d.]+ \(([^)]+)\)|([^.!?\n]{2,75}))\.\s+(.+)$", re.S)
DEFINITION_QUERY = re.compile(
    r"(?:define |what (?:is|are) (?:the definition of )?|what does )"
    r"(?:an? |the )?([\w -]+?)(?: mean)?[?.!]*", re.I
)


def exact_definition(question, chunks):
    match = DEFINITION_QUERY.fullmatch(question.strip())
    term = match[1].strip().casefold() if match else None
    requested = set(concepts(question.replace("unseen", "never seen")))
    for chunk in chunks:
        if chunk["type"] not in {"text", "formula"}:
            continue
        entry = DEFINITION.match(chunk["text"])
        if not entry:
            continue
        title = (entry[1] or entry[2]).casefold()
        body = entry[3].strip()
        if term == title:
            return body, chunk
        # A named entry can also answer a closely worded follow-up about its
        # contents. Require coverage of every substantive query term. Extra
        # conditions and requests for numbers must continue through retrieval.
        if ("why" in question.casefold() or re.search(r"\b(?:how|which|when)\b", question, re.I)):
            if not re.search(r"\d|\b(?:not|never|except|only|always|compare|how many|how much)\b", question, re.I):
                if re.search(r"\b" + re.escape(title) + r"\b", question, re.I) and len(requested) >= 3:
                    if requested <= set(concepts(chunk["text"])):
                        return body, chunk
    return None


def choose_context(question, chunks):
    """Preserve full retrieval for arithmetic, comparisons and multi-part questions."""
    detailed = re.search(
        r"\b(?:compare|comparison|contrast|distinguish\w*|difference|versus|why|explain|"
        r"relationship|calculate|compute|both|each|working)\b|\band (?:how|why|what|which)\b", question, re.I
    )
    if detailed and not re.search(r"\b(?:summary|summarise|summarize|summaries)\b", question, re.I):
        explanatory = [c for c in chunks if "chapter summary" not in c["section"].casefold()]
        if explanatory:
            chunks = explanatory
    return chunks if detailed else chunks[:3]


@lru_cache(maxsize=768)
def passages(text, kind, caption):
    """A whole column-labeled row or a local passage with its own reference."""
    if kind == "table":
        rows = [row for row in text.splitlines()[1:] if row.strip()]
        return tuple(rows or [text])
    if kind == "formula":
        return (text,)
    # Preserve multi-sentence definitions. A term is often introduced in the
    # first sentence and referred to by "it" in the second.
    if kind == "text":
        return (text,)
    # Keep related comparisons, values and units together. The verified caption
    # can have additional facts and remains available as a separate reference.
    description = text.removeprefix(caption).strip()
    return tuple(dict.fromkeys(s for s in (description, caption) if s))


def evidence_cards(chunks):
    refs = {}
    lines = []
    for chunk in chunks:
        lines.append(chunk["label"] or chunk["section"])
        for text in passages(chunk["text"], chunk["type"], chunk.get("caption", "")):
            ref = len(refs) + 1
            refs[ref] = (text, chunk)
            lines.append(f"[{ref}] {text}")
    return refs, "\n".join(lines)


class ClaimDecoder:
    """Yield complete array entries as soon as their closing brace arrives."""

    def __init__(self):
        self.text = ""
        self.offset = 0
        self.items = []
        self.decoder = json.JSONDecoder()

    def feed(self, token):
        self.text += token
        if len(self.text) > 65536:
            raise ValueError("Model output exceeded the reply limit")
        if not self.offset:
            header = re.match(r'^\s*\{\s*"claims"\s*:\s*\[', self.text)
            if not header:
                return
            self.offset = header.end()
        while True:
            pos = self.offset
            while pos < len(self.text) and self.text[pos].isspace():
                pos += 1
            if self.items:
                if self.text[pos:pos + 1] != ",":
                    return
                pos += 1
                while pos < len(self.text) and self.text[pos].isspace():
                    pos += 1
            try:
                item, end = self.decoder.raw_decode(self.text, pos)
            except json.JSONDecodeError:
                return
            self.items.append(item)
            self.offset = end
            yield item

    def finish(self):
        result = json.loads(self.text)
        if not isinstance(result, dict) or result.get("claims") != self.items:
            raise ValueError("Model returned an invalid claims list")


# Grammatical words can change when turning a source passage into a sentence.
# Keep negation, numbers and content words for support checks.
GLUE = frozenset("""a an the this that these those it its their they them themself of to from with by as and or but if so is are was were be been being do does did has have had can would could may at in on into for than when during making used using use method model figure table plot book passage answer shows shown refers how what which where who why give tell me please""".split())


def concepts(text):
    terms = re.findall(r"[^\W\d_]+", text.casefold())
    def stem(word):
        if word.endswith("ies") and len(word) > 4:
            return word[:-3] + "y"
        for suffix in ("ing", "ed", "es", "s"):
            if word.endswith(suffix) and len(word) - len(suffix) >= 3:
                return word[:-len(suffix)].rstrip("e")
        return word.rstrip("e")
    return [stem(t) for t in terms if t not in GLUE]


def anchored(claim, material):
    """Require source language. A paraphrase with unsupported facts is withheld."""
    words = concepts(claim)
    allowed = set(concepts(material))
    if not words or not all(w in allowed for w in words):
        return False
    # Each accepted paraphrase includes at least one exact short lexical anchor.
    tokens, support = claim.split(), " " + material + " "
    if len(tokens) == 1:
        return " " + tokens[0] + " " in support
    return any(" " + a + " " + b + " " in support for a, b in zip(tokens, tokens[1:]))


def relevant_passage(question, passage):
    return bool(set(concepts(question)) & set(concepts(passage)))
