"""Read directional relationships directly from the textbook's figure descriptions."""
import re

from .claims import concepts

DIRECTIONS = {
    "up": "up", "upward": "up", "upwards": "up",
    "down": "down", "downward": "down", "downwards": "down",
    "positive": "positive", "negative": "negative",
    "clockwise": "clockwise", "counterclockwise": "counterclockwise",
    "leftward": "left", "leftwards": "left", "rightward": "right", "rightwards": "right",
}
ALTERNATIVES = re.compile(r"\b(" + "|".join(DIRECTIONS) + r")\s+or\s+(" + "|".join(DIRECTIONS) + r")\b", re.I)


def direction_terms(text):
    text = re.sub(r"\b(?:diagram|illustration|shown|showing)\b", "", text, flags=re.I)
    text = re.sub(r"\b(?:slopes?|slants?|tilts?)\b", "tilt", text, flags=re.I)
    return set(concepts(text)) | set(re.findall(r"[+-]?\d+(?:\.\d+)?", text))


def figure_lookup(question, chunks):
    """Choose the requested direction only when one source sentence resolves it."""
    choice = ALTERNATIVES.search(question)
    if not choice or ALTERNATIVES.search(question, choice.end()) or not re.search(r"\b(?:figure|plot|diagram|chart|illustration)\b", question, re.I):
        return None
    if re.search(r"\b(?:not|never|without|except|why|explain)\b", question, re.I):
        return None
    question_text = re.sub(r"\b(?:figure|fig\.?)\s+[A-Z0-9]+\.\d+\.\d+\b", "", question, flags=re.I)
    required = direction_terms(ALTERNATIVES.sub("", question_text))
    choices = {DIRECTIONS[word.lower()] for word in choice.groups()}
    matches = []
    for chunk in chunks:
        if chunk["type"] != "figure":
            continue
        caption = chunk.get("caption", "")
        caption_terms = direction_terms(caption)
        for sentence in re.split(r"(?<=[.!?])\s+", chunk["text"].removeprefix(caption).strip()):
            observed = {DIRECTIONS.get(word) for word in re.findall(r"\w+", sentence.lower())}
            if len(observed & choices) != 1:
                continue
            terms = direction_terms(sentence)
            if len(required & terms) >= 2 and required <= terms | caption_terms:
                matches.append((sentence, chunk))
    return matches[0] if len(matches) == 1 else None
