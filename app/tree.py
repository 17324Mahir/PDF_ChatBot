"""Walk the loan decision tree transcribed from Figure 7.1.1."""
import re

VALUE = r"\$?([\d,]+(?:\.\d+)?|\.\d+)\s*(k|%|percent|thousand)?(?!\w|\.\d)"
QUALIFIER = r"(at least|at most|greater than|higher than|more than|above|over|below|under|less than|lower than|exactly|of|=|>=|<=|>|<)?"
PREFIX = r"\s*[:=]?\s*(?:is\s+|was\s+|of\s+)?"


def numeric_branch(question, field, threshold):
    name = r"(?:income|salary|earnings|earns?)" if field == "income" else re.escape(field)
    match = re.search(r"\b" + name + r"\b" + PREFIX + QUALIFIER + r"\s*" + VALUE, question)
    if not match:
        return None
    qualifier, raw, unit = match.groups()
    amount = float(raw.replace(",", ""))
    if unit in {"k", "thousand"}:
        amount *= 1000
    if unit in {"%", "percent"}:
        amount /= 100
    if qualifier in {"greater than", "higher than", "more than", "above", "over", ">"}:
        return True if amount >= threshold else None
    if qualifier in {"at least", ">="}:
        return True if amount > threshold else None
    if qualifier in {"below", "under", "less than", "lower than", "at most", "<", "<="}:
        return False if amount <= threshold else None
    return amount > threshold


def guarantor_branch(question):
    if re.search(r"\b(?:no|without a?|hasn't (?:got )?a|does not have a|doesn't have a)\s*guarantor\b|\bguarantor\s*[:=]?\s*(?:no|absent)\b", question):
        return False
    if re.search(r"\b(?:with|has|have) (?:a )?guarantor\b|\bguarantor\s*[:=]?\s*(?:yes|present)\b", question):
        return True
    return None


def decide_loan(question, chunks):
    q = question.casefold().replace("’", "'").replace("debt-to-income ratio", "debt ratio")
    if not re.search(r"\b(?:loan|tree|approv\w*|reject\w*)\b", q):
        return None
    if re.search(r"\b(?:compare|either|both|instead|unless|not above|not below|monthly|weekly|per month|per week)\b", q):
        return None
    # A scenario supplies the branch inputs, but can still ask for an unrelated
    # attribute such as the applicant's address or the model's training time.
    questions = re.findall(r"(?:^|[.,;?!]\s*|\band\s+)(?:who|whose|when|where|what|which|how)\b[^?!.]*", q)
    for part in questions:
        if not re.search(r"\b(?:decision|outcome|verdict|leaf|branch|decid(?:e[sd]?|ing)|"
                         r"predicts?|classif(?:y|ies)|happens?|approve[ds]?|reject(?:s|ed)?)\b", part):
            return None
    chunk = next((c for c in chunks if c.get("tree")), None)
    if not chunk:
        return None
    branch = chunk["tree"]
    path = []
    while isinstance(branch, dict):
        field = branch["field"]
        if "above" in branch:
            decision = numeric_branch(q, field, branch["above"])
            test = f"{field.capitalize()} above {branch['above']:g}"
        else:
            decision = guarantor_branch(q)
            test = "Has a guarantor"
        if decision is None:
            return None
        side = "yes" if decision else "no"
        path.append(f"{test}? {side}.")
        branch = branch[side]
    return f"{branch}. {' '.join(path)}", chunk
