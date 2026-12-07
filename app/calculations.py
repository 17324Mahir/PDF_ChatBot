"""Small, auditable calculators selected only when their book evidence was retrieved."""
import ast
import math
import operator
import re
import unicodedata

NUMBER = r"[-+]?(?:\d+(?:\.\d+)?|\.\d+)"
PERCENT = rf"({NUMBER})\s*(%|percent\b)?"


def normalize(text):
    text = unicodedata.normalize("NFKC", text).lower().replace("−", "-").replace("–", "-")
    return " ".join(text.split())


def number(pattern, text):
    match = re.search(pattern, text)
    if match:
        value = float(match.group(1))
        if math.isfinite(value):
            return value
    return None


def probability(pattern, text):
    match = re.search(pattern, text)
    if match:
        value = float(match.group(1))
        if match.group(2):
            value /= 100
        if 0 <= value <= 1:
            return value
    return None


def labelled(label):
    return rf"(?:{label})\s*(?:=|:|is|of|was|at|to|equals)?\s*({NUMBER})(?!\d|\.\d)"


def house(question, evidence):
    if not ("house" in question or "housing" in question):
        return None
    intent = re.sub(r"house[ -]price model", "model", question)
    if not re.search(r"price|predict|worth|how much|estimate|cost|value", intent):
        return None
    if not ("thousands of dollars" in evidence and "on area" in evidence):
        return None
    # The book states three learned coefficients in prose. Read each by its role.
    # Even when a question mentions these same features, avoid claiming a price
    # as an answer to a residual or counterfactual comparison.
    if re.search(r"residual|differen|more than|less than|increase|decrease|compar|derivative", question):
        return None
    intercept = number(rf"intercept of ({NUMBER})", evidence)
    area_weight = number(rf"weight of ({NUMBER}) on area", evidence)
    age_weight = number(rf"weight of ({NUMBER}) on age", evidence)
    areas = re.findall(rf"({NUMBER})[\s-]*(?:m\s*2\b|sq\.?\s*m\b|square\s+met(?:er|re)s?)", question)
    ages = re.findall(rf"({NUMBER})[\s-]*(?:yrs?|years?)\b", question)
    # Two houses require two results and a single price would be misleading.
    if len(areas) != 1 or len(ages) != 1 or None in (intercept, area_weight, age_weight):
        return None
    area, age = map(float, (areas[0], ages[0]))
    if min(area, age) < 0 or not math.isfinite(area + age):
        return None
    thousands = intercept + area_weight * area + age_weight * age
    dollars = thousands * 1000
    if not math.isfinite(dollars):
        return None
    price = f"${dollars:,.2f}".removesuffix(".00")
    return (f"{intercept:g} + ({area_weight:g} × {area:g}) + ({age_weight:g} × {age:g}) "
            f"= {thousands:g} thousand dollars. The predicted price is {price}.")


def sigmoid(question, evidence):
    if "sigmoid" not in question or "sigmoid" not in evidence:
        return None
    if not ("e" in evidence and ("4.1.1" in evidence or "1 + e" in evidence or "1+e" in evidence)):
        return None
    if re.search(r"derivative|slope|gradient|inverse|threshold", question):
        return None
    z = number(rf"sigmoid\s*\(\s*({NUMBER})\s*\)", question)
    if z is None:
        z = number(labelled(r"\bz|score|logit|input"), question)
    if z is None:
        z = number(rf"sigmoid\s+(?:at|of|for)\s+({NUMBER})", question)
    if z is None or len(re.findall(NUMBER, question)) != 1:
        return None
    # Both branches compute 1 / (1 + exp(-z)) without overflowing on large logits.
    exp = math.exp(-abs(z))
    result = 1 / (1 + exp) if z >= 0 else exp / (1 + exp)
    return f"σ({z:g}) = 1 / (1 + exp(−({z:g}))) ≈ {result:.6g}."


def gradient_step(question, evidence):
    if "gradient" not in question or "learning rate" not in question:
        return None
    if not ("old weight" in evidence and "learning rate" in evidence and "gradient" in evidence):
        return None
    if re.search(r"[2-9]\d* (?:iterations?|updates?|steps?)|momentum|adam|vector", question):
        return None
    weight = number(labelled(r"\b(?:weight|w)"), question)
    rate = number(labelled(r"learning rate"), question)
    gradient = number(labelled(r"gradient"), question)
    if None in (weight, rate, gradient):
        return None
    value = weight - rate * gradient
    if not math.isfinite(value):
        return None
    return f"New weight = old weight − learning rate × gradient = {weight:g} − ({rate:g} × {gradient:g}) = {value:g}."


def medical_test(question, evidence):
    if not re.search(r"disease|medical test|test positive|positive test|positive result|prevalence", question):
        return None
    target = r"true cases|actually (?:ill|sick|have|has)|posterior|\bppv\b|positive predictive value|(?:chance|probability) of (?:the |having the |having |being )?(?:disease|ill|sick|condition)"
    if "odds" in question or not re.search(target, question) or "positive" not in question or "test detects" not in evidence:
        return None
    if re.search(r"negative result|negative test|test negative|specificity|false negative", question):
        return None
    prior = probability(rf"disease affects {PERCENT}", evidence)
    sensitivity = probability(rf"test detects it in {PERCENT}", evidence)
    fpr = probability(rf"wrongly signals it in {PERCENT}", evidence)
    if None in (prior, sensitivity, fpr):
        return None
    # Accept explicit changes to any rate. Unassigned numbers make the intended
    # computation ambiguous, so leave these to the grounded reasoning path.
    patterns = [
        rf"(?:prevalence|prior|disease affects|condition affects|disease rate)\s*(?:of|=|:|is|to)?\s*{PERCENT}",
        rf"(?:sensitivity|true positive rate|detection rate)\s*(?:of|=|:|is)?\s*{PERCENT}",
        rf"(?:false[ -]positive rate)\s*(?:of|=|:|is)?\s*{PERCENT}",
    ]
    rates = [prior, sensitivity, fpr]
    remainder = question
    supplied_rates = 0
    for i, pattern in enumerate(patterns):
        if re.search(pattern, question):
            value = probability(pattern, question)
            if value is None:
                return None
            rates[i] = value
            supplied_rates += 1
            remainder = re.sub(pattern, "", remainder, count=1)
    if re.search(NUMBER, remainder):
        return None
    if supplied_rates < 3 and not re.search(r"medical[ -]test|book|example|exercise", question):
        return None
    prior, sensitivity, fpr = rates
    true_positive = prior * sensitivity
    positive = true_positive + (1 - prior) * fpr
    if not positive:
        return "The positive-test probability is zero, so the conditional probability given a positive test is undefined."
    return (f"P(disease | positive) = ({prior:g} × {sensitivity:g}) / "
            f"[({prior:g} × {sensitivity:g}) + ((1 − {prior:g}) × {fpr:g})] "
            f"= {true_positive:g} / {positive:g} ≈ {true_positive / positive:.2%}.")


def classification_metrics(question, evidence):
    names = {"accuracy": ("TP", "TN", "FP", "FN"), "precision": ("TP", "FP"),
             "recall": ("TP", "FN"), "specificity": ("TN", "FP"), "f1": ("TP", "FP", "FN")}
    metric_names = [m for m in names if re.search(rf"\b{m}\b", question)]
    if not metric_names or not all(m in evidence for m in metric_names):
        return None
    # The table is the source for all five identities, including the harmonic mean for F1.
    if not all(term in evidence for term in ("tp", "fp", "fn", "harmonic mean")):
        return None
    aliases = {"TP": "true positives?", "FP": "false positives?",
               "TN": "true negatives?", "FN": "false negatives?"}
    counts = {}
    for key, alias in aliases.items():
        label = rf"\b(?:{key.lower()}|{alias})\b"
        value = number(labelled(label), question)
        if value is None:
            value = number(rf"({NUMBER})\s+{label}", question)
        if value is not None:
            if value < 0 or not value.is_integer():
                return None
            counts[key] = int(value)
    if not all(key in counts for m in metric_names for key in names[m]):
        return None
    results = []
    for name in metric_names:
        values = [counts[key] for key in names[name]]
        if name == "accuracy":
            numerator, denominator = values[0] + values[1], sum(values)
            formula = "(TP + TN) / (TP + TN + FP + FN)"
        elif name == "f1":
            numerator, denominator = 2 * values[0], 2 * values[0] + sum(values[1:])
            formula = "2TP / (2TP + FP + FN)"
        else:
            numerator, denominator = values[0], sum(values)
            first, second = names[name]
            formula = f"{first} / ({first} + {second})"
        ratio = f"{numerator / denominator:.2%}" if denominator else "undefined (zero denominator)"
        results.append(f"{name.capitalize()} = {formula} = {numerator}/{denominator} = {ratio}.")
    return " ".join(results)


def calculate(question, chunks):
    """Return (working, evidence chunk) for a recognised complete problem."""
    question = normalize(question)
    for chunk in chunks:
        evidence = normalize(chunk["text"])
        for solver in (house, sigmoid, gradient_step, medical_test, classification_metrics):
            working = solver(question, evidence)
            if working:
                return working, chunk
    return None


_OPERATORS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
              ast.Div: operator.truediv, ast.Pow: operator.pow}


def arithmetic(expression, evidence):
    """Evaluate a small arithmetic expression only over evidenced numeric literals."""
    if not isinstance(expression, str) or len(expression) > 160:
        raise ValueError("Expression too long")
    expression = normalize(expression).replace("×", "*").replace("÷", "/").replace("^", "**")
    if not re.fullmatch(r"[0-9.+*/() -]+", expression):
        raise ValueError("Expected a plain numeric expression")
    tree = ast.parse(expression.strip(), mode="eval")
    if sum(1 for _ in ast.walk(tree)) > 60 or not isinstance(tree.body, ast.BinOp):
        raise ValueError("Expected a short calculation")
    # A minus sign is a syntax node; the magnitude is the actual literal.
    # Normalise thousands in the source before extracting operands.
    text = re.sub(r"(?<=\d)[ ,](?=\d{3}(?!\d))", "", normalize(evidence))
    allowed = {abs(float(value)) for value in re.findall(NUMBER, text)}
    small = "zero one two three four five six seven eight nine ten".split()
    allowed.update(i for i, word in enumerate(small) if re.search(rf"\b{word}\b", text))

    def visit(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            if abs(node.value) in allowed:
                return float(node.value)
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            value = visit(node.operand)
            return -value if isinstance(node.op, ast.USub) else value
        elif isinstance(node, ast.BinOp) and type(node.op) in _OPERATORS:
            left, right = visit(node.left), visit(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 12:
                raise ValueError("Exponent too large")
            value = _OPERATORS[type(node.op)](left, right)
            if isinstance(value, (int, float)) and math.isfinite(value) and abs(value) <= 1e100:
                return value
        raise ValueError("Unsupported operation or operand missing from evidence")

    return visit(tree.body)
