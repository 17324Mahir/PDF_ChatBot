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


AREA_UNIT = r"(?:m\s*2|sq\.?\s*m|square\s+met(?:er|re)s?)"
AGE_UNIT = r"(?:yrs?|years?)(?![\s-]+(?:ago|later|after|before|since|from now|of (?!age\b))\b)"
HOUSE_PRICE_MODEL = re.compile(r"\b(?:house|housing|home)[ -]price model\b")
MISSING_HOUSE_INPUT = re.compile(r"\b(?:unknown|missing|unspecified|not (?:known|given|provided|specified))\b")
AGE_QUALIFIER = re.compile(r"\b(?:not|under|over|younger than|older than|at least|at most|in|after|within|"
                           r"(?:owned|occupied|rented|vacant|listed|lived) for) $")
AGE_SUFFIX = r"(?:[ -]old| of age)\b"
HOUSE_COUNT_WORDS = "two three four five six seven eight nine ten".split()
HOUSE_COUNT = rf"(?:\d+|{'|'.join(HOUSE_COUNT_WORDS)})"
SHARED_HOUSE_GROUP = (
    rf"(?:(?:both|all|each)(?: (?:of )?(?:(?:the|these|those) )?(?:{HOUSE_COUNT} )?"
    r"(?:houses?|homes?|them))?|every (?:house|home))"
)


def measurements(question, unit):
    # A unit may follow every value, or the whole list ("70, 80 and 90 m²").
    group = rf"({NUMBER}(?:(?:\s*,\s*(?:and\s+)?|\s+and\s+){NUMBER})*)"
    pattern = rf"(?<![\w.]){group}[\s-]*{unit}\b"
    matches = list(re.finditer(pattern, question))
    values = [float(n) for match in matches for n in re.findall(NUMBER, match[1])]
    return values, matches


def house_price_request(question):
    if not re.search(r"\b(?:house|houses|housing|home|homes)\b", question):
        return False
    intent = HOUSE_PRICE_MODEL.sub("model", question)
    return bool(re.search(r"price|predict|worth|how much|estimat|cost|value", intent)
                or re.match(r"(?:house|housing|home)[ -]price model\s*:", question))


def explicitly_shared(question, measurement, feature):
    """Look for a group or a shared feature attached to this measurement."""
    before = question[:measurement.start()]
    after = question[measurement.end():]
    feature_label = rf"(?:an? )?{feature}(?: of| is)?"
    if feature == "age":
        after = re.sub(rf"^{AGE_SUFFIX}", "", after)
        feature_label += r"|aged"
    qualifier = rf"(?:(?:{feature_label}) )?"
    # Include a collective modifier such as "two 5-year-old houses". Limit the
    # counted subject to the request or its own clause, where it identifies the group.
    counted_group = rf"(?:^|[.!?;:,] |\b(?:for|given|consider|(?:prices?|values?) of) )(?:the )?{HOUSE_COUNT}"
    subject = rf"(?:\b{SHARED_HOUSE_GROUP}|\bthey|{counted_group} (?:houses|homes)(?: that| which)?)"
    return bool(
        re.search(rf"\b(?:same|shared|common) {feature}(?: of| is)?\s*[:=,]?\s*$", before)
        or re.search(rf"{subject} (?:(?:is|are|was|were|has|have|share|being|with) )?{qualifier}$", before)
        or (re.match(r" (?:houses|homes)\b", after) and re.search(rf"{counted_group} $", before))
        or re.match(rf"\s+(?:each(?: (?:house|home))?|apiece|for {SHARED_HOUSE_GROUP})\b"
                    r"(?=\s*(?:[,.;?!]|$)|\s+(?:and|with)\b)", after)
    )


def house_price_inputs(question):
    """Return area/age pairs or a clarification for a concrete prediction request."""
    if not house_price_request(question):
        return None, None
    areas, area_spans = measurements(question, AREA_UNIT)
    ages, age_spans = measurements(question, AGE_UNIT)
    plural = re.search(r"\b(?:houses|homes|(?:other|another|second) (?:house|home)|"
                       r"and (?:another|the other)|both (?:prices|predictions))\b", question)
    varying_areas = len(areas) > 1
    varying_ages = len(ages) > 1
    multiple = varying_areas or varying_ages or bool(plural)
    missing = MISSING_HOUSE_INPUT.search(question)
    if not (areas or ages or (missing and re.search(r"\b(?:age|area)\b", question))
            or (multiple and HOUSE_PRICE_MODEL.search(question))):
        return None, None

    age_hint = ("Please provide each house's age in years, or explicitly state that they share one age."
                if multiple else "Please provide the house's age in years.")
    area_hint = ("Please provide each house's area in square metres, or explicitly state that they share one area."
                 if multiple else "Please provide the house's area in square metres.")
    pair_hint = "Please provide the area in square metres and the age in years for one house at a time."
    if not areas and not ages:
        return None, pair_hint
    if not ages or any(AGE_QUALIFIER.search(question[:match.start()]) for match in age_spans):
        return None, age_hint
    if not areas:
        return None, area_hint
    if missing or any(not math.isfinite(n) or n < 0 for n in areas + ages):
        return None, pair_hint
    if not multiple:
        return [(areas[0], ages[0])], None

    # A single value may be reused only when the wording applies it to the group.
    if varying_areas == varying_ages:
        return None, pair_hint
    shared_feature = "age" if varying_areas else "area"
    shared_span = age_spans[0] if varying_areas else area_spans[0]
    if not explicitly_shared(question, shared_span, shared_feature):
        return None, age_hint if varying_areas else area_hint

    remainder = question
    for match in sorted(area_spans + age_spans, key=lambda m: m.start(), reverse=True):
        suffix = remainder[match.end():]
        if match in age_spans:
            suffix = re.sub(rf"^{AGE_SUFFIX}", "", suffix)
        remainder = remainder[:match.start()] + " " + suffix
    count_pattern = rf"\b({HOUSE_COUNT})\s+(?:houses|homes)\b"
    counts = [int(n) if n.isdecimal() else HOUSE_COUNT_WORDS.index(n) + 2
              for n in re.findall(count_pattern, remainder)]
    if any(count != max(len(areas), len(ages)) for count in counts):
        return None, pair_hint
    remainder = re.sub(count_pattern, "", remainder)
    if re.search(rf"\d|\b(?:not|except|respectively|different {shared_feature}s)\b|n['’]t\b", remainder):
        return None, pair_hint
    if varying_areas:
        ages *= len(areas)
    else:
        areas *= len(ages)
    return list(zip(areas, ages, strict=True)), None


def house_price_clarification(question):
    _, hint = house_price_inputs(normalize(question))
    if hint:
        return "I don't know the predicted price from the supplied inputs. " + hint


def house(question, evidence):
    if not ("thousands of dollars" in evidence and "on area" in evidence):
        return None
    # The book states three learned coefficients in prose. Read each by its role.
    # Even when a question mentions these same features, avoid claiming a price
    # as an answer to a residual or counterfactual comparison.
    if re.search(r"\b(?:residuals?|differences?|more than|less than|increas\w*|decreas\w*|compar\w*|derivatives?)\b",
                 question):
        return None
    inputs, _ = house_price_inputs(question)
    if not inputs:
        return None
    intercept = number(rf"intercept of ({NUMBER})", evidence)
    area_weight = number(rf"weight of ({NUMBER}) on area", evidence)
    age_weight = number(rf"weight of ({NUMBER}) on age", evidence)
    if None in (intercept, area_weight, age_weight):
        return None
    prices = []
    for area, age in inputs:
        thousands = intercept + area_weight * area + age_weight * age
        dollars = thousands * 1000
        if not math.isfinite(dollars):
            return None
        price = f"${dollars:,.2f}".removesuffix(".00")
        label = f"{area:g} m², {age:g} years old: " if len(inputs) > 1 else ""
        prices.append(f"{label}{intercept:g} + ({area_weight:g} × {area:g}) + ({age_weight:g} × {age:g}) "
                      f"= {thousands:g} thousand dollars. The predicted price is {price}.")
    return "\n".join(prices)


DECIMAL_WORDS = "zero one two three four five six seven eight nine".split()
DECIMAL_REQUEST = re.compile(
    rf"\b({'|'.join(DECIMAL_WORDS)}|[0-9])[- ]decimal(?: places?| points?|s)?\b"
)
WHOLE_PERCENT = re.compile(r"\b(?:whole percent(?:age)?|nearest percent(?:age)?)\b")


def format_probability(value, question, default_percent):
    whole = WHOLE_PERCENT.search(question)
    decimal = DECIMAL_REQUEST.search(question)
    places = None
    if whole:
        places = 0
    elif decimal:
        places = int(decimal[1]) if decimal[1].isdigit() else DECIMAL_WORDS.index(decimal[1])
    percent = default_percent or whole or re.search(r"\bas (?:a )?percent(?:age)?\b|\bwhat percentage\b", question)
    if re.search(r"\bas (?:a )?decimal\b", question):
        percent = False
    if percent:
        return f"{value:.{places if places is not None else 2}%}"
    return f"{value:.{places}f}" if places is not None else f"{value:.6g}"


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
    if z is None or len(re.findall(NUMBER, DECIMAL_REQUEST.sub("", question))) != 1:
        return None
    # Both branches compute 1 / (1 + exp(-z)) without overflowing on large logits.
    exp = math.exp(-abs(z))
    result = 1 / (1 + exp) if z >= 0 else exp / (1 + exp)
    return f"σ({z:g}) = 1 / (1 + exp(−({z:g}))) ≈ {format_probability(result, question, False)}."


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
    if re.search(NUMBER, DECIMAL_REQUEST.sub("", remainder)):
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
            f"= {true_positive:g} / {positive:g} ≈ {format_probability(true_positive / positive, question, True)}.")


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
        ratio = format_probability(numerator / denominator, question, True) if denominator else "undefined (zero denominator)"
        results.append(f"{name.capitalize()} = {formula} = {numerator}/{denominator} = {ratio}.")
    return " ".join(results)


VALUE_LIST = rf"{NUMBER}(?:(?:\s*,\s*(?:and\s+)?|\s+and\s+){NUMBER})*"
VECTOR = r"\[[^\[\]]*\]|\([^()]*\)"


def parse_values(text):
    if text.startswith(("[", "(")):
        text = text[1:-1].strip()
    if not re.fullmatch(VALUE_LIST, text):
        return []
    values = [float(n) for n in re.findall(NUMBER, text)]
    return values if all(math.isfinite(x) for x in values) else []


def supplied_values(question, introducer):
    """Accept one complete numeric list explicitly introduced as the inputs."""
    match = re.search(rf"(?:{introducer})\s*(?P<values>{VECTOR}|{VALUE_LIST})", question)
    if not match:
        return []
    tail = question[match.end():]
    if re.match(r"\s*(?:[,/×*]|and\s+(?:another|unknown|missing|[a-z]\b))|^[\w]", tail):
        return []
    if re.search(NUMBER, question[:match.start()] + tail):
        return []
    return parse_values(match["values"])


def dot_product(question, evidence):
    if "dot product" not in question or "multiplying their corresponding entries and adding" not in evidence:
        return None
    operands = re.findall(VECTOR, question)
    if len(operands) != 2 or re.search(NUMBER, re.sub(VECTOR, "", question)):
        return None
    left, right = map(parse_values, operands)
    if not left or len(left) != len(right):
        return None
    products = [a * b for a, b in zip(left, right)]
    result = sum(products)
    if math.isfinite(result):
        terms = " + ".join(f"({a:g} × {b:g})" for a, b in zip(left, right))
        evaluated = " + ".join(f"({p:g})" for p in products)
        return f"Dot product = {terms} = {evaluated} = {result:g}."


def mean_squared_error(question, evidence):
    if not re.search(r"\b(?:mean squared error|mse)\b", question) or "average of the squared residuals" not in evidence:
        return None
    if re.search(r"\b(?:weighted|root|rmse)\b", question):
        return None
    values = supplied_values(question, r"\bresiduals?\b(?: (?:for|of) [\w ]+? (?=are|were))?\s*(?:are|were|of|=|:)?")
    if values:
        result = sum(v * v for v in values) / len(values)
        if math.isfinite(result):
            terms = " + ".join(f"({v:g})²" for v in values)
            return f"Mean squared error = ({terms}) / {len(values)} = {result:g}."


def relu_outputs(question, evidence):
    if not re.search(r"\b(?:relu|rectified linear unit)\b", question):
        return None
    if "outputs its input unchanged when it is positive and zero otherwise" not in evidence:
        return None
    if re.search(r"\b(?:leaky|slope|gradient|derivative|tanh|sigmoid|weighted|bias)\b", question):
        return None
    values = supplied_values(
        question, r"\b(?:feed|inputs?\s*(?:are|of|is|=|:)?|relu\s*(?:of|at|on)?|appl(?:y|ied) relu to)"
    )
    if values:
        return ", ".join(f"ReLU({value:g}) = {max(0, value):g}" for value in values) + "."


def information_gain(question, evidence):
    if "information gain" not in question or "minus the size-weighted average impurity" not in evidence:
        return None
    parent_pattern = rf"\bparent(?: node| group)?(?: has| with)? (entropy|impurity)\s*(?:is|of|=|:)?\s*({NUMBER})"
    parent = re.search(parent_pattern, question)
    if not parent:
        return None
    child_pattern = rf"(?<![\w.+-])(\d+) (?:examples|observations|samples|instances|items)\s*(?:,?\s*(?:and|with))?\s*{parent[1]}\s*(?:is|of|=|:)?\s*({NUMBER})"
    children = re.findall(child_pattern, question)
    if len(children) < 2 or re.search(NUMBER, re.sub(child_pattern, "", re.sub(parent_pattern, "", question))):
        return None
    groups = [(int(n), float(impurity)) for n, impurity in children]
    parent_impurity = float(parent[2])
    if parent_impurity < 0 or not math.isfinite(parent_impurity):
        return None
    if any(n <= 0 or impurity < 0 or not math.isfinite(impurity) for n, impurity in groups):
        return None
    total = sum(n for n, _ in groups)
    gain = parent_impurity - sum(n / total * impurity for n, impurity in groups)
    if math.isfinite(gain):
        weighted = " + ".join(f"{n}/{total} × {impurity:g}" for n, impurity in groups)
        units = " bits" if "bit" in question else ""
        return f"Information gain = {parent_impurity:g} − ({weighted}) = {gain:g}{units}."


def calculate(question, chunks):
    """Return (working, evidence chunk) for a recognised complete problem."""
    question = normalize(question)
    for chunk in chunks:
        evidence = normalize(chunk["text"])
        for solver in (house, sigmoid, gradient_step, medical_test, classification_metrics,
                       dot_product, mean_squared_error, relu_outputs, information_gain):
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
