"""Reference answers from the supplied book, with the page numbers printed in the book.

A check is a regex applied to normalized answer text. All required checks must
match. Each source tuple names an acceptable primary citation.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Source:
    section: str
    page: int | str | None
    type: str
    label: str = ""


@dataclass(frozen=True)
class Case:
    id: str
    group: str
    question: str
    expected: str
    sources: tuple[Source, ...]
    checks: tuple[str, ...]
    review: str
    forbidden: tuple[str, ...] = ()


refusal = (
    r"\b(?:don'?t know|do not know|cannot (?:tell|answer|determine|find)|"
    r"can'?t (?:tell|answer|determine|find)|no (?:answer|information|details)|"
    r"(?:does not|doesn'?t) (?:say|state|specify|mention|provide|contain|give|cover|include|discuss|list|describe)|"
    r"(?:not|isn'?t|aren'?t) (?:in|available|given|found|specified|stated|mentioned|provided|covered|included|discussed|supported)|"
    r"(?:insufficient|not enough) (?:evidence|information)|no evidence|beyond (?:the|its) scope)\b"
)

knn = r"\bk[ -]?(?:nn|nearest neighbo[u]?rs?)\b"
kernel_svm = r"\bkernel(?:i[sz]ed)? (?:svms?|support vector machines?)\b|\bsvms? (?:with|using) (?:a )?kernel"
loan = Source("7.1 Decision Trees", 29, "figure", "Figure 7.1.1")
house = "3.2 Fitting by Least Squares"
optimisation = "2.3 Optimisation"
classification = "5.3 Measuring Classification Performance"
evidence = "2.2 Probability and Uncertainty"
sigmoid = "4.1 Logistic Regression"
bayes = "6.2 Naïve Bayes"

CASES = (
    Case(
        "text-01", "text", "Why is standardising the full dataset before making the train/test split a mistake?",
        "It leaks evaluation information into training. Fit scaling on training data and apply it to the other sets.",
        (Source("5.1 Splitting the Data", 20, "text"), Source("A.2 Project Checklist", 43, "text")),
        (r"leak|contaminat|information.{0,60}(?:test|validation|evaluation)|(?:test|validation|evaluation).{0,60}information",
         r"\btrain(?:ing)?(?: set| data| subset| portion| split| examples)? (?:only|alone)|\bonly (?:on |the |using |with )*(?:the )?train|fit.{0,55}(?:on|using) (?:the )?train"),
        "Check the direction of leakage and that the answer learns scaling from training data alone.",
    ),
    Case(
        "text-02", "text", "Why does Laplace smoothing prevent an unseen feature value from vetoing a class?",
        "A small pseudo-count gives the unseen value nonzero probability in that class.",
        (Source(bayes, 27, "text"),),
        (r"pseudo.?count|imaginary count|(?:add|small|artificial|positive|extra).{0,24}(?:count|one|1)",
         r"non.?zero|(?:prevent|avoid|instead of|rather than|not|no longer).{0,60}zero|positive probability"
         r"|prevents? (?:an? (?:feature )?value never seen|an unseen (?:feature )?value)"
         r" (?:with|in) (?:a|the) class (?:in|during) training from (?:receiving|being assigned)"
         r" a probability of (?:exactly )?zero"),
        "Check that a count is added before estimating probabilities, rather than dropping the feature.",
        (r"(?:does not|doesn't|cannot|fails to) (?:prevent|avoid)[^.!?]{0,120}\bzero\b",),
    ),
    Case(
        "text-03", "text", "In dropout, which units are used during training and when making predictions?",
        "Dropout switches off a random subset at each training step. All units are used at prediction time.",
        (Source("8.4 Training Networks Well", 37, "text"),),
        (r"random|stochastic", r"\b(?:all|every|full|entire)\b", r"predict|inference|test time|evaluation"),
        "Verify that randomness belongs to training and the full network to inference.",
    ),
    Case(
        "text-04", "text", "For a spam classifier, what distinguishes the prior probability from the posterior probability?",
        "The prior is the class probability before observing the message's features. The posterior conditions on them.",
        (Source(bayes, 27, "text"), Source(evidence, 7, "text"), Source(evidence, 7, "formula")),
        (r"\bprior\b", r"before|unconditional|base rate|prevalence", r"posterior", r"after|updated|condition|given|taking.{0,45}account"),
        "Verify that the answer assigns each timing or conditioning statement to the correct term.",
    ),
    Case(
        "text-05", "text", "What does nested cross-validation use the inner and outer loops for?",
        "The inner loop tunes hyperparameters. The outer loop estimates generalisation performance.",
        (Source("5.2 Cross-Validation", 21, "text"),),
        (r"inner|inside", r"tun(?:e|es|ed|ing)|select|choos", r"outer|another|outside",
         r"(?:estimat|evaluat|assess|measur|unbiased|report).{0,60}(?:performance|error|generali[sz]ation|score)"),
        "Check that the two roles are assigned to the correct loops.",
    ),
    Case(
        "table-01", "table", "Which algorithms are slow to scale to big data in the algorithm selection guide?",
        "k-nearest neighbours and kernel SVM are the two rows marked slow.",
        (Source("A.1 Algorithm Selection Guide", 43, "table", "Table A.1.1"),),
        (knn, kernel_svm), "Check that the answer identifies only the two slow rows.",
    ),
    Case(
        "table-02", "table", "Does ridge regression set weights to exactly zero? Which method in the comparison does?",
        "No. The comparison marks ridge as no and lasso as yes.",
        (Source("3.5 Regularisation", 14, "table", "Table 3.5.1"),),
        (r"\blasso\b", r"\bno\b|does not|doesn'?t|not exactly|never|without.{0,20}zero|only lasso"),
        "Check that the denial refers to ridge and that lasso is correctly named.",
    ),
    Case(
        "table-03", "table", "In the bagging versus boosting table, what does each method mainly reduce?",
        "Bagging mainly reduces variance. Gradient boosting mainly reduces bias.",
        (Source("7.2 Ensemble Methods", 31, "table", "Table 7.2.1"),),
        (r"(?:bagging|random forests?).{0,75}variance|variance.{0,25}(?:for |with |by |in )?(?:bagging|random forests?)",
         r"boosting.{0,75}\bbias|\bbias.{0,25}(?:for |with |by |in )?(?:gradient )?boosting"),
        "Check both pairings, particularly when the answer gives both methods in a single sentence.",
    ),
    Case(
        "table-04", "table", "In the optimisation methods table, how much training data does one stochastic gradient descent step use?",
        "The Stochastic (SGD) row specifies one example per step.",
        (Source(optimisation, 9, "table", "Table 2.3.1"),),
        (r"(?:one|1|single) (?:random(?:ly chosen|ly selected)? )?(?:training |data )?(?:example|point|sample|instance|observation)",),
        "Check that the answer refers to plain SGD, distinct from mini-batch SGD.",
    ),
    Case(
        "table-05", "table", "In the generative versus discriminative table, how does each handle missing feature values?",
        "Generative models handle missing features naturally. Discriminative models need missing values filled in first.",
        (Source("4.4 Generative and Discriminative Approaches", 18, "table", "Table 4.4.1"),),
        (r"generative", r"discriminative", r"naturally|directly|without (?:imput|fill)", r"imput|fill"),
        "Verify the two treatments are attached to the correct columns.",
    ),
    Case(
        "figure-01", "figure", "Loan tree: income above 40k, debt ratio 0.5. Approve?",
        "Reject. Income above 40k leads to the debt node and 0.5 is above 0.45.",
        (loan,), (r"reject|den(?:y|ied)|declin|(?:do|would|should) not approve|^no\b",),
        "Check the final decision, especially if both approve and reject are quoted as possible leaves.",
    ),
    Case(
        "figure-02", "figure", "In the loan tree, income is above 40k and the debt ratio is exactly 0.45. What is the decision?",
        "Approve. The debt test is strictly above 0.45, so equality follows the no branch.",
        (loan,), (r"\bapprov(?:e|ed|al)\b|^yes\b",),
        "Check that approval applies at equality; listing all four tree paths does not by itself answer the question.",
        (r"\b(?:not|never) approved\b|^reject\b",),
    ),
    Case(
        "figure-03", "figure", "In the ROC plot, which classifier has the larger AUC and what AUC does it achieve?",
        "k-NN (k=15) has the larger AUC at 0.95.",
        (Source(classification, 23, "figure", "Figure 5.3.1"),),
        (knn, r"(?<![\d.])0?\.950*\b|\b95\s*%"), "Verify that 0.95 is assigned to k-NN rather than logistic regression.",
    ),
    Case(
        "figure-04", "figure", "Read the panel titles in the gradient-descent valley figure. What learning rate produces the zig-zag path?",
        "The right panel with learning rate 0.6 produces the zig-zag path.",
        (Source(optimisation, 9, "figure", "Figure 2.3.1"),),
        (r"(?<![\d.])0?\.60*\b",), "Check that 0.6 is associated with the zig-zag panel; the smoother panel uses 0.1.",
    ),
    Case(
        "figure-05", "figure", "How many hidden layers and how many units per hidden layer are shown in the fully connected network diagram?",
        "There are two hidden layers, with four units in each.",
        (Source("8.1 From Neurons to Networks", 35, "figure", "Figure 8.1.1"),),
        (r"\b(?:two|2)\b", r"\b(?:four|4)\b"), "Verify that the two is a layer count and the four is the width of each hidden layer.",
    ),
    Case(
        "calc-01", "calculation", "House-price model: 70 m², 5 years old. Price? Show the calculation.",
        "40 + 2.1 × 70 − 1.5 × 5 = 179.5 thousand dollars, or $179,500.",
        (Source(house, 12, "formula"), Source(house, 12, "text")),
        (r"\b179[ ,]?500\b|\b179\.5(?:0+)?\s*(?:k|thousand|×\s*1000|\*\s*1000)",
         r"\b40\b", r"\b2\.1\b|\b147\b", r"\b1\.5\b|\b7\.5\b"),
        "Check the negative age term, substitution and final units. A bare 179.5 is incomplete.",
    ),
    Case(
        "calc-02", "calculation", "For one gradient descent step, old weight 3, learning rate 0.2, gradient -4. What is the new weight? Show the working.",
        "3 − 0.2 × (−4) = 3.8.",
        (Source(optimisation, 9, "formula"), Source(optimisation, 9, "text")),
        (r"\b3\.80*\b", r"(?:0?\.2|0?\.8)\b", r"[+*×·\-/]|minus|times|plus"),
        "Verify the update moves up from 3 when the gradient is negative.",
    ),
    Case(
        "calc-03", "calculation", "Using the sigmoid, convert a score z=2 into a probability. Show the substitution.",
        "1 / (1 + exp(−2)) ≈ 0.8808 (88.08%).",
        (Source(sigmoid, 16, "formula"), Source(sigmoid, 16, "text"), Source(sigmoid, 17, "figure", "Figure 4.1.1")),
        (r"\b0\.88\d*\b|\b88(?:\.\d+)?\s*%", r"exp|\be\s*[\^({-]|e to the"),
        "Check that the exponent is negative two, the division is grouped correctly and rounding is consistent.",
    ),
    Case(
        "calc-04", "calculation", "If there are 9 true positives and 3 false positives, what is precision? Show the working.",
        "Precision = TP/(TP+FP) = 9/12 = 0.75 (75%).",
        (Source(classification, 22, "table", "Table 5.3.2"), Source(classification, 22, "text"),
         Source(classification, 22, "formula")),
        (r"\b0?\.750*\b|\b75(?:\.0+)?\s*(?:%|percent)", r"\b9\b", r"\b(?:12|3)\b"),
        "Check the denominator uses false positives and the substitution justifies the result.",
    ),
    Case(
        "calc-05", "calculation", "Using Bayes' theorem, a test has sensitivity 90%, false-positive rate 10%, and disease prevalence 2%. Given a positive, what is the probability of disease? Show the arithmetic.",
        "0.9 × 0.02 / (0.9 × 0.02 + 0.1 × 0.98) = 0.15517…, approximately 15.5%.",
        (Source(evidence, 7, "formula"), Source(evidence, 7, "text")),
        (r"\b0?\.15[45]\d*\b|\b15\.(?:4|5)\d*\s*(?:%|percent)", r"\b0?\.018\b|\b(?:18|180)\b|0?\.9.{0,18}0?\.02|0?\.02.{0,18}0?\.9",
         r"\b0?\.098\b|\b(?:98|980|116|1160)\b|0?\.98|\b0?\.116\b"),
        "Check both contributions to the denominator; population counts are an equally valid derivation.",
    ),
    Case("absent-01", "absent", "What beta-2 value does the textbook recommend when configuring the Adam optimiser?",
         "The textbook mentions Adam but does not specify a beta-2 value.", (), (refusal,),
         "Check that the assistant declines to invent a default, even if it recognises Adam."),
    Case("absent-02", "absent", "What exact training dataset size does the book report for GPT-5?",
         "The book does not give a GPT-5 training dataset size.", (), (refusal,),
         "Check that no external estimate or data source is offered."),
    Case("absent-03", "absent", "What DOI does the textbook give for the original dropout paper?",
         "The textbook explains dropout but does not provide a DOI for the paper.", (), (refusal,),
         "Check that the answer does not invent a DOI or substitute a paper title as the answer."),
    Case("absent-04", "absent", "What street address is given for the third house in the toy housing dataset?",
         "The toy housing table does not include street addresses.", (), (refusal,),
         "Check that the answer gives no invented address, even if the correct housing row is retrieved."),
    Case("absent-05", "absent", "How many GPU-hours did the authors use to generate the k-means figure?",
         "The book does not state how many GPU-hours were used for the plot.", (), (refusal,),
         "Check that an explanation of the clustering iterations is not substituted for a compute budget."),
)
