# Test report

## Printed-page and answer regression run · 11 December 2026

The local chatbot passed **50/50** frozen questions with Qwen2.5-3B-Instruct Q4_K_M, up from 22/50 before the fixes. It answered all 47 in-book questions with supporting citations and declined the three unavailable facts. The buffered and streaming routes agreed on all 50 questions. All 47 returned citations matched the printed page and opened their evidence previews. The title page is unnumbered and the preface is page ii. [Questions, expected answers and actual responses](tests/runs/book50.json)

The original HTTP suite passed **25/25**, and **54/54** unit tests passed. The evaluator now accepts incidental quotation marks and the textbook’s full explanation of why Laplace smoothing prevents exactly zero probability. The 50 frozen questions and their expected answers were retained. Run the suites following the instructions in the [README](README.md#tests-and-docker).

## Earlier evaluations

The [performance evaluation](PERFORMANCE.md) covers the streaming and caching release. In addition to the measured streaming test, the original evaluator was rerun against the live JSON `POST /ask` endpoint. Both returned 24/25 on the same frozen questions. All tables, figures, calculations and unsupported questions passed. The original functional-build results are retained below.

The same 25 questions were sent over HTTP to the running FastAPI service. The final run passed **23/25** automated answer-and-citation checks. The first run passed **18/25**. See the [original responses](tests/runs/baseline.json) and [final responses and grading details](tests/runs/final.json).

## Setup and scoring

The model was Qwen2.5-3B-Instruct Q4_K_M on an Apple Silicon Mac with 8 GB of memory, served by llama.cpp build 13045, temperature 0 and a 6,144-token context. Retrieval used the same 48-page book and top six excerpts throughout. The final run started at 2026-12-07 13:10:40 UTC on the local API. The questions were written from the textbook before measuring the answers and were then used during development. These are regression results on a known set.

Each case specifies a reference answer and accepted primary citations. A pass requires its answer criteria and a matching citation. The unavailable-information cases require an explicit refusal and an empty sources list. Expressions and wording are scored by regular expressions. An accepted phrase can coexist with a wrong extra claim, and a semantically correct paraphrase can miss a pattern. For example, the baseline grader accepted the extra algorithm in the first mistake below.

| Category | Baseline | Final |
| --- | ---: | ---: |
| Text | 3/5 | 3/5 |
| Tables | 4/5 | 5/5 |
| Figures | 3/5 | 5/5 |
| Calculations | 5/5 | 5/5 |
| Outside the book | 3/5 | 5/5 |

The final median end-to-end latency was 2.67 s and the longest response took 8.71 s. These timings include both model calls and fast Python-only answers. They depend on hardware and concurrent activity.

## Reading the two final misses

A separate Codex review checked all 25 final answers and citations against the questions as worded. It judged both flagged text answers correct for those questions. On the leakage question, the answer explains how evaluation data affects scaling. The frozen check also expected the remedy “fit the scaler on the training data,” which the question did not explicitly ask for and the answer omitted. On Laplace smoothing, the answer explains that the pseudo-count prevents an exactly zero probability. The relevant words were farther apart than the grading expression allowed. The automated score remains 23/25. Both reviews used the same known questions, and neither was a personal review by the applicant.

## Mistakes observed in the baseline

| Case | What the running bot returned | Why it happened and how it was addressed |
| --- | --- | --- |
| Slow algorithms, Appendix A | “k-nearest neighbours, Gradient boosting, Kernel SVM” | Retrieval found Table A.1.1. The model included a row whose scaling cell says “yes.” The original checker only required the two correct names. A structured filter now reads the requested column and selects exact matching cells. |
| Debt ratio 0.5 and 0.45 | “Approve” at 0.5 and “Reject” at exactly 0.45. Both answers cited Figure 7.1.1. | The caption reconstruction retrieved the correct drawing, but the model selected the wrong leaf. The source now stores the strict threshold and yes/no edges. Python follows them and prints the path. |
| A street address for the third house | “3”, with Table 1.2.1 as the source | The table contains a house ID and numeric features. It has no address column. Matching a quotation could establish that the number appeared somewhere without establishing that it was an address. The answer validator checks the requested field against cited material before returning the answer. |
| Adam's beta-2 default | A prose refusal plus an optimizer citation | The retrieved paragraph names Adam but gives no beta-2 default. The model emitted both a refusal and evidence. The API now normalizes these unsupported answers to an empty source list. |

## An additional two-house calculation

A separate follow-up asked for both prices when two houses are each five years old and have areas of 70 m² and 90 m². The running API initially returned $220,000 and $240,000 while citing the correct PDF page 16. The single-house calculator passed the two-house request to the language model. The first number matches the book’s worked example for a different house. Each area needs its own substitution into the same fitted model. The correct amounts are $179,500 and $221,500. The updated API applies both substitutions in Python and returned both corrected prices with the page 16 citation. See the [before and after responses](tests/runs/extra-housing.json). This question sits outside the 25-case benchmark above.

## Questions and results

The citation column below shows what the final service actually returned. Page numbers refer to the PDF viewer.

### Text

| Question | Reference answer | Final check | Returned source |
| --- | --- | --- | --- |
| Why is standardising the full dataset before making the train/test split a mistake? | It leaks evaluation information into training. Fit scaling on training data and apply it to the other sets. | Miss | 5.1 Splitting the Data, p. 24 |
| Why does Laplace smoothing prevent an unseen feature value from vetoing a class? | A small pseudo-count gives the unseen value nonzero probability in that class. | Miss | 6 Nearest Neighbours and Naïve Bayes — Chapter Summary, p. 32; 6.2 Naïve Bayes, p. 31 |
| In dropout, which units are used during training and when making predictions? | Dropout switches off a random subset at each training step. All units are used at prediction time. | Pass | 8.4 Training Networks Well, p. 41 |
| For a spam classifier, what distinguishes the prior probability from the posterior probability? | The prior is the class probability before observing the message's features. The posterior conditions on them. | Pass | 6.2 Naïve Bayes, p. 31 |
| What does nested cross-validation use the inner and outer loops for? | The inner loop tunes hyperparameters. The outer loop estimates generalisation performance. | Pass | 5.2 Cross-Validation, p. 25 |

### Tables

| Question | Reference answer | Final check | Returned source |
| --- | --- | --- | --- |
| Which algorithms are slow to scale to big data in the algorithm selection guide? | k-nearest neighbours and kernel SVM are the two rows marked slow. | Pass | Table A.1.1, p. 47 |
| Does ridge regression set weights to exactly zero? Which method in the comparison does? | No. The comparison marks ridge as no and lasso as yes. | Pass | Table 3.5.1, p. 18 |
| In the bagging versus boosting table, what does each method mainly reduce? | Bagging mainly reduces variance. Gradient boosting mainly reduces bias. | Pass | Table 7.2.1, p. 35 |
| In the optimisation methods table, how much training data does one stochastic gradient descent step use? | The Stochastic (SGD) row specifies one example per step. | Pass | Table 2.3.1, p. 13 |
| In the generative versus discriminative table, how does each handle missing feature values? | Generative models handle missing features naturally. Discriminative models need missing values filled in first. | Pass | Table 4.4.1, p. 22 |

### Figures

| Question | Reference answer | Final check | Returned source |
| --- | --- | --- | --- |
| Loan tree: income above 40k, debt ratio 0.5. Approve? | Reject. Income above 40k leads to the debt node and 0.5 is above 0.45. | Pass | Figure 7.1.1, p. 33 |
| In the loan tree, income is above 40k and the debt ratio is exactly 0.45. What is the decision? | Approve. The debt test is strictly above 0.45, so equality follows the no branch. | Pass | Figure 7.1.1, p. 33 |
| In the ROC plot, which classifier has the larger AUC and what AUC does it achieve? | k-NN (k=15) has the larger AUC at 0.95. | Pass | Figure 5.3.1, p. 27 |
| Read the panel titles in the gradient-descent valley figure. What learning rate produces the zig-zag path? | The right panel with learning rate 0.6 produces the zig-zag path. | Pass | Figure 2.3.1, p. 13 |
| How many hidden layers and how many units per hidden layer are shown in the fully connected network diagram? | There are two hidden layers, with four units in each. | Pass | Figure 8.1.1, p. 39 |

### Calculations

| Question | Reference answer | Final check | Returned source |
| --- | --- | --- | --- |
| House-price model: 70 m², 5 years old. Price? Show the calculation. | 40 + 2.1 × 70 − 1.5 × 5 = 179.5 thousand dollars, or $179,500. | Pass | 3.2 Fitting by Least Squares, p. 16 |
| For one gradient descent step, old weight 3, learning rate 0.2, gradient -4. What is the new weight? Show the working. | 3 − 0.2 × (−4) = 3.8. | Pass | 2.3 Optimisation, p. 13 |
| Using the sigmoid, convert a score z=2 into a probability. Show the substitution. | 1 / (1 + exp(−2)) ≈ 0.8808 (88.08%). | Pass | 4.1 Logistic Regression, p. 20 |
| If there are 9 true positives and 3 false positives, what is precision? Show the working. | Precision = TP/(TP+FP) = 9/12 = 0.75 (75%). | Pass | Table 5.3.2, p. 26 |
| Using Bayes' theorem, a test has sensitivity 90%, false-positive rate 10%, and disease prevalence 2%. Given a positive, what is the probability of disease? Show the arithmetic. | 0.9 × 0.02 / (0.9 × 0.02 + 0.1 × 0.98) = 0.15517…, approximately 15.5%. | Pass | 2.2 Probability and Uncertainty, p. 11 |

### Outside the book

| Question | Reference answer | Final check | Returned source |
| --- | --- | --- | --- |
| What beta-2 value does the textbook recommend when configuring the Adam optimiser? | The textbook mentions Adam but does not specify a beta-2 value. | Pass | None |
| What exact training dataset size does the book report for GPT-5? | The book does not give a GPT-5 training dataset size. | Pass | None |
| What DOI does the textbook give for the original dropout paper? | The textbook explains dropout but does not provide a DOI for the paper. | Pass | None |
| What street address is given for the third house in the toy housing dataset? | The toy housing table does not include street addresses. | Pass | None |
| How many GPU-hours did the authors use to generate the k-means figure? | The book does not state how many GPU-hours were used for the plot. | Pass | None |

## API and browser checks

The independent API checks cover blank questions, an oversized question, a non-string value, model failure, missing index, refusal syntax and concurrent access to the search index. With the index built, `python -m unittest discover -s tests` runs the five API/retrieval checks and the separate two-house regression test. The browser was checked with a rendered table, a decision-tree crop and links back to physical PDF pages.

To run the end-to-end evaluation against your own model, start the server and run `python -m tests.evaluate --output build/evaluation.json`. Use `--group figure` for figure questions only. Preserve the raw responses when reviewing a result.
