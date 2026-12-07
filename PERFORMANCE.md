# Chatbot performance

Across 25 distinct questions, a complete first-pass answer took **0.310 s on average**, down from **1.887 s** (83.6% lower). The first piece of answer text reached the client in 0.268 s on average. All trials used the same local Qwen2.5-3B-Instruct Q4_K_M model. Accuracy on the frozen checks was 23/25 before and 24/25 after.

## Measurements

Each pair of columns compares the original buffered user experience with the optimized streaming experience. Each process started with empty application caches and a prebuilt index of 367 chunks. The repeat sweep sent the same 25 questions again, in the original order.

| Metric | First, before | First, after | Repeat, before | Repeat, after |
| --- | ---: | ---: | ---: | ---: |
| Average complete response | 1.887 s | 0.310 s | 1.666 s | 0.69 ms |
| Median complete response | 1.456 s | 9.24 ms | 1.465 s | 0.67 ms |
| p95 complete response | 6.307 s | 1.541 s | 4.463 s | 0.90 ms |
| Average first visible answer text | 1.887 s | 0.268 s | 1.666 s | 0.63 ms |
| p95 first visible answer text | 6.307 s | 1.431 s | 4.463 s | 0.83 ms |
| Average retrieval | 23.59 ms | 10.38 ms | 34.21 ms | 0.00 ms |
| p95 retrieval | 89.06 ms | 55.18 ms | 131.24 ms | 0.00 ms |
| Average answer-stage time | 1.856 s | 0.298 s | 1.626 s | 0.00 ms |
| Actual model calls | 16 | 9 | 16 | 0 |
| Total input message characters | 51,690 | 16,149 | 51,690 | 0 |
| Automated answer and citation checks | 23/25 | 24/25 | 23/25 | 24/25 |

All 25 repeated replies in the optimized run exactly matched their first-pass answers and citations. A cache hit skipped retrieval and generation. Its mean complete HTTP response took 0.69 ms.

### Engineering targets

| First-sweep target | Before | After |
| --- | ---: | ---: |
| Visible answer text under 1.5 seconds | 13/25 | 24/25 |
| Retrieval under 500 ms | 25/25 | 25/25 |
| Factual lookup complete within 4 seconds | 10/13 | 13/13 |
| Calculation or tree decision complete within 8 seconds | 7/7 | 7/7 |

| Question group | Average complete response before | Average complete response after |
| --- | ---: | ---: |
| 13 factual questions | 3.161 s | 0.589 s |
| 7 calculations or tree decisions | 0.013 s | 7.75 ms |
| 5 out-of-book questions | 1.198 s | 6.02 ms |

The groups are fixed by question content. The seven calculation and decision-tree questions can use verified Python reasoning even though they require multiple steps. The simple-factual group comprises the text and table questions and three diagram or plot lookups. The target counts treat 4 s and 8 s as upper bounds.

In the measured first sweep, median retrieval changed from 11.85 to 5.25 ms, and mean retrieval from 23.59 to 10.38 ms. The longest optimized retrievals were text-05 (69.53 ms) and text-01 (55.18 ms). Two earlier development sweeps on the revised retrieval code averaged 7.04 and 25.59 ms per first query. Those runs are listed separately in the optimized run file. The table uses the final frozen-source measurement. All 25 queries met the 500 ms target. Cases above the 1.5 s first-visible target were text-04 at 1.98 s.

## How timing and grading work

- **Complete response** starts immediately before the client sends the question and ends after it consumes the HTTP body. The persistent client uses real loopback sockets. Browser layout, PDF rendering and additional evidence-panel requests are outside this interval.
- **First visible answer text (TTFT)** ends when the client receives its first nonblank answer delta, or the final answer if the server returns it in one piece. The old endpoint delivers a complete JSON body. A spinner, response headers, a progress event or a citation by itself cannot satisfy this metric.
- **Retrieval** measures the actual `Search.find` call, including a query-cache lookup when applicable. Answer-cache hits spend zero time in retrieval. **Answer-stage time** covers the Python or model route, including response validation. It includes waiting for the model when called.
- Among the 9 model-backed requests after optimization, the provider's first content token arrived in 0.226 s on average. This token can be JSON syntax. The browser displays grounded content after a claim is checked. The old buffered provider call exposed no token arrival time. The provider's own decode timer averaged 2.203 s over 16 calls before and 0.597 s over 9 after. These model-only averages describe different subsets, since more questions bypass the model.
- Prompt size counts the actual message content characters sent to the model across all calls. It includes instructions, passages and questions. All means use wall-clock durations, and p95 uses nearest rank. Each sweep is one observation per question.
- Both applications use the same 25 questions and grading function. The run files contain their SHA-256 hashes, each raw answer and citation, failure reasons, provider calls and individual timings. The same known set informed development. These measurements do not estimate accuracy on unseen questions.

## Answer and citation review

The optimized leakage answer names feature averages computed before splitting and explicitly says to fit scaling on the training portion only. That fixed the original case’s missed reference criterion. On the first sweep the optimized service returned the expected source for all 20 answerable questions and an empty source list for all five unavailable facts. The page 31 Laplace-smoothing answer explains the pseudo-count and its effect on zero probabilities. It now cites the detailed passage directly, dropping a second citation to the page 32 summary. The automated check's wording window still misses the explanation.

Two additional model-backed arithmetic spot checks, outside the timed 25 cases, also retained working and citations. The dot product of [2, 3] and [4, 5] returned 23 using section 2.1, page 10. A target of 8 and prediction of 5 gave a residual of 3, citing section 3.2 on pages 15 and 16.

Page 33 distinguishes equality at 0.45 from a value above the cutoff. The answers rejected 0.5 and approved 0.45. The table and all five calculation answers retained the requested units or source labels. Figures and tables may now show the full relevant row or a longer figure description, adding nearby source context to a short factual answer.

3 of the 9 model-backed first-pass cases displayed multiple pieces before completion. Single-fact questions often fit in one checked piece. The score includes their actual first-content time.

## Reproduce locally

Use the setup in [README.md](README.md) to build the index, set up Python 3.13, and start the same model service. Keep your model endpoint and settings constant across both runs. The commands below use the repository root as the optimized checkout and create a disposable copy of the baseline commit.

```sh
baseline_dir="$(mktemp -d)"
git archive d826361 | tar -xf - -C "$baseline_dir"
ln -s "$PWD/build" "$baseline_dir/build"
if [ -f .env ]; then ln -s "$PWD/.env" "$baseline_dir/.env"; fi

python -m tests.performance --app-dir "$baseline_dir" --mode buffered \
  --revision d826361 --output build/performance-before.json
python -m tests.performance --app-dir "$PWD" --mode stream \
  --revision optimized --output build/performance-after.json
```

Each run launches its own temporary loopback API server. The baseline was the original commit `d826361`. Both runs used Apple Silicon, 8 GB of memory, llama.cpp build 13045, temperature 0, a 6,144-token context and a single inference slot. Other benchmark traffic was held off the model. The provider was already running and its internal prompt cache, OS caches and machine load were not reset. Times can vary with question order and hardware. First-sweep numbers describe new application queries on a ready service. They exclude model startup, ingestion and initial indexing.

[Original raw run](tests/runs/performance-before.json) · [Optimized raw run](tests/runs/performance-after.json) · [Frozen question set](tests/questions.py)
