# AI use and authorship

I’m Mahir. I used GPT and Codex to implement the PDF chatbot. They wrote most of the code and tests. My role was to set the priorities and ask for these changes.

1. **Plan the project first.** I asked for the repository structure before coding began and requested the bonus features alongside the core chatbot.
2. **Speed up retrieval.** I asked to reuse the document embeddings, metadata and frequently retrieved passages so the chatbot could answer without processing the same PDF again.
3. **Stream answers with evidence.** I asked to change the original interface because it made me wait for the entire response. I wanted each part to appear as soon as its supporting passage was checked, with the page citation beside it.
4. **Match the work to the question.** I wanted a definition such as “What is overfitting?” to take a short path. A question comparing two house prices should use the book’s formula and show both calculations. I asked to send only the passages each question needed.
5. **Reduce API overhead.** I asked to avoid duplicate model calls and improve asynchronous processing. I wanted to measure those improvements before considering a faster model.
6. **Preserve answer quality.** I asked to keep the evidence viewer, correct table lookups and calculations, and an explicit “I don’t know” when the book has no answer. One earlier mistake showed why this mattered. The chatbot rejected a loan at a debt ratio of exactly 0.45 despite citing the right figure. Codex caught the error by tracing the branches on PDF page 33.
7. **Measure the result.** I asked for a before-and-after comparison of average response time, time to first visible answer text, retrieval time, generation time and accuracy on the same 25 questions.
