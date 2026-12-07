# AI use and authorship

This is a working record for Mahir to review before submission.

## Tools and contributions

Mahir supplied the two PDFs, asked for the repository structure before implementation, requested bonus work, provided the private repository and asked how to verify the result himself. Codex read the brief and book, designed the implementation, wrote the application and tests, drafted the documentation, and ran the evaluation. Codex also prepared the demo walkthrough and its synthetic narration. The code, evaluation, figure descriptions and prose in this version are predominantly AI-written. Mahir has not claimed authorship of those implementation changes.

The running chatbot uses all-MiniLM-L6-v2 to embed text and Qwen2.5-3B-Instruct to answer from retrieved excerpts during the recorded tests. Codex inspected the rendered figures and supplied searchable descriptions. Python handles the verified table filters, loan decisions and arithmetic.

## An AI mistake and how it was found

During development, the local model responded “Approve” for income above 40k and a debt ratio of 0.5 and “Reject” for the same income and a ratio of exactly 0.45. It cited the correct figure in both cases. Codex compared the live responses to the labeled arrows in Figure 7.1.1 on PDF page 33. The debt node says “above 0.45.” Equality follows the no edge to Approve, while 0.5 follows the yes edge to Reject. Codex transcribed the branches into a structured tree and reran both cases. The baseline responses and final rerun are retained in the test report.

Codex also made an extraction mistake of its own. Its initial crop of the workflow diagram clipped the right edges of two boxes. Reviewing the rendered Figure 1.5.1 against page 8 exposed the clipped boundaries. Codex widened the crop and reopened it to verify both boxes and arrows fit.

## A suggestion Mahir rejected

Mahir asked to try the working project before recording a personal design decision. He has not yet reported a suggestion he rejected or his reason. This entry is intentionally open for his own review. The mistakes above were found in AI-assisted development and are attributed accordingly.
