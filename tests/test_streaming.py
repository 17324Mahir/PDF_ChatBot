"""Exercise actual provider SSE framing without requiring an inference server."""
import asyncio
import json
import unittest

import httpx

from app.answer import ModelUnavailable, stream_answer, verified_claim

DROPOUT = {"type": "text", "label": "", "page": 37, "pdf_page": 41, "section": "8.4 Training Networks Well",
           "text": "Dropout randomly disables units during training. All units are used at prediction time."}
QUESTION = "Describe dropout during training and prediction."


def wire(content):
    packet = {"choices": [{"delta": {"content": content}}]}
    return ("data: " + json.dumps(packet) + "\n\n").encode()


class Upstream(httpx.AsyncByteStream):
    def __init__(self, parts, gate=None):
        self.parts = parts
        self.gate = gate
        self.closed = False

    async def __aiter__(self):
        for i, part in enumerate(self.parts):
            if i == 1 and self.gate:
                await self.gate.wait()
            yield part

    async def aclose(self):
        self.closed = True


def client_for(stream):
    return httpx.AsyncClient(transport=httpx.MockTransport(lambda request: httpx.Response(200, stream=stream)))


class ProviderStreaming(unittest.IsolatedAsyncioTestCase):
    async def test_verified_claim_arrives_while_provider_generates_next(self):
        gate = asyncio.Event()
        upstream = Upstream([
            wire('{"claims":[{"refs":[1],"text":"Dropout randomly disables units during training."}'),
            wire(',{"refs":[1],"text":"All units are used at prediction time."}]}'),
            b"data: [DONE]\n\n",
        ], gate)
        async with client_for(upstream) as client:
            events = stream_answer(QUESTION, [DROPOUT], client)
            first = await asyncio.wait_for(anext(events), 2)
            self.assertEqual("delta", first["event"])
            self.assertEqual(37, first["sources"][0]["page"])
            self.assertEqual(41, first["sources"][0]["pdf_page"])
            self.assertFalse(upstream.closed)
            gate.set()
            rest = [event async for event in events]
        self.assertEqual(["delta", "done"], [e["event"] for e in rest])
        self.assertEqual(first["text"] + rest[0]["text"], rest[1]["answer"])
        self.assertEqual(first["sources"], rest[1]["sources"])
        self.assertTrue(upstream.closed)

    async def test_truncated_or_malformed_response_has_no_completed_answer(self):
        for parts in ([wire('{"claims":[')], [wire('{"claims":[oops}'), b'data: [DONE]\n\n']):
            with self.subTest(parts=parts):
                async with client_for(Upstream(parts)) as client:
                    with self.assertRaises(ModelUnavailable):
                        await anext(stream_answer(QUESTION, [DROPOUT], client))

    async def test_disconnect_during_partial_answer_releases_provider(self):
        gate = asyncio.Event()
        upstream = Upstream([
            wire('{"claims":[{"refs":[1],"text":"All units are used at prediction time."}'),
            wire(']}'), b'data: [DONE]\n\n',
        ], gate)
        async with client_for(upstream) as client:
            events = stream_answer(QUESTION, [DROPOUT], client)
            self.assertEqual("delta", (await anext(events))["event"])
            await events.aclose()
            self.assertTrue(upstream.closed)

    async def test_broken_provider_after_first_claim_has_no_done(self):
        parts = [wire('{"claims":[{"refs":[1],"text":"All units are used at prediction time."}')]
        async with client_for(Upstream(parts)) as client:
            events = stream_answer(QUESTION, [DROPOUT], client)
            self.assertEqual("delta", (await anext(events))["event"])
            with self.assertRaises(ModelUnavailable):
                await anext(events)

    async def test_unsupported_refs_and_missing_fact_abstain(self):
        parts = [wire('{"claims":[{"refs":[40],"text":"Unverified."}]}'), b'data: [DONE]\n\n']
        async with client_for(Upstream(parts)) as client:
            events = [e async for e in stream_answer(QUESTION, [DROPOUT], client)]
        self.assertIn("don't know", events[-1]["answer"])
        self.assertEqual([], events[-1]["sources"])
        self.assertNotIn("Unverified", str(events))

    async def test_procedural_answer_keeps_example_and_remedy(self):
        chunks = [{**DROPOUT, "text": "Ignoring missing values can bias a survey."},
                  {**DROPOUT, "text": "For a survey with missing values, report the response rate."}]
        parts = [wire('{"claims":[{"ref":1},'), wire('{"ref":"2"}]}'), b'data: [DONE]\n\n']
        async with client_for(Upstream(parts)) as client:
            events = [e async for e in stream_answer("Why is ignoring missing survey values a mistake?",
                                                     chunks, client)]
        self.assertEqual([chunks[0]["text"], " " + chunks[1]["text"]], [e["text"] for e in events[:-1]])
        self.assertEqual(1, len(events[-1]["sources"]))

    async def test_json_only_backend_is_remembered_per_client(self):
        modes = []
        content = '{"claims":[{"refs":[1],"text":"All units are used at prediction time."}]}'

        def respond(request):
            modes.append(json.loads(request.content)["stream"])
            return httpx.Response(200, json={"choices": [{"message": {"content": content}, "finish_reason": "stop"}]})

        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            for _ in range(2):
                events = [e async for e in stream_answer(QUESTION, [DROPOUT], client)]
                self.assertEqual("All units are used at prediction time.", events[-1]["answer"])
        self.assertEqual([True, False], modes)

    async def test_only_explicit_unsupported_streaming_retries(self):
        for status, message, expected in [(400, "This model does not support streaming.", [True, False, False]),
                                          (400, "Invalid model name.", [True]), (503, "temporarily down", [True])]:
            with self.subTest(message=message):
                modes = []

                def respond(request):
                    mode = json.loads(request.content)["stream"]
                    modes.append(mode)
                    if mode:
                        return httpx.Response(status, json={"error": {"message": message}})
                    return httpx.Response(200, json={"choices": [{"message": {"content": '{"claims":[]}'}}]})

                async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
                    if len(expected) > 1:
                        for _ in range(2):
                            events = [e async for e in stream_answer(QUESTION, [DROPOUT], client)]
                            self.assertEqual([], events[-1]["sources"])
                    else:
                        with self.assertRaises(ModelUnavailable):
                            await anext(stream_answer(QUESTION, [DROPOUT], client))
                self.assertEqual(expected, modes)

    async def test_buffered_incomplete_reply_never_exposes_partial_text(self):
        for content, reason in [('{"claims":[{"refs":[1],"text":"All units are used at prediction time."}', "stop"),
                                ('{"claims":[]}', "length")]:
            with self.subTest(reason=reason):
                result = {"choices": [{"message": {"content": content}, "finish_reason": reason}]}
                transport = httpx.MockTransport(lambda req: httpx.Response(200, json=result))
                async with httpx.AsyncClient(transport=transport) as client:
                    with self.assertRaises(ModelUnavailable):
                        await anext(stream_answer(QUESTION, [DROPOUT], client))

    def test_wrong_claim_with_real_source_is_never_emitted(self):
        refs = {1: (DROPOUT["text"], DROPOUT)}
        for claim in ("Dropout encrypts all training data.", "Seven units are used at prediction time.",
                      "123 units are used at prediction time.", "The moon is made of cheese."):
            with self.subTest(claim=claim):
                result = verified_claim({"refs": [1], "text": claim}, refs, QUESTION)
                self.assertTrue(result is None or result["answer"] == DROPOUT["text"])


if __name__ == "__main__":
    unittest.main()
