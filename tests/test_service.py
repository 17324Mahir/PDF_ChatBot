"""Shared streaming, replay, and cancellation across simultaneous callers."""
import asyncio
from contextlib import aclosing
from unittest import IsolatedAsyncioTestCase
from unittest.mock import Mock, patch

from app.answer import ModelUnavailable
from app.service import AnswerService


async def collect(events):
    return [event async for event in events]


class ServiceTests(IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.index = Mock()
        self.service = AnswerService(self.index, Mock(), capacity=1)
        self.addAsyncCleanup(self.service.close)

    async def test_shared_generation_and_bounded_answer_cache(self):
        gate = asyncio.Event()

        async def provider(question, chunks, client):
            yield {"event": "delta", "text": question}
            await gate.wait()
            yield {"event": "done", "answer": question, "sources": []}

        with patch("app.service.stream_answer", provider):
            async with aclosing(self.service.events("One")) as first:
                self.assertEqual("One", (await anext(first))["text"])
                async with aclosing(self.service.events("One")) as second:
                    self.assertEqual("One", (await anext(second))["text"])
                    gate.set()
                    self.assertEqual((await anext(first))["answer"], (await anext(second))["answer"])
            self.assertTrue((await collect(self.service.events("One")))[0]["timing"]["cached"])
            self.index.find.assert_called_once_with("One")
            await collect(self.service.events("Two"))
            again = await collect(self.service.events("One"))
            self.assertFalse(again[-1]["timing"]["cached"])
            self.assertEqual(3, self.index.find.call_count)

    async def test_partial_failed_stream_is_never_reused(self):
        async def interrupted(question, chunks, client):
            yield {"event": "delta", "text": "A cited sentence."}
            raise ModelUnavailable("upstream disconnected")

        with patch("app.service.stream_answer", interrupted):
            for _ in range(2):
                async with aclosing(self.service.events("same question")) as events:
                    self.assertEqual("delta", (await anext(events))["event"])
                    with self.assertRaises(ModelUnavailable):
                        await anext(events)
        self.assertEqual(2, self.index.find.call_count)
        self.assertFalse(self.service.completed)

    async def test_last_disconnect_cancels_upstream(self):
        closed = asyncio.Event()

        async def waiting(question, chunks, client):
            try:
                yield {"event": "delta", "text": "First sentence."}
                await asyncio.Event().wait()
            finally:
                closed.set()

        with patch("app.service.stream_answer", waiting):
            async with aclosing(self.service.events("Q")) as first:
                await anext(first)
                async with aclosing(self.service.events("Q")) as second:
                    await anext(second)
                self.assertFalse(closed.is_set())
            await asyncio.wait_for(closed.wait(), timeout=1)
        self.assertFalse(self.service.completed)
