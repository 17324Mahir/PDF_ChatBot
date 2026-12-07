"""Share one answer computation across HTTP clients and retain validated results."""
import asyncio
from collections import OrderedDict
from contextlib import aclosing
from time import perf_counter

from starlette.concurrency import run_in_threadpool

from .answer import ModelUnavailable, stream_answer


class Flight:
    """Active readers can join after the first delta without missing its prefix."""
    def __init__(self):
        self.events = []
        self.changed = asyncio.Event()
        self.readers = 0
        self.finished = False
        self.error = None
        self.task = None

    def notify(self):
        previous = self.changed
        self.changed = asyncio.Event()
        previous.set()

    async def read(self):
        offset = 0
        while True:
            while offset < len(self.events):
                event = self.events[offset]
                offset += 1
                yield event
            if self.finished:
                if self.error:
                    raise self.error
                return
            await self.changed.wait()


class AnswerService:
    def __init__(self, book, client, capacity=256):
        self.book = book
        self.client = client
        self.capacity = capacity
        self.completed = OrderedDict()
        self.active = {}
        self.tasks = set()

    async def _produce(self, question, flight):
        try:
            started = perf_counter()
            chunks = await run_in_threadpool(self.book.find, question)
            retrieved = perf_counter()
            async with aclosing(stream_answer(question, chunks, self.client)) as events:
                async for event in events:
                    if event["event"] == "done":
                        result = {"answer": event["answer"], "sources": event["sources"]}
                        timing = {"retrieval_ms": (retrieved - started) * 1000,
                                  "generation_ms": (perf_counter() - retrieved) * 1000,
                                  "cached": False}
                        if self.capacity:
                            self.completed[question] = result
                            if len(self.completed) > self.capacity:
                                self.completed.popitem(last=False)
                        flight.events.append({"event": "done", **result, "timing": timing})
                        return
                    flight.events.append(event)
                    flight.notify()
            raise ModelUnavailable("The answer stream ended before completion.")
        except Exception as exc:
            flight.error = exc
        finally:
            flight.finished = True
            if self.active.get(question) is flight:
                del self.active[question]
            flight.notify()

    async def events(self, question):
        cached = self.completed.get(question)
        if cached is not None:
            self.completed.move_to_end(question)
            yield {"event": "done", **cached,
                   "timing": {"retrieval_ms": 0.0, "generation_ms": 0.0, "cached": True}}
            return
        flight = self.active.get(question)
        if flight is None:
            self.active[question] = flight = Flight()
            flight.task = asyncio.create_task(self._produce(question, flight))
            self.tasks.add(flight.task)
            flight.task.add_done_callback(self.tasks.discard)
        flight.readers += 1
        try:
            async for event in flight.read():
                yield event
        finally:
            flight.readers -= 1
            if not flight.readers and not flight.finished:
                if self.active.get(question) is flight:
                    del self.active[question]
                flight.task.cancel()

    async def close(self):
        tasks = tuple(self.tasks)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
