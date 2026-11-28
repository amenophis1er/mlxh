"""A stream that has nothing to send stays audible, and stops when nobody listens."""

import json
import queue
from types import SimpleNamespace as NS

import pytest
from fastapi.testclient import TestClient

from mlxh import serve_app
from mlxh.engine import GenerationRequest, GenerationTerminal, InferenceEngine
from mlxh.serve_app import QUIET, SETTINGS, _Pulse
from mlxh.toolcalls import HERMES

client = TestClient(serve_app.app)
HI = [{"role": "user", "content": "hi"}]
TOOLS = [{"type": "function", "function": {"name": "write"}}]
CALL = ("<tool_call>\n", '{"name": "write", ', '"arguments": {"text": "', "a long ", "file", '"}}')
ROUTES = [
    ("/v1/chat/completions", {"messages": HI, "tools": TOOLS}, ": ping"),
    ("/v1/responses", {"input": "hi"}, ": ping"),
    ("/v1/messages", {"messages": HI, "max_tokens": 9}, "event: ping"),
]


@pytest.fixture
def writing_a_file(monkeypatch):
    """A model whose whole answer is one tool call, every chunk already waiting."""
    def submit(*_a):
        out = queue.Queue()
        for i, text in enumerate(CALL):
            out.put(NS(text=text, prompt_tokens=4, generation_tokens=i + 1,
                       finish_reason="stop" if i == len(CALL) - 1 else None))
        out.put(GenerationTerminal("stop", "completed", 4, len(CALL), 1.0, 1.0))
        out.put(None)
        return out
    monkeypatch.setattr(serve_app, "submit", submit)
    monkeypatch.setattr(serve_app, "engine", NS(runner=NS(tool_format=HERMES)))


def arguments(route, text):
    events = [json.loads(line[6:]) for line in text.splitlines() if line.startswith("data: {")]
    if route == "/v1/chat/completions":
        calls = [c for e in events for c in e["choices"][0]["delta"].get("tool_calls") or []]
        return [json.loads(c["function"]["arguments"]) for c in calls]
    if route == "/v1/responses":
        return [json.loads(e["item"]["arguments"]) for e in events
                if e["type"] == "response.output_item.done" and e["item"]["type"] == "function_call"]
    return [json.loads(e["delta"]["partial_json"]) for e in events
            if e["type"] == "content_block_delta" and e["delta"]["type"] == "input_json_delta"]


@pytest.mark.parametrize("route,body,ping", ROUTES)
def test_a_tool_call_being_written_keeps_the_stream_audible(
        writing_a_file, monkeypatch, route, body, ping):
    monkeypatch.setattr(_Pulse, "every", 0)  # every chunk arrives "too late"
    text = client.post(route, json={**body, "stream": True}).text
    assert text.count(ping) >= len(CALL)
    assert arguments(route, text) == [{"text": "a long file"}]


@pytest.mark.parametrize("route,body,ping", ROUTES)
def test_a_stream_that_is_not_silent_sends_no_keep_alive(writing_a_file, route, body, ping):
    text = client.post(route, json={**body, "stream": True}).text
    assert ping not in text
    assert arguments(route, text) == [{"text": "a long file"}]


class Arriving(queue.Queue):
    """A queue whose items take time to arrive, on a clock the test owns."""

    def __init__(self, clock, items):
        super().__init__()
        self.clock = clock
        for item in items:
            self.put(item)

    def get(self, timeout=None):
        seconds, item = super().get(block=False)
        self.clock[0] += seconds
        return item


def heard(pulse):
    """What reaches the client when "hold" chunks are buffered and "say" ones sent."""
    def events():
        for item in pulse.items():
            if item is QUIET:
                yield "ping"
            elif item == "say":
                yield item
    return list(pulse.watch(events()))


def test_a_keep_alive_goes_out_once_nothing_was_sent_for_a_while(monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(serve_app.time, "monotonic", lambda: clock[0])
    arriving = Arriving(clock, [(10, "hold"), (10, "hold"), (10, "hold"), (10, "say"),
                                (10, "hold"), (10, "hold"), (10, None)])
    # at 20 s nothing was sent for 20 s; at 40 s for 20 s again; "say" resets
    # the count, so the next one is due at 60 s; the end at 70 s needs none
    assert heard(_Pulse(arriving)) == ["ping", "ping", "say", "ping"]


def test_an_empty_queue_is_reported_as_quiet():
    class Idle(queue.Queue):
        waits = []

        def get(self, timeout=None):
            self.waits.append(timeout)
            if len(self.waits) < 3:
                raise queue.Empty
            return None

    assert heard(_Pulse(Idle())) == ["ping", "ping"]
    assert Idle.waits == [_Pulse.every] * 3


def watched(events):
    chunks, left = queue.Queue(), []
    chunks.abandon = lambda: left.append(True)
    return _Pulse(chunks).watch(events), left


def test_a_client_that_leaves_early_stops_the_generation():
    stream, left = watched(iter(["one", "two"]))
    assert next(stream) == "one"
    stream.close()
    assert left == [True]


def test_a_stream_that_breaks_stops_the_generation():
    def broken():
        yield "one"
        raise RuntimeError("boom")

    stream, left = watched(broken())
    with pytest.raises(RuntimeError):
        list(stream)
    assert left == [True]


def test_a_stream_read_to_its_end_abandons_nothing():
    stream, left = watched(iter(["one", "two"]))
    assert list(stream) == ["one", "two"] and left == []


def test_a_plain_queue_can_be_watched():
    stream = _Pulse(queue.Queue()).watch(iter(["one"]))
    next(stream)
    stream.close()


@pytest.mark.parametrize("source", ["openai", "anthropic", "responses"])
def test_abandoning_a_public_request_cancels_that_job_only(monkeypatch, source):
    engine = InferenceEngine("/unused", "model", dict(SETTINGS))
    engine.ready.set()
    monkeypatch.setattr(serve_app, "engine", engine)
    other = engine.submit(GenerationRequest([], source))
    chunks = serve_app.submit({"messages": HI}, source)
    job = next(j for j in engine._requests.values() if j.out is chunks)
    assert not job.cancelled.is_set()
    chunks.abandon()
    assert job.cancelled.is_set() and not other.cancelled.is_set()
