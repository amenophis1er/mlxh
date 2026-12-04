"""What mlxh says about mlx-vlm's prompt-cache pool (no MLX needed)."""
import sys
from types import SimpleNamespace as NS

import pytest

from mlxh import cli
from mlxh.loader import VLMRunner

GB = 2**30


class Pool:
    """mlx-vlm's APCManager, as far as mlxh reads it."""

    def __init__(self):
        self.refused = self.dropped = self.reads = 0

    def stats_snapshot(self):
        self.reads += 1
        return {"resident_bytes": 3 * GB, "memory_max_bytes": 5 * GB, "lookups_hit": 7,
                "lookups_miss": 2, "matched_tokens": 9000, "memory_skips": self.refused,
                "memory_evictions": self.dropped}


def runner(monkeypatch, refuses=0, fails=False, drops=0, reuses=0):
    vlm = VLMRunner(NS(), None, None)
    monkeypatch.setitem(sys.modules, "mlx_vlm.apc", NS(APCManager=lambda **_kw: Pool()))
    vlm.enable_cache()
    vlm.asked = []

    def stream_generate(model, processor, prompt, **kwargs):
        assert kwargs.pop("apc_manager") is vlm.apc
        vlm.asked.append(kwargs)
        vlm.apc.refused += refuses
        vlm.apc.dropped += drops
        yield NS(text="a", cached_tokens=reuses)
        if fails:
            raise RuntimeError("stopped")
        yield NS(text="b", cached_tokens=reuses)

    monkeypatch.setitem(sys.modules, "mlx_vlm", NS(stream_generate=stream_generate))
    return vlm


def test_a_runner_without_the_pool_has_nothing_to_say(monkeypatch, capsys):
    vlm = VLMRunner(NS(), None, None)
    monkeypatch.setitem(sys.modules, "mlx_vlm", NS(stream_generate=lambda *a, **k: iter([NS(text="a")])))
    assert vlm.cache_stats() is None
    assert [r.text for r in vlm.stream("hi")] == ["a"]
    assert capsys.readouterr().out == ""


def test_the_pool_is_reported_like_the_text_cache(monkeypatch):
    assert runner(monkeypatch).cache_stats() == {
        "bytes": 3 * GB, "max_bytes": 5 * GB, "hits": 7,
        "cached_tokens_total": 9000, "refused": 0, "dropped": 0}


def test_status_never_asks_the_pool_itself(monkeypatch):
    # the pool's lock is held while a request copies a cache; status is polled every second
    vlm = runner(monkeypatch)
    reads = vlm.apc.reads
    for _ in range(3):
        assert vlm.cache_stats()["hits"] == 7
    assert vlm.apc.reads == reads


def test_status_follows_each_request(monkeypatch, capsys):
    vlm = runner(monkeypatch, refuses=1)
    assert vlm.cache_stats()["refused"] == 0
    list(vlm.stream("hi"))
    assert vlm.cache_stats()["refused"] == 1


def test_a_request_the_pool_served_logs_nothing(monkeypatch, capsys):
    assert [r.text for r in runner(monkeypatch).stream("hi")] == ["a", "b"]
    assert capsys.readouterr().out == ""


def test_a_cache_refused_for_want_of_memory_is_logged(monkeypatch, capsys):
    vlm = runner(monkeypatch, refuses=2)
    assert [r.text for r in vlm.stream("hi")] == ["a", "b"]
    assert capsys.readouterr().out == (
        "[apc] prompt cache short of memory in this request: 2 not kept or not restored, "
        "0 dropped (pool 3.0 of 5.0 GB)\n")


def test_a_cache_dropped_before_a_request_that_reused_nothing_is_logged(monkeypatch, capsys):
    # what mlx-vlm 0.7.1 did at the start of every request, and counts apart
    list(runner(monkeypatch, drops=2).stream("hi"))
    assert "0 not kept or not restored, 2 dropped" in capsys.readouterr().out


def test_making_room_in_a_request_that_reused_its_cache_is_not_news(monkeypatch, capsys):
    vlm = runner(monkeypatch, drops=2, reuses=900)
    list(vlm.stream("hi"))
    assert capsys.readouterr().out == ""
    assert vlm.cache_stats()["dropped"] == 2


def test_the_real_pool_has_what_is_read_from_it():
    apc = pytest.importorskip("mlx_vlm.apc")
    vlm = VLMRunner(NS(), None, None)
    vlm.enable_cache(num_blocks=8, block_size=16)
    assert isinstance(vlm.apc, apc.APCManager)
    assert vlm.cache_stats() == {"bytes": 0, "max_bytes": vlm.apc.memory_max_bytes, "hits": 0,
                                 "cached_tokens_total": 0, "refused": 0, "dropped": 0}


def test_only_this_requests_refusals_are_counted(monkeypatch, capsys):
    vlm = runner(monkeypatch, refuses=1)
    list(vlm.stream("one"))
    list(vlm.stream("two"))
    assert capsys.readouterr().out.count(": 1 not kept or not restored") == 2
    assert vlm.cache_stats()["refused"] == 2


def test_a_refusal_is_logged_when_the_request_fails_or_is_dropped(monkeypatch, capsys):
    failing = runner(monkeypatch, refuses=1, fails=True)
    with pytest.raises(RuntimeError, match="stopped"):
        list(failing.stream("hi", deadline=1e12))
    assert ": 1 not kept or not restored" in capsys.readouterr().out
    assert failing._deadline is None  # the deadline guards this request only

    dropped = runner(monkeypatch, refuses=1).stream("hi")
    next(dropped)
    dropped.close()
    assert ": 1 not kept or not restored" in capsys.readouterr().out


def test_statistics_that_fail_do_not_hide_what_the_request_did(monkeypatch, capsys):
    vlm = runner(monkeypatch, fails=True)
    stream = vlm.stream("hi")
    assert next(stream).text == "a"

    def broken():
        raise KeyError("memory_skips")

    vlm.apc.stats_snapshot = broken
    with pytest.raises(RuntimeError, match="stopped"):
        next(stream)
    assert "[apc] pool statistics unavailable" in capsys.readouterr().out

    quiet = runner(monkeypatch)
    stream = quiet.stream("hi")
    next(stream)
    quiet.apc.stats_snapshot = broken
    stream.close()  # a client that went away: closing must not raise


def test_a_request_that_sets_no_sampling_is_greedy(monkeypatch):
    # left out, mlx-vlm 0.8 would take them from the model's generation_config.json
    vlm = runner(monkeypatch)
    list(vlm.stream("hi"))
    list(vlm.stream("hi", temperature=0.7))
    list(vlm.stream("hi", top_p=0.9))
    list(vlm.stream("hi", temperature=0.0, top_p=0.5))
    assert [(k["temperature"], k["top_p"], k["top_k"]) for k in vlm.asked] == [
        (0.0, 1.0, 0), (0.7, 1.0, 0), (0.0, 0.9, 0), (0.0, 0.5, 0)]


@pytest.mark.parametrize("thinking,sent", [(None, False), (False, False), (True, True)])
def test_thinking_is_off_unless_asked(monkeypatch, thinking, sent):
    # left out, mlx-vlm 0.8 leaves it to the template, and these models then reason
    seen = {}

    def apply_chat_template(processor, config, messages, num_images=0, **kwargs):
        seen.update(kwargs, num_images=num_images)
        return "prompt"

    monkeypatch.setitem(sys.modules, "mlx_vlm.prompt_utils", NS(apply_chat_template=apply_chat_template))
    vlm = VLMRunner(NS(), None, None)
    assert vlm.template([{"role": "user", "content": "hi"}], thinking=thinking) == "prompt"
    assert seen == {"enable_thinking": sent, "num_images": 0}
    vlm.template([{"role": "user", "content": "hi"}], tools=[{"name": "t"}], thinking=thinking)
    assert seen["tools"] == [{"name": "t"}] and seen["enable_thinking"] is sent


def test_status_shows_both_kinds_of_cache():
    text = {"entries": 3, "bytes": 2 * GB, "max_bytes": 10 * GB, "hits": 4}
    pool = {"bytes": 3 * GB, "max_bytes": 5 * GB, "hits": 7, "refused": 0}
    assert cli._format_prompt_cache(None) == "—"
    assert cli._format_prompt_cache(text) == f"3 seq {cli._format_gb(2 * GB)} (4 hits)"
    assert cli._format_prompt_cache(pool) == f"{cli._format_gb(3 * GB)} (7 hits)"
    assert cli._format_prompt_cache({**pool, "refused": 2}) == f"{cli._format_gb(3 * GB)} (7 hits, 2 refused)"
