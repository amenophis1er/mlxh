"""What mlxh says about mlx-vlm's prompt-cache pool (no MLX needed)."""
import sys
from types import SimpleNamespace as NS

from mlxh import cli
from mlxh.loader import VLMRunner

GB = 2**30


class Pool:
    """mlx-vlm's APCManager, as far as mlxh reads it."""

    def __init__(self):
        self.refused = 0

    def stats_snapshot(self):
        return {"resident_bytes": 3 * GB, "memory_max_bytes": 5 * GB, "lookups_hit": 7,
                "lookups_miss": 2, "matched_tokens": 9000, "memory_skips": self.refused}


def runner(monkeypatch, refuses=0, fails=False):
    vlm = VLMRunner(NS(), None, None)
    vlm.apc = Pool()

    def stream_generate(model, processor, prompt, **kwargs):
        assert kwargs["apc_manager"] is vlm.apc
        vlm.apc.refused += refuses
        yield NS(text="a")
        if fails:
            raise RuntimeError("stopped")
        yield NS(text="b")

    monkeypatch.setitem(sys.modules, "mlx_vlm", NS(stream_generate=stream_generate))
    return vlm


def test_a_runner_without_the_pool_has_nothing_to_say(monkeypatch, capsys):
    vlm = runner(monkeypatch)
    vlm.apc = None
    monkeypatch.setitem(sys.modules, "mlx_vlm", NS(stream_generate=lambda *a, **k: iter([NS(text="a")])))
    assert vlm.cache_stats() is None
    assert [r.text for r in vlm.stream("hi")] == ["a"]
    assert capsys.readouterr().out == ""


def test_the_pool_is_reported_like_the_text_cache(monkeypatch):
    assert runner(monkeypatch).cache_stats() == {
        "bytes": 3 * GB, "max_bytes": 5 * GB, "hits": 7, "misses": 2,
        "cached_tokens_total": 9000, "refused": 0}


def test_a_request_the_pool_served_logs_nothing(monkeypatch, capsys):
    assert [r.text for r in runner(monkeypatch).stream("hi")] == ["a", "b"]
    assert capsys.readouterr().out == ""


def test_a_cache_refused_for_want_of_memory_is_logged(monkeypatch, capsys):
    vlm = runner(monkeypatch, refuses=2)
    assert [r.text for r in vlm.stream("hi")] == ["a", "b"]
    out = capsys.readouterr().out
    assert out.startswith("[apc] prompt cache not kept or not restored (2x in this request)")
    assert "pool 3.0 of 5.0 GB" in out


def test_only_this_requests_refusals_are_counted(monkeypatch, capsys):
    vlm = runner(monkeypatch, refuses=1)
    list(vlm.stream("one"))
    list(vlm.stream("two"))
    assert capsys.readouterr().out.count("(1x in this request)") == 2
    assert vlm.cache_stats()["refused"] == 2


def test_a_refusal_is_logged_when_the_request_fails_or_is_dropped(monkeypatch, capsys):
    failing = runner(monkeypatch, refuses=1, fails=True)
    try:
        list(failing.stream("hi"))
    except RuntimeError:
        pass
    assert "(1x in this request)" in capsys.readouterr().out

    dropped = runner(monkeypatch, refuses=1).stream("hi")
    next(dropped)
    dropped.close()
    assert "(1x in this request)" in capsys.readouterr().out


def test_status_shows_both_kinds_of_cache():
    text = {"entries": 3, "bytes": 2 * GB, "max_bytes": 10 * GB, "hits": 4}
    pool = {"bytes": 3 * GB, "max_bytes": 5 * GB, "hits": 7, "refused": 0}
    assert cli._format_prompt_cache(None) == "—"
    assert cli._format_prompt_cache(text) == f"3 seq {cli._format_gb(2 * GB)} (4 hits)"
    assert cli._format_prompt_cache(pool) == f"{cli._format_gb(3 * GB)} (7 hits)"
    assert cli._format_prompt_cache({**pool, "refused": 2}) == f"{cli._format_gb(3 * GB)} (7 hits, 2 refused)"
