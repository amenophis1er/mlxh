"""TextRunner prefix cache: reuse, exact-hit step-back, bounds, and stats."""
import copy

import pytest

mlx_lm = pytest.importorskip("mlx_lm", reason="prefix cache tests need mlx-lm (Apple Silicon)")
cache_mod = pytest.importorskip("mlx_lm.models.cache")

from mlxh import loader
from mlxh.loader import TextRunner


class FakeKV:
    """Stands in for a KVCache: trimmable, tracks how many tokens it holds."""

    def __init__(self):
        self.offset = 0

    @property
    def nbytes(self):
        return self.offset * 1000

    @property
    def state(self):
        return self.offset

    def is_trimmable(self):
        return True

    def trim(self, n):
        n = min(self.offset, n)
        self.offset -= n
        return n


class FakeLinear(FakeKV):
    def is_trimmable(self):
        return False


class Model:
    """Hashable stand-in; the trie keys entries by model. A forward pass (the
    snapshot prefill) adds its tokens to every layer, as stream_generate does."""

    def __init__(self, trimmable=True):
        self.trimmable = trimmable
        self.calls = []

    def __call__(self, inputs, cache):
        self.calls.append(inputs.tolist()[0])
        for layer in cache:
            layer.offset += inputs.shape[1]


class Tokenizer:
    def decode(self, ids):
        return "".join(chr(97 + i % 26) for i in ids)


class Resp:
    def __init__(self, token, prompt_tokens, finish_reason=None):
        self.token = token
        self.text = chr(97 + token % 26)
        self.prompt_tokens = prompt_tokens
        self.prompt_tps = 100.0
        self.generation_tokens = 1
        self.finish_reason = finish_reason


def fake_stream_generate(model, tokenizer, prompt, max_tokens=1, **kwargs):
    """Append len(prompt) to each layer cache, then emit `max_tokens` tokens."""
    fake_stream_generate.calls.append(list(prompt))
    prompt_cache = kwargs.get("prompt_cache")
    assert prompt_cache is not None, "runner must always pass a cache"
    assert len(prompt) > 0, "mlx_lm raises on an empty prompt"
    for layer in prompt_cache:
        layer.offset += len(prompt)
    for i in range(max_tokens):
        for layer in prompt_cache:
            layer.offset += 1
        yield Resp(100 + i, len(prompt), "stop" if i == max_tokens - 1 else None)


@pytest.fixture
def runner(monkeypatch):
    fake_stream_generate.calls = []
    monkeypatch.setattr(mlx_lm, "stream_generate", fake_stream_generate)
    monkeypatch.setattr(
        cache_mod, "make_prompt_cache",
        lambda model: [FakeLinear() if not model.trimmable else FakeKV(), FakeKV()],
    )
    r = TextRunner(Model(), Tokenizer())
    r.enable_cache(max_bytes=10**9, max_entries=4)
    return r


def run(runner, prompt, max_tokens=2):
    return list(runner.stream(prompt, max_tokens=max_tokens))


def test_first_request_processes_whole_prompt_and_stores_it(runner):
    out = run(runner, [1, 2, 3, 4])
    assert fake_stream_generate.calls == [[1, 2, 3, 4]]
    assert [r.cached_tokens for r in out] == [0, 0]
    assert runner.cache_stats()["entries"] == 1
    assert runner.cache_stats()["misses"] == 1


def test_follow_up_turn_only_processes_new_tokens(runner):
    run(runner, [1, 2, 3, 4])                     # stored key: [1,2,3,4,100,101]
    out = run(runner, [1, 2, 3, 4, 100, 101, 5, 6])  # agent echoes the reply, adds a turn
    assert fake_stream_generate.calls[-1] == [5, 6]
    assert out[0].cached_tokens == 6
    assert out[0].prompt_tokens == 8, "usage must report the full prompt"
    stats = runner.cache_stats()
    assert stats["hits"] == 1 and stats["cached_tokens_total"] == 6


def test_exact_hit_steps_back_one_token_instead_of_empty_prompt(runner):
    run(runner, [1, 2, 3, 4])
    run(runner, [1, 2, 3, 4, 100, 101])  # identical to a stored key
    assert fake_stream_generate.calls[-1] == [101]


def test_shorter_prompt_trims_a_longer_cached_entry(runner):
    run(runner, [1, 2, 3, 4, 5, 6, 7, 8])
    run(runner, [1, 2, 3, 4, 9])  # shares a 4-token prefix with the stored entry
    assert fake_stream_generate.calls[-1] == [9]


def test_one_token_prompt_against_longer_entry_is_a_plain_miss(runner):
    run(runner, [1, 2, 3, 4])
    out = run(runner, [1])  # nothing can stay cached: discard the copy
    assert fake_stream_generate.calls[-1] == [1]
    assert out[0].cached_tokens == 0
    assert runner.cache_stats()["misses"] == 2


@pytest.fixture
def linear(monkeypatch):
    """A runner whose cache cannot be trimmed (Inkling, Qwen 3.5 hybrids)."""
    fake_stream_generate.calls = []
    monkeypatch.setattr(mlx_lm, "stream_generate", fake_stream_generate)
    monkeypatch.setattr(cache_mod, "make_prompt_cache",
                        lambda model: [FakeLinear(), FakeKV()])
    r = TextRunner(Model(trimmable=False), Tokenizer())
    r.enable_cache(max_bytes=10**9)
    return r


def stored_keys(runner):
    return sorted(tokens for queue in runner.prompt_cache._lru._lrus.values()
                  for _, tokens in queue)


def test_non_trimmable_cache_keeps_a_snapshot_at_the_end_of_the_prompt(linear):
    run(linear, [1, 2, 3, 4])
    # The model prefilled all but the last token, mlx-lm processed that one.
    assert linear.model.calls == [[1, 2, 3]]
    assert fake_stream_generate.calls == [[4]]
    assert stored_keys(linear) == [[1, 2, 3], [1, 2, 3, 4, 100, 101]]


def test_non_trimmable_next_turn_reuses_the_prompt_when_the_reply_is_rerendered(linear):
    run(linear, [1, 2, 3, 4])                  # replies 100, 101 (with reasoning)
    # The history comes back without the reasoning: 50, 51 instead of 100, 101.
    out = run(linear, [1, 2, 3, 4, 50, 51, 5, 6])
    assert out[0].cached_tokens == 3
    assert linear.model.calls[-1] == [4, 50, 51, 5]
    assert fake_stream_generate.calls[-1] == [6]
    out = run(linear, [1, 2, 3, 4, 50, 51, 5, 6, 52, 7, 8])
    assert out[0].cached_tokens == 7
    assert fake_stream_generate.calls[-1] == [8]
    # Kept: the previous snapshot, this one and this reply. The first
    # snapshot and the replies the history dropped are gone.
    assert stored_keys(linear) == [[1, 2, 3, 4, 50, 51, 5],
                                   [1, 2, 3, 4, 50, 51, 5, 6, 52, 7],
                                   [1, 2, 3, 4, 50, 51, 5, 6, 52, 7, 8, 100, 101]]
    stats = linear.cache_stats()
    assert stats["entries"] == 3
    assert stats["bytes"] == 2 * 1000 * (7 + 10 + 13)
    assert out[0].prompt_tokens == 11, "usage reports the whole prompt, not the last token"


def test_non_trimmable_side_request_does_not_cost_the_next_turn_its_cache(linear):
    run(linear, [1, 2, 3, 4])
    # A client forks the history (a title, a suggestion) before the real turn.
    side = run(linear, [1, 2, 3, 4, 50, 51, 30, 31])
    assert side[0].cached_tokens == 3
    out = run(linear, [1, 2, 3, 4, 50, 51, 5, 6])
    assert out[0].cached_tokens == 3
    assert linear.model.calls[-1] == [4, 50, 51, 5]
    out = run(linear, [1, 2, 3, 4, 50, 51, 5, 6, 52, 7, 8])
    assert out[0].cached_tokens == 7


def test_snapshots_outlive_replies_under_the_caps(linear):
    """mlx-lm evicts a reply before a snapshot of its own type "user": the
    snapshot is the entry the next turn needs."""
    run(linear, [1, 2, 3, 4])
    kinds = {tuple(tokens): kind for kind, queue in linear.prompt_cache._lru._lrus.items()
             for _, tokens in queue}
    assert kinds == {(1, 2, 3): "user", (1, 2, 3, 4, 100, 101): "assistant"}
    linear.prompt_cache.max_size = 1
    linear.prompt_cache.insert_cache(linear._cache_key, [9, 9, 9],
                                     cache_mod.make_prompt_cache(linear.model))
    assert [1, 2, 3, 4, 100, 101] not in stored_keys(linear)


def test_two_token_prompt_takes_no_snapshot_the_lru_would_never_return(linear):
    run(linear, [1, 2])
    assert stored_keys(linear) == [[1, 2, 100, 101]]
    assert linear.model.calls == []


def test_non_trimmable_reply_echoed_exactly_is_still_reused(linear):
    run(linear, [1, 2, 3, 4])
    out = run(linear, [1, 2, 3, 4, 100, 101, 7])
    assert out[0].cached_tokens == 6
    assert fake_stream_generate.calls[-1] == [7]


def test_non_trimmable_divergent_or_repeated_prompt_reuses_the_snapshot(linear):
    run(linear, [1, 2, 3, 4])
    run(linear, [1, 2, 3, 9])                 # differs only in the last token
    assert fake_stream_generate.calls[-1] == [9]
    assert linear.model.calls[-1] == [1, 2, 3]
    run(linear, [1, 2, 3, 9])                 # exact repeat: one token, no new snapshot
    assert fake_stream_generate.calls[-1] == [9]
    assert len(linear.model.calls) == 1


def test_non_trimmable_other_conversations_are_not_dropped(linear):
    run(linear, [1, 2, 3, 4])
    run(linear, [7, 8, 9])
    run(linear, [1, 2, 3, 4, 50, 5])
    assert [7, 8] in stored_keys(linear)
    assert [7, 8, 9, 100, 101] in stored_keys(linear)
    out = run(linear, [7, 8, 9, 50, 6])
    assert out[0].cached_tokens == 2


def test_non_trimmable_failed_or_unsound_requests_store_no_snapshot(linear, monkeypatch):
    def exploding(model, tokenizer, prompt, max_tokens=1, **kwargs):
        yield Resp(100, len(prompt))
        raise RuntimeError("metal oom")

    monkeypatch.setattr(mlx_lm, "stream_generate", exploding)
    with pytest.raises(RuntimeError):
        run(linear, [1, 2, 3])
    assert linear.cache_stats()["entries"] == 0

    monkeypatch.setattr(mlx_lm, "stream_generate", fake_stream_generate)
    monkeypatch.setattr(TextRunner, "_cache_is_sound", staticmethod(lambda cache: False))
    gen = linear.stream([1, 2, 3], max_tokens=5)
    next(gen)
    gen.close()
    assert linear.cache_stats()["entries"] == 0


def test_non_trimmable_failed_prefill_keeps_earlier_entries(linear, monkeypatch):
    run(linear, [1, 2, 3, 4])

    def failing(self, cache, tokens, step=2048, deadline=None, embeddings=None, span=None):
        raise RuntimeError("metal oom")

    monkeypatch.setattr(TextRunner, "_prefill_snapshot", failing)
    with pytest.raises(RuntimeError):
        run(linear, [1, 2, 3, 4, 50, 5])
    assert stored_keys(linear) == [[1, 2, 3], [1, 2, 3, 4, 100, 101]]


def test_non_trimmable_failed_follow_up_keeps_the_turn_before_it(linear, monkeypatch):
    run(linear, [1, 2, 3, 4])
    run(linear, [1, 2, 3, 4, 50, 51, 5, 6])
    before = stored_keys(linear)

    def exploding(model, tokenizer, prompt, max_tokens=1, **kwargs):
        yield Resp(100, len(prompt))
        raise RuntimeError("metal oom")

    monkeypatch.setattr(mlx_lm, "stream_generate", exploding)
    with pytest.raises(RuntimeError):  # fails after the prefill, when there is a snapshot to store
        run(linear, [1, 2, 3, 4, 50, 51, 5, 6, 52, 7, 8])
    assert stored_keys(linear) == before


def test_snapshot_prefill_runs_under_mlx_lms_wired_limit(linear, monkeypatch):
    import contextlib
    import importlib
    generate = importlib.import_module("mlx_lm.generate")  # mlx_lm.generate is the function
    seen = []

    @contextlib.contextmanager
    def wired(model, streams=None):
        seen.append("in")
        yield
        seen.append("out")

    monkeypatch.setattr(generate, "wired_limit", wired)
    linear._prefill_snapshot(cache_mod.make_prompt_cache(linear.model), [1, 2, 3])
    assert seen == ["in", "out"] and linear.model.calls == [[1, 2, 3]]


def test_non_trimmable_cancel_with_sound_cache_keeps_the_snapshot(linear):
    gen = linear.stream([1, 2, 3], max_tokens=5)
    next(gen)
    gen.close()
    assert [1, 2] in stored_keys(linear)


def test_snapshot_prefill_uses_generate_steps_chunks(linear):
    cache = cache_mod.make_prompt_cache(linear.model)
    snapshot = linear._prefill_snapshot(cache, [1, 2, 3, 4, 5], step=2)
    assert linear.model.calls == [[1, 2], [3, 4], [5]]
    assert [layer.offset for layer in snapshot] == [5, 5]
    cache[0].offset += 1  # generation goes on in the live cache...
    assert snapshot[0].offset == 5  # ...not in the copy


def test_snapshot_reports_prompt_speed_over_every_processed_token(linear, monkeypatch):
    times = iter([0.0, 2.0])
    monkeypatch.setattr("mlxh.loader.time.perf_counter", lambda: next(times))
    out = run(linear, [1, 2, 3, 4, 5])  # 4 tokens prefilled in 2 s, 1 by mlx-lm at 100/s
    assert out[0].prompt_tps == pytest.approx(5 / 2.01)


def test_trimmable_cache_takes_no_snapshot(runner):
    run(runner, [1, 2, 3, 4])
    assert runner.model.calls == []
    assert fake_stream_generate.calls == [[1, 2, 3, 4]]


def test_cache_is_bounded_by_bytes_and_entries(runner):
    runner.enable_cache(max_bytes=7 * 1000 * 2, max_entries=2)  # 2 layers * 7 tokens
    run(runner, [1, 2, 3, 4])         # 6 tokens stored
    run(runner, [11, 12, 13, 14])     # second entry; 6 + 6 > cap -> evict LRU
    stats = runner.cache_stats()
    assert stats["entries"] == 1
    assert stats["bytes"] <= stats["max_bytes"]


def test_cancelled_generation_still_stores_generated_prefix(runner):
    gen = runner.stream([1, 2, 3], max_tokens=5)
    next(gen)
    gen.close()
    assert runner.cache_stats()["entries"] == 1
    run(runner, [1, 2, 3, 100, 7])
    assert fake_stream_generate.calls[-1] == [7]


def test_failed_generation_does_not_store_a_half_updated_cache(runner, monkeypatch):
    def exploding(model, tokenizer, prompt, max_tokens=1, **kwargs):
        for layer in kwargs["prompt_cache"]:
            layer.offset += len(prompt) + 1
        yield Resp(100, len(prompt))
        raise RuntimeError("metal oom")

    monkeypatch.setattr(mlx_lm, "stream_generate", exploding)
    with pytest.raises(RuntimeError):
        run(runner, [1, 2, 3])
    assert runner.cache_stats()["entries"] == 0


def test_hit_reports_full_prompt_but_measured_tps(runner):
    run(runner, [1, 2, 3, 4])
    out = run(runner, [1, 2, 3, 4, 100, 101, 5, 6])
    assert out[0].prompt_tokens == 8 and out[0].cached_tokens == 6
    assert out[0].prompt_tps == 100.0


def test_failed_hit_evicts_nothing(runner, monkeypatch):
    run(runner, [1, 2, 3, 4])
    run(runner, [11, 12, 13, 14])
    before = runner.cache_stats()["entries"]

    def exploding(model, tokenizer, prompt, max_tokens=1, **kwargs):
        raise RuntimeError("metal oom")
        yield  # noqa: unreachable, makes this a generator

    monkeypatch.setattr(mlx_lm, "stream_generate", exploding)
    with pytest.raises(RuntimeError):
        run(runner, [1, 2, 3, 4, 100, 7])
    assert runner.cache_stats()["entries"] == before


def test_stored_bytes_stay_under_the_cap_after_a_hit(runner):
    runner.enable_cache(max_bytes=8 * 1000 * 2, max_entries=4)
    run(runner, [1, 2, 3, 4])          # 6 tokens stored
    run(runner, [1, 2, 3, 4, 100, 7])  # superseding entry replaces its prefix
    stats = runner.cache_stats()
    assert stats["bytes"] <= stats["max_bytes"]
    assert stats["entries"] == 1


def test_cancel_with_unsound_cache_stores_nothing(runner, monkeypatch):
    monkeypatch.setattr(TextRunner, "_cache_is_sound", staticmethod(lambda cache: False))
    gen = runner.stream([1, 2, 3], max_tokens=5)
    next(gen)
    gen.close()
    assert runner.cache_stats()["entries"] == 0


def test_stored_entry_is_not_mutated_by_later_generations(runner):
    run(runner, [1, 2, 3, 4])
    run(runner, [1, 2, 3, 4, 100, 101, 5])
    # Re-running the second prompt must still hit on its own stored entry.
    out = run(runner, [1, 2, 3, 4, 100, 101, 5, 100, 101, 6])
    assert fake_stream_generate.calls[-1] == [6]
    assert out[0].cached_tokens == 9


def test_cache_disabled_passes_prompt_through_untouched(monkeypatch):
    fake_stream_generate.calls = []
    monkeypatch.setattr(mlx_lm, "stream_generate",
                        lambda m, t, p, max_tokens=1, **kw: iter([Resp(1, len(p), "stop")]))
    r = TextRunner(Model(), Tokenizer())
    out = run(r, [1, 2, 3])
    assert r.cache_stats() is None
    assert out[0].cached_tokens == 0 and out[0].prompt_tokens == 3


# --- what a prompt token costs (prompt_cap) -------------------------------

class Layered:
    """A model whose cache mixes global, windowed and stateful layers, as
    Inkling 2 and the Qwen 3.5 hybrids do."""

    def make_cache(self):
        return [cache_mod.KVCache(), cache_mod.KVCache(),
                cache_mod.RotatingKVCache(max_size=1024), cache_mod.ArraysCache(2)]

    def __call__(self, inputs, cache):
        import mlx.core as mx
        tokens = inputs.shape[1]
        for layer in cache[:3]:  # 4 kv heads of 16 dims, float16: 256 bytes a position
            layer.update_and_fetch(mx.zeros((1, 4, tokens, 16), mx.float16),
                                   mx.zeros((1, 4, tokens, 16), mx.float16))
        cache[3][0] = mx.zeros((1, 100), mx.float16)


def test_prompt_cost_reads_growth_off_the_models_real_cache():
    runner = TextRunner(Layered(), Tokenizer())
    assert runner.prompt_cost() == {"per_token": 2 * 256, "fixed": 1024 * 256 + 200,
                                    "copies": 1, "reserve": 0}
    runner.enable_cache(max_bytes=5 * 10**9)
    cost = runner.prompt_cost()
    assert (cost["copies"], cost["reserve"], cost["per_token"]) == (2, 5 * 10**9, 2 * 256)


# --- a prompt still being processed at the deadline -----------------------

from mlxh.loader import PromptTimeout

LATE = 0.0          # a deadline already behind us
NEVER = float("inf")


def reporting_stream_generate(model, tokenizer, prompt, max_tokens=1, **kwargs):
    """mlx-lm's prompt loop: it reports in before and after each chunk."""
    report = kwargs.get("prompt_progress_callback") or (lambda *_: None)
    reporting_stream_generate.reports = []
    for done in range(0, len(prompt) + 1, 2):
        reporting_stream_generate.reports.append(done)
        report(done, len(prompt))
    yield from fake_stream_generate(model, tokenizer, prompt, max_tokens, **kwargs)


def test_trimmable_prompt_past_its_deadline_stops_at_the_next_chunk(runner, monkeypatch):
    run(runner, [1, 2, 3, 4])
    before = stored_keys(runner)
    monkeypatch.setattr(mlx_lm, "stream_generate", reporting_stream_generate)
    with pytest.raises(PromptTimeout) as err:
        list(runner.stream([9, 8, 7, 6, 5, 4], max_tokens=2, deadline=LATE))
    assert (err.value.processed, err.value.total) == (0, 6)
    assert reporting_stream_generate.reports == [0], "no further chunk was processed"
    assert stored_keys(runner) == before


def test_a_prompt_in_time_or_already_through_is_not_stopped(runner, monkeypatch):
    monkeypatch.setattr(mlx_lm, "stream_generate", reporting_stream_generate)
    assert len(list(runner.stream([1, 2, 3, 4], max_tokens=2, deadline=NEVER))) == 2
    TextRunner._still_in_time(LATE, 6, 6)  # every token processed: let it answer
    with pytest.raises(PromptTimeout):
        TextRunner._still_in_time(LATE, 4, 6)


def test_without_a_deadline_mlx_lm_gets_no_callback(runner, monkeypatch):
    seen = {}

    def spying(model, tokenizer, prompt, max_tokens=1, **kwargs):
        seen.update(kwargs)
        yield from fake_stream_generate(model, tokenizer, prompt, max_tokens, **kwargs)

    monkeypatch.setattr(mlx_lm, "stream_generate", spying)
    run(runner, [1, 2, 3])
    assert "prompt_progress_callback" not in seen


def test_snapshot_prefill_past_its_deadline_stops_between_chunks(linear, monkeypatch):
    run(linear, [1, 2, 3, 4])
    before = stored_keys(linear)
    late_after = iter([False, False, True])  # two chunks in time, then late
    monkeypatch.setattr(loader, "_past", lambda deadline: next(late_after))
    cache = cache_mod.make_prompt_cache(linear.model)
    linear.model.calls.clear()
    with pytest.raises(PromptTimeout) as err:
        linear._prefill_snapshot(cache, [5, 6, 7, 8, 9, 10], step=2, deadline=123.0)
    assert linear.model.calls == [[5, 6], [7, 8]]
    assert (err.value.processed, err.value.total) == (4, 6)

    monkeypatch.setattr(loader, "_past", lambda deadline: deadline is not None)
    with pytest.raises(PromptTimeout):
        list(linear.stream([1, 2, 3, 4, 50, 51, 5, 6], max_tokens=2, deadline=123.0))
    assert stored_keys(linear) == before, "a prompt that timed out stores nothing"


# --- prompts with images: their own cache key, embeddings in place of tokens ---

IMG = 9


class Seeing(TextRunner):
    """A runner whose prompts may carry images: one embedding row per token
    still to process, each row the token it stands for."""

    def _embeddings(self, prompt, cached):
        import mlx.core as mx
        if not getattr(prompt, "images", None):
            return None
        return mx.array(list(prompt[cached:]))[:, None]


class SeeingModel(Model):
    def __init__(self):
        super().__init__(trimmable=False)
        self.embedded = []

    def __call__(self, inputs, cache, input_embeddings=None):
        if input_embeddings is not None:
            self.embedded.append(input_embeddings[0, :, 0].tolist())
        super().__call__(inputs, cache)


def picture(image_id, tail=(4, 5)):
    tokens = [1, IMG, IMG, IMG, *tail]
    return loader.ImagePrompt(tokens, [1, image_id, image_id, image_id, *tail], [(1, 4, "px")])


@pytest.fixture
def seeing(monkeypatch):
    fake_stream_generate.calls, fake_stream_generate.embedded = [], []

    def stream_generate(model, tokenizer, prompt, **kwargs):
        rows = kwargs.pop("input_embeddings", None)
        fake_stream_generate.embedded.append(None if rows is None else rows[:, 0].tolist())
        return fake_stream_generate(model, tokenizer, prompt, **kwargs)

    monkeypatch.setattr(mlx_lm, "stream_generate", stream_generate)
    monkeypatch.setattr(cache_mod, "make_prompt_cache", lambda model: [FakeLinear(), FakeKV()])
    r = Seeing(SeeingModel(), Tokenizer())
    r.enable_cache(max_bytes=10**9)
    return r


def test_an_image_prompt_is_stored_under_its_image_key(seeing):
    run(seeing, picture(-7))
    assert stored_keys(seeing) == [[1, -7, -7, -7, 4], [1, -7, -7, -7, 4, 5, 100, 101]]


def test_image_tokens_are_processed_as_embeddings(seeing):
    run(seeing, picture(-7))
    assert seeing.model.calls == [[1, IMG, IMG, IMG, 4]]       # the snapshot prefill
    assert seeing.model.embedded == [[1, IMG, IMG, IMG, 4]]
    assert fake_stream_generate.calls == [[5]]                 # then the last token
    assert fake_stream_generate.embedded == [[5]]


def test_a_prefill_over_several_chunks_gives_each_its_own_rows(seeing):
    import mlx.core as mx
    tokens = [1, IMG, IMG, IMG, 4, 5, 6]
    cache = cache_mod.make_prompt_cache(seeing.model)
    seeing._prefill_snapshot(cache, tokens, step=3, embeddings=mx.array(tokens)[:, None])
    assert seeing.model.calls == [[1, IMG, IMG], [IMG, 4, 5], [6]]
    assert seeing.model.embedded == seeing.model.calls


def test_the_same_image_hits_and_another_of_the_same_size_misses(seeing):
    run(seeing, picture(-7))
    again = run(seeing, picture(-7, tail=(4, 6)))
    other = run(seeing, picture(-8, tail=(4, 6)))
    assert again[0].cached_tokens == 5 and again[0].prompt_tokens == 6
    assert other[0].cached_tokens == 0
    assert fake_stream_generate.calls[-2:] == [[6], [6]]
    assert seeing.model.calls[-1] == [1, IMG, IMG, IMG, 4]     # the other image: all of it again


def test_a_cached_image_needs_no_embeddings(seeing):
    seeing._embeddings = lambda prompt, cached: None if cached >= 4 else pytest.fail("encoded")
    seeing.prompt_cache.insert_cache(
        seeing._cache_key, [1, -7, -7, -7, 4], cache_mod.make_prompt_cache(seeing.model),
        cache_type="user")
    run(seeing, picture(-7, tail=(4, 6)))
    assert fake_stream_generate.embedded == [None]


def test_an_image_prompt_works_without_the_cache(seeing, monkeypatch):
    seen = []

    def stream_generate(model, tokenizer, prompt, **kwargs):
        seen.append((list(prompt), kwargs["input_embeddings"][:, 0].tolist()))
        yield Resp(100, len(prompt), "stop")

    monkeypatch.setattr(mlx_lm, "stream_generate", stream_generate)
    seeing.prompt_cache = None
    run(seeing, picture(-7))
    assert seen == [([1, IMG, IMG, IMG, 4, 5], [1, IMG, IMG, IMG, 4, 5])]


def test_text_prompts_never_ask_for_embeddings(linear, monkeypatch):
    seen = {}

    def spying(model, tokenizer, prompt, **kwargs):
        seen.update(kwargs)
        return fake_stream_generate(model, tokenizer, prompt, **kwargs)

    monkeypatch.setattr(mlx_lm, "stream_generate", spying)
    run(linear, [1, 2, 3, 4])
    assert "input_embeddings" not in seen


# --- the opening other conversations share (system text and tools) ---

from mlxh.loader import SharedPrompt  # noqa: E402

OPENING = [1, 2, 3, 4]


def mail(*rest, shared=len(OPENING)):
    """A new conversation: the shared opening, then its own first message."""
    return SharedPrompt([*OPENING, *rest], shared)


def kinds(runner):
    return {tuple(tokens): kind for kind, queue in runner.prompt_cache._lru._lrus.items()
            for _, tokens in queue}


def test_a_non_trimmable_cache_also_keeps_the_opening_conversations_share(linear):
    run(linear, mail(5, 6, 7))
    # the opening, then the rest of the prompt but its last token, which mlx-lm takes
    assert linear.model.calls == [[1, 2, 3, 4], [5, 6]]
    assert fake_stream_generate.calls == [[7]]
    assert kinds(linear) == {(1, 2, 3, 4): "system", (1, 2, 3, 4, 5, 6): "user",
                             (1, 2, 3, 4, 5, 6, 7, 100, 101): "assistant"}


def test_a_new_conversation_starts_from_the_shared_opening(linear):
    run(linear, mail(5, 6, 7))
    out = run(linear, mail(8, 9, 10))
    assert out[0].cached_tokens == 4 and out[0].prompt_tokens == 7
    assert linear.model.calls[2:] == [[8, 9]], "the opening is not read again"
    assert fake_stream_generate.calls[-1] == [10]
    assert linear.cache_stats()["hits"] == 1 and linear.cache_stats()["misses"] == 1
    assert kinds(linear)[(1, 2, 3, 4)] == "system"


def test_another_system_text_shares_nothing(linear):
    run(linear, mail(5, 6, 7))
    out = run(linear, SharedPrompt([1, 2, 3, 99, 8, 9, 10], 4))
    assert out[0].cached_tokens == 0
    assert linear.model.calls[2:] == [[1, 2, 3, 99], [8, 9]]
    assert kinds(linear)[(1, 2, 3, 99)] == "system"


def test_a_repeat_and_a_next_turn_still_start_from_the_end_of_the_prompt(linear):
    run(linear, mail(5, 6, 7))
    again = run(linear, mail(5, 6, 7))
    assert again[0].cached_tokens == 6 and fake_stream_generate.calls[-1] == [7]
    turn = run(linear, mail(5, 6, 7, 50, 51, 8, 9))
    assert turn[0].cached_tokens == 6
    assert linear.model.calls[2:] == [[7, 50, 51, 8]], "no second copy of the opening"


def test_the_opening_and_other_conversations_outlive_a_conversations_clean_up(linear):
    run(linear, mail(5, 6, 7))
    run(linear, mail(8, 9, 10))
    run(linear, mail(5, 6, 7, 50, 51, 11, 12))      # the first conversation goes on
    stored = kinds(linear)
    assert stored[(1, 2, 3, 4)] == "system"
    # the other conversation keeps its snapshot and its reply
    assert stored[(1, 2, 3, 4, 8, 9)] == "user"
    assert stored[(1, 2, 3, 4, 8, 9, 10, 100, 101)] == "assistant"
    # this one's reply that the history dropped is gone, as before
    assert (1, 2, 3, 4, 5, 6, 7, 100, 101) not in stored
    assert run(linear, mail(13, 14, 15))[0].cached_tokens == 4


def test_the_cap_still_evicts_and_the_opening_outlives_the_reply(linear):
    linear.prompt_cache.max_bytes = 21000      # opening 8000, snapshot 12000, reply 18000
    run(linear, mail(5, 6, 7))
    assert linear.cache_stats()["bytes"] <= 21000
    assert kinds(linear) == {(1, 2, 3, 4): "system", (1, 2, 3, 4, 5, 6): "user"}
    linear.prompt_cache.max_bytes = 7000       # not even the opening fits
    run(linear, SharedPrompt([9, 8, 7, 6, 5, 4, 3], 4))
    assert linear.cache_stats()["bytes"] <= 7000


def test_openings_do_not_crowd_out_the_snapshots_of_conversations(linear):
    """mlx-lm evicts from the kind it holds most of: an opening goes once
    openings outnumber the snapshots, however recent it is."""
    linear.prompt_cache.max_size = 2
    for first in (10, 20, 30):                # three system texts, one conversation each
        run(linear, SharedPrompt([first, 2, 3, 4, 5, 6, 7], 4))
    stored = kinds(linear)
    assert sorted(stored.values()) == ["system", "user"]
    assert stored[(30, 2, 3, 4, 5, 6)] == "user", "the last conversation can go on"


def test_a_copy_is_taken_of_a_cache_whose_work_is_done(linear):
    """The state is asked for after each chunk: what is still to compute
    would otherwise fail, or be paid for, in whoever restores the copy."""
    read = []

    class Watched(FakeLinear):
        @property
        def state(self):
            read.append(self.offset)
            return self.offset

    cache = [Watched(), Watched()]
    copied = linear._prefill_snapshot(cache, [1, 2, 3, 4, 5], step=2)
    assert read == [2, 2, 4, 4, 5, 5]
    assert [layer.offset for layer in copied] == [5, 5] and copied[0] is not cache[0]


def test_the_answer_is_the_same_started_from_the_opening_or_from_nothing(linear, monkeypatch):
    def offsets(runner, key):
        return [layer.offset for layer in runner.prompt_cache._trie.get(runner._cache_key, key)
                .prompt_cache]

    run(linear, mail(5, 6, 7))
    hit = run(linear, mail(8, 9, 10))
    hit_fed, hit_state = fake_stream_generate.calls[-1], offsets(linear, [1, 2, 3, 4, 8, 9])

    fresh = TextRunner(Model(trimmable=False), Tokenizer())
    fresh.enable_cache(max_bytes=10**9)
    miss = run(fresh, mail(8, 9, 10))
    assert [r.token for r in hit] == [r.token for r in miss]
    assert hit_fed == fake_stream_generate.calls[-1] == [10]
    assert hit_state == offsets(fresh, [1, 2, 3, 4, 8, 9]) == [6, 6]
    # the part after the opening is read in the same pieces either way
    assert linear.model.calls[-1] == fresh.model.calls[-1] == [8, 9]


def test_a_request_goes_on_in_the_chunks_of_the_one_that_stored_the_opening(linear, monkeypatch):
    import functools
    monkeypatch.setattr(TextRunner, "_prefill_snapshot",
                        functools.partialmethod(TextRunner._prefill_snapshot, step=2))
    run(linear, SharedPrompt([1, 2, 3, 5, 6, 7, 8, 9], 3))
    assert linear.model.calls == [[1, 2], [3], [5, 6], [7, 8]]
    run(linear, SharedPrompt([1, 2, 3, 15, 16, 17, 18, 19], 3))
    assert linear.model.calls[4:] == [[15, 16], [17, 18]]


@pytest.mark.parametrize("prompt,kind", [
    (SharedPrompt([1, 2, 3, 4], 3), "system"),      # it ends where the snapshot is taken: that is it
    (SharedPrompt([1, 2, 3, 4], 4), "user"),        # the whole prompt
    (SharedPrompt([1, 2, 3, 4], 9), "user"),        # more than the prompt
    (SharedPrompt([1, 2, 3, 4], 0), "user"),        # nothing
    ([1, 2, 3, 4], "user"),                         # a prompt that says nothing
])
def test_an_opening_with_nothing_after_it_takes_no_copy_of_its_own(linear, prompt, kind, monkeypatch):
    stored, insert = [], linear.prompt_cache.insert_cache
    monkeypatch.setattr(linear.prompt_cache, "insert_cache", lambda *a, cache_type="assistant":
                        (stored.append(cache_type), insert(*a, cache_type=cache_type)))
    run(linear, prompt)
    assert linear.model.calls == [[1, 2, 3]]
    assert stored == ["assistant", kind], "one snapshot, no copy it would only replace"


def test_an_opening_that_is_a_conversations_whole_prompt_survives_the_others(linear):
    run(linear, mail(5))                              # an empty first message, or nearly
    assert kinds(linear)[(1, 2, 3, 4)] == "system"
    run(linear, mail(8, 9, 10))
    run(linear, mail(8, 9, 10, 50, 51, 11, 12))       # another conversation tidies up after itself
    assert kinds(linear)[(1, 2, 3, 4)] == "system"
    assert run(linear, mail(13, 14, 15))[0].cached_tokens == 4


def test_an_opening_is_not_kept_at_the_cost_of_the_conversations_own_snapshot(linear):
    """Under a cap too small for both, the conversation keeps what its next
    turn needs, as it did before openings were stored."""
    linear.prompt_cache.max_bytes = 19000     # opening 8000 + snapshot 12000 would not fit
    run(linear, mail(5, 6, 7))
    assert linear.model.calls == [[1, 2, 3, 4], [5, 6]]
    assert kinds(linear) == {(1, 2, 3, 4, 5, 6): "user"}
    assert run(linear, mail(5, 6, 7, 50, 51, 8, 9))[0].cached_tokens == 6
    linear.prompt_cache.max_bytes = 20000     # it fits exactly
    run(linear, SharedPrompt([9, 8, 7, 6, 5, 4, 3], 4))
    assert kinds(linear)[(9, 8, 7, 6)] == "system"


def test_a_longer_opening_is_reached_from_a_shorter_one(linear):
    run(linear, mail(5, 6, 7))
    out = run(linear, SharedPrompt([1, 2, 3, 4, 5, 6, 20, 21, 22], 6))
    # found: the first conversation's own snapshot, which is this opening already
    assert out[0].cached_tokens == 6 and linear.model.calls[2:] == [[20, 21]]
    out = run(linear, SharedPrompt([1, 2, 3, 4, 30, 31, 32, 33, 34], 6))
    assert out[0].cached_tokens == 4
    assert linear.model.calls[3:] == [[30, 31], [32, 33]]
    assert kinds(linear)[(1, 2, 3, 4, 30, 31)] == "system"


def test_a_trimmable_cache_stores_no_opening(runner):
    run(runner, mail(5, 6, 7))
    assert runner.model.calls == [] and "system" not in kinds(runner).values()
    assert run(runner, mail(8, 9, 10))[0].cached_tokens == 4, "it is trimmed back instead"


def test_a_request_that_fails_later_leaves_the_opening(linear, monkeypatch):
    def exploding(model, tokenizer, prompt, max_tokens=1, **kwargs):
        yield Resp(100, len(prompt))
        raise RuntimeError("metal oom")

    monkeypatch.setattr(mlx_lm, "stream_generate", exploding)
    with pytest.raises(RuntimeError):
        run(linear, mail(5, 6, 7))
    assert kinds(linear) == {(1, 2, 3, 4): "system"}
    monkeypatch.setattr(mlx_lm, "stream_generate", fake_stream_generate)
    assert run(linear, mail(8, 9, 10))[0].cached_tokens == 4


def test_a_request_that_fails_inside_the_opening_stores_nothing(linear, monkeypatch):
    def failing(self, cache, tokens, step=2048, deadline=None, embeddings=None, span=None):
        raise RuntimeError("metal oom")

    monkeypatch.setattr(TextRunner, "_prefill_snapshot", failing)
    with pytest.raises(RuntimeError):
        run(linear, mail(5, 6, 7))
    assert kinds(linear) == {}


def test_a_prompt_that_runs_out_of_time_after_the_opening_keeps_it(linear, monkeypatch):
    late = iter([False, True])       # the opening in time, then late
    monkeypatch.setattr(loader, "_past", lambda deadline: next(late))
    with pytest.raises(PromptTimeout) as err:
        list(linear.stream(mail(5, 6, 7), max_tokens=2, deadline=123.0))
    assert kinds(linear) == {(1, 2, 3, 4): "system"}
    # counted over everything this request had to prefill, not over the second part
    assert (err.value.processed, err.value.total) == (4, 6)


def test_a_prompt_that_runs_out_of_time_inside_the_opening_stores_nothing(linear, monkeypatch):
    monkeypatch.setattr(loader, "_past", lambda deadline: deadline is not None)
    with pytest.raises(PromptTimeout) as err:
        list(linear.stream(mail(5, 6, 7), max_tokens=2, deadline=123.0))
    assert kinds(linear) == {} and linear.model.calls == []
    assert (err.value.processed, err.value.total) == (0, 6)


def test_an_opening_before_an_image_is_stored_under_its_tokens(seeing):
    tokens = [1, 2, 3, IMG, IMG, 4, 5]
    prompt = loader.ImagePrompt(tokens, [1, 2, 3, -7, -7, 4, 5], [(3, 5, "px")])
    prompt.shared = 2
    run(seeing, prompt)
    assert seeing.model.calls == [[1, 2], [3, IMG, IMG, 4]]
    assert seeing.model.embedded == seeing.model.calls, "each part gets its own rows"
    assert fake_stream_generate.embedded == [[5]]
    assert kinds(seeing) == {(1, 2): "system", (1, 2, 3, -7, -7, 4): "user",
                             (1, 2, 3, -7, -7, 4, 5, 100, 101): "assistant"}


# --- where the opening ends: read off the template ---

ROLE = {"system": 3, "user": 4, "assistant": 5}


class ChatTokenizer(Tokenizer):
    """A header token per message, a token per character, tools before or
    after the system text."""

    def __init__(self, tools_first=True, refuses=()):
        self.tools_first, self.refuses, self.renders = tools_first, refuses, 0

    today = ""    # a template may write the date after the system text

    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=True,
                            tools=None, reasoning_effort=None, **kwargs):
        self.renders += 1
        if any(m["content"] in self.refuses for m in messages):
            raise ValueError("no")
        listed = [token for tool in tools or [] for token in (2, *map(ord, tool))]
        system = [token for m in messages if m["role"] == "system"
                  for token in (3, *map(ord, m["content"]))]
        system += [7, *map(ord, reasoning_effort)] if reasoning_effort else []
        system += [8, *map(ord, self.today)] if self.today else []
        rest = [token for m in messages if m["role"] != "system"
                for token in (ROLE[m["role"]], *map(ord, m["content"]))]
        return [1, *(listed + system if self.tools_first else system + listed), *rest, 9]


RULES = {"role": "system", "content": "r" * 70}


def chat(*texts):
    return [RULES, *({"role": "user", "content": text} for text in texts)]


@pytest.fixture
def talking(linear):
    linear.tokenizer = ChatTokenizer()
    return linear


def test_the_opening_ends_where_the_first_message_starts(talking):
    prompt = talking.template(chat("hello"))
    assert isinstance(prompt, SharedPrompt)
    assert list(prompt) == [1, 3, *[ord("r")] * 70, 4, *map(ord, "hello"), 9]
    assert prompt.shared == 73      # the start, the system text, the first turn's header
    assert talking.template(chat("other", ))[:prompt.shared] == prompt[:prompt.shared]


@pytest.mark.parametrize("tools_first", [True, False])
def test_the_tools_are_part_of_the_opening_wherever_the_template_puts_them(talking, tools_first):
    talking.tokenizer = ChatTokenizer(tools_first)
    prompt = talking.template(chat("hello"), tools=["t" * 20])
    assert prompt.shared == 73 + 21
    other = talking.template(chat("hello"), tools=["u" * 20])
    assert other.shared == 73 + 21 and other[:94] != prompt[:94]


@pytest.mark.parametrize("first", ["0 mails", "x-ray", "00", "x"])
def test_a_first_message_that_starts_like_a_probe_does_not_move_the_boundary(talking, first):
    assert talking.template(chat(first)).shared == 73


def test_the_opening_is_worked_out_once_for_a_system_text_and_its_settings(talking):
    talking.template(chat("one"))
    assert talking.tokenizer.renders == 3       # the prompt, and two probes
    talking.template(chat("two", ))
    talking.template(chat("one", "two"))
    assert talking.tokenizer.renders == 5
    talking.template(chat("one"), tools=["t"])
    talking.template(chat("one"), thinking=False)
    assert talking.tokenizer.renders == 11
    talking.template([{"role": "system", "content": "s" * 70}, {"role": "user", "content": "one"}])
    assert talking.tokenizer.renders == 14


def test_only_the_last_openings_are_remembered(talking):
    for n in range(talking._OPENINGS + 3):
        talking.template([{"role": "system", "content": f"{n}" * 70},
                          {"role": "user", "content": "one"}])
    assert len(talking._openings) == talking._OPENINGS


def test_a_short_opening_is_not_marked(talking):
    prompt = talking.template([{"role": "user", "content": "hello"}])
    assert type(prompt) is list and prompt == [1, 4, *map(ord, "hello"), 9]
    talking.shared_min = 2
    assert talking.template([{"role": "user", "content": "hello"}]).shared == 2


def test_a_conversation_of_system_messages_only_is_marked_up_to_their_end(talking):
    prompt = talking.template([RULES])
    assert prompt.shared == 72 and len(prompt) == 73


def test_a_template_that_refuses_the_probe_marks_nothing(talking):
    talking.tokenizer = ChatTokenizer(refuses=("0",))
    assert type(talking.template(chat("hello"))) is list
    with pytest.raises(ValueError):      # the prompt's own refusal is still the caller's
        talking.template(chat("0"))


def test_a_trimmable_model_renders_its_prompt_once_and_marks_nothing(runner):
    runner.tokenizer = ChatTokenizer()
    assert type(runner.template(chat("hello"))) is list
    assert runner.tokenizer.renders == 1


def test_a_runner_without_the_cache_marks_nothing():
    plain = TextRunner(Model(trimmable=False), ChatTokenizer())
    assert type(plain.template(chat("hello"))) is list and plain.tokenizer.renders == 1


def test_an_image_prompt_is_marked_no_further_than_its_first_image(talking):
    opening = talking.template(chat("hello"))[:73]
    tokens = [*opening, 50, IMG, IMG, 51, 9]
    seen = loader.ImagePrompt(tokens, [*opening, 50, -7, -7, 51, 9], [(74, 76, "px")])
    marked = talking._mark_shared(seen, chat("hello"), {}, lambda messages: [*opening, 50, IMG, 9])
    assert marked is seen and marked.shared == 73
    early = loader.ImagePrompt(tokens, list(tokens), [(70, 72, "px")])
    assert talking._mark_shared(early, chat("hi"), {"a": 1}, lambda m: list(tokens)).shared == 70
    assert loader.ImagePrompt([1], [1], []).shared == 0


def test_a_marked_prompt_reaches_the_cache(talking):
    run(talking, talking.template(chat("mail one")))
    out = run(talking, talking.template(chat("mail two")))
    # the opening and no more: "mail " is shared too, but nothing was stored there
    assert out[0].cached_tokens == 73
    assert talking.model.calls[2:] == [list(map(ord, "mail two"))]


def test_the_shortest_opening_worth_a_copy_is_marked_and_one_token_less_is_not(talking):
    def system(length):       # the start, a header and the text, the first turn's header
        return [{"role": "system", "content": "r" * (length - 3)}, {"role": "user", "content": "hi"}]

    assert talking.shared_min == 64
    assert talking.template(system(64)).shared == 64
    assert type(talking.template(system(63))) is list


def test_the_opening_ends_with_the_system_messages_whoever_speaks_next(talking):
    prompt = talking.template([RULES, {"role": "assistant", "content": "a"},
                               {"role": "user", "content": "b"}])
    assert prompt.shared == 72      # not the assistant's turn: another conversation has another


def test_the_openings_forgotten_are_the_oldest(talking):
    def ask(n):
        talking.template([{"role": "system", "content": f"{n}" * 70},
                          {"role": "user", "content": "one"}])

    for n in range(talking._OPENINGS + 1):
        ask(n)
    renders = talking.tokenizer.renders
    ask(talking._OPENINGS)
    assert talking.tokenizer.renders == renders + 1, "the newest is still known"
    ask(0)
    assert talking.tokenizer.renders == renders + 4, "the oldest is worked out again"


def test_an_opening_remembered_from_another_day_is_worked_out_again(talking):
    talking.tokenizer.today = "monday"
    assert talking.template(chat("one")).shared == 73 + 1 + len("monday")
    talking.tokenizer.today = "tuesday"
    renders = talking.tokenizer.renders
    assert talking.template(chat("one")).shared == 73 + 1 + len("tuesday")
    assert talking.tokenizer.renders == renders + 3
    assert talking.template(chat("two")).shared == 73 + 1 + len("tuesday")
    assert talking.tokenizer.renders == renders + 4, "and remembered as it is now"
    assert len(talking._openings) == 1


def test_working_an_opening_out_again_forgets_no_other(talking):
    def ask(n):
        talking.template([{"role": "system", "content": f"{n}" * 70},
                          {"role": "user", "content": "one"}])

    for n in range(talking._OPENINGS):
        ask(n)
    talking.tokenizer.today = "tuesday"
    ask(3)                                   # known, but from another day
    talking.tokenizer.today = ""
    renders = talking.tokenizer.renders
    ask(0)
    assert talking.tokenizer.renders == renders + 1, "the oldest is still known"


def test_the_inkling_runner_marks_its_prompts_with_its_own_settings(monkeypatch):
    monkeypatch.setattr(cache_mod, "make_prompt_cache", lambda model: [FakeLinear(), FakeKV()])
    inkling = loader.InklingRunner(Model(trimmable=False), ChatTokenizer())
    inkling.enable_cache(max_bytes=10**9)
    prompt = inkling.template(chat("hello"), tools=["t" * 20], effort="low")
    assert isinstance(prompt, SharedPrompt)
    # tools, system text, the effort the template writes after it, the first turn's header
    assert prompt.shared == 1 + 21 + 71 + (1 + len("low")) + 1
    assert inkling.template(chat("hello"), thinking=False).shared == 1 + 71 + (1 + len("none")) + 1
    assert inkling.template(chat("hello")).shared == 73
    plain = loader.InklingRunner(Model(trimmable=False), ChatTokenizer())
    assert type(plain.template(chat("hello"))) is list, "without the cache nothing is marked"
