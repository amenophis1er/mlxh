"""Model loading abstraction.

Two families are supported behind one Runner interface:
- Prism Hadamard packs (model_type "prism_*" with a bundled runtime/ dir),
  loaded through the pack's own loader code.
- Stock MLX models (anything mlx_vlm or mlx_lm can load, e.g. mlx-community/*).
"""

import copy
import functools
import hashlib
import io
import json
import math
import os
import sys
import time
import warnings
from pathlib import Path

from .prompt_cap import cache_growth
from .toolcalls import QWEN_XML, detect_format

# Must be set before transformers is first imported: silences import-time
# advisories (e.g. "PyTorch was not found") the user can't act on.
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

# Gemma-style audio towers trip a harmless mel-filter warning while their
# (unused) audio preprocessor initializes; keep startup clean.
warnings.filterwarnings("ignore", message=".*mel filter.*", category=UserWarning)


class PromptTimeout(Exception):
    """Prompt processing ran past the request's deadline; nothing was generated."""

    def __init__(self, processed=None, total=None):
        super().__init__("prompt processing timed out")
        self.processed, self.total = processed, total


class PromptError(ValueError):
    """The request cannot be made into a prompt for this model: its template
    turns the conversation down, or an image cannot be read."""


class ImagePrompt(list):
    """Prompt tokens, some of them standing for images.

    cache_key: the tokens with each image's placeholders replaced by an id
    of that image, since two images of one size give the same tokens.
    images: (first placeholder, token after the last, pixels) per image."""

    shared = 0  # see SharedPrompt

    def __init__(self, tokens, cache_key, images):
        super().__init__(tokens)
        self.cache_key, self.images = cache_key, images


class SharedPrompt(list):
    """Prompt tokens, the first `shared` of which open every conversation
    that has the same system text and tools."""

    def __init__(self, tokens, shared):
        super().__init__(tokens)
        self.shared = shared


def _common_length(*sequences):
    """How many leading items the sequences have in common."""
    count = 0
    for items in zip(*sequences):
        if any(item != items[0] for item in items):
            break
        count += 1
    return count


def _past(deadline):
    return deadline is not None and time.perf_counter() > deadline


def _watch_calls(module, check):
    """Run `check` before every call of `module`. mlx-vlm processes a prompt
    in chunks, one call of the language model each, and offers no hook
    between them: this is the one place a deadline can be noticed there."""
    base = type(module)

    class Watched(base):
        @functools.wraps(base.__call__)
        def __call__(self, *args, **kwargs):
            check()
            return base.__call__(self, *args, **kwargs)

    # mlx-vlm finds a model's helpers through its class's module and name
    Watched.__name__, Watched.__qualname__, Watched.__module__ = (
        base.__name__, base.__qualname__, base.__module__)
    module.__class__ = Watched


def _probe_cache(language_model, make_prompt_cache):
    """How this model's prompt cache grows, read off a real one after a
    two-token pass: (bytes per further token, fixed bytes)."""
    import mlx.core as mx
    cache = make_prompt_cache(language_model)
    language_model(mx.array([[1, 1]]), cache=cache)
    mx.eval([layer.state for layer in cache])
    return cache_growth(cache)


class VLMRunner:
    supports_images = True
    tool_format = QWEN_XML
    supports_cache = True

    def __init__(self, model, processor, config):
        self.model, self.processor, self.config = model, processor, config
        self.apc = None
        self._pool = None  # see cache_stats
        self._deadline = None  # set while a request's prompt is being processed
        language_model = getattr(model, "language_model", None)
        if language_model is not None:
            try:
                _watch_calls(language_model, self._check_deadline)
            except TypeError:  # a class that cannot be extended: no early stop
                pass

    def _check_deadline(self):
        if _past(self._deadline):
            raise PromptTimeout()

    def enable_cache(self, max_bytes=None, num_blocks=4096, block_size=16):
        """Automatic prefix caching: reuse KV blocks across requests.

        mlx-vlm sizes its pool in blocks, not bytes, so prompt_cache_gb does
        not apply here; the banner says so instead of silently ignoring it.
        """
        from mlx_vlm.apc import APCManager
        self.apc = APCManager(num_blocks=num_blocks, block_size=block_size)
        self._pool_tokens = num_blocks * block_size
        self._read_pool()
        return (f"[apc] prompt cache enabled ({num_blocks * block_size // 1000}k-token "
                "block pool; prompt_cache_gb does not apply to mlx-vlm models)")

    def cache_stats(self):
        """The pool as it was when the last request started or ended. Read by
        the status endpoint about once a second, which must not wait for the
        pool's lock: a request holds it while it copies a cache."""
        return self._pool

    def _read_pool(self):
        """Refresh cache_stats, on the thread that generates. Returns how often
        the pool has, for want of memory, declined to keep or restore a cache,
        and how many entries it has dropped."""
        if self.apc is None:
            return 0, 0
        pool = self.apc.stats_snapshot()
        self._pool = {
            "bytes": int(pool["resident_bytes"]),
            "max_bytes": int(pool["memory_max_bytes"]),
            "hits": pool["lookups_hit"],
            "cached_tokens_total": pool["matched_tokens"],
            "refused": pool["memory_skips"],
            "dropped": pool["memory_evictions"],
        }
        return self._pool["refused"], self._pool["dropped"]

    def _report_pool(self, before, reused):
        """mlx-vlm says nowhere that it gave a cache up: the request just reads
        its whole prompt again. Never in the way of the request's own outcome."""
        try:
            refused, dropped = (now - then for now, then in zip(self._read_pool(), before))
            # An entry dropped to make room for a newer one is the pool at work.
            # Dropped in a request that reused nothing, it may be what was needed.
            if refused or (dropped and not reused):
                print(f"[apc] prompt cache short of memory in this request: {refused} not kept "
                      f"or not restored, {dropped} dropped "
                      f"(pool {self._pool['bytes'] / 2**30:.1f} of "
                      f"{self._pool['max_bytes'] / 2**30:.1f} GB)", flush=True)
        except Exception as exc:
            print(f"[apc] pool statistics unavailable: {exc}", flush=True)

    def prompt_cost(self):
        """What a prompt token costs in memory (see prompt_cap.memory_tokens).
        With the block pool on, a request holds its cache and the copy the
        pool keeps, and the pool itself is set aside."""
        from mlx_vlm.models.cache import make_prompt_cache
        per_token, fixed = _probe_cache(self.model.language_model, make_prompt_cache)
        pooled = self._pool_tokens if self.apc is not None else 0
        return {"per_token": per_token, "fixed": fixed, "copies": 2 if pooled else 1,
                "reserve": pooled * per_token}

    def template(self, messages, num_images=0, tools=None, thinking=None, effort=None):
        from mlx_vlm.prompt_utils import apply_chat_template
        kwargs = {"tools": tools} if tools else {}
        # Said outright: left out, mlx-vlm 0.8 leaves it to the template, and
        # these models then reason unless told not to. Before, it meant off.
        kwargs["enable_thinking"] = bool(thinking)
        return apply_chat_template(
            self.processor, self.config, messages, num_images=num_images, **kwargs
        )

    def stream(self, prompt, images=None, max_tokens=1024, temperature=None,
               top_p=None, logits_processors=None, deadline=None):
        from mlx_vlm import stream_generate
        # Said outright: what is left out, mlx-vlm 0.8 takes from the model's
        # generation_config.json (often temperature 1 with top-k), and a request
        # that sets nothing would stop giving the same answer twice.
        kwargs = {"temperature": 0.0 if temperature is None else temperature,
                  "top_p": 1.0 if top_p is None else top_p, "top_k": 0}
        if logits_processors:
            kwargs["logits_processors"] = logits_processors
        if self.apc is not None:
            kwargs["apc_manager"] = self.apc
        # The deadline only guards prompt processing: once a token is out,
        # the engine stops a late generation between tokens and keeps the text.
        self._deadline = deadline
        before, reused = self._read_pool(), 0
        try:
            for response in stream_generate(
                self.model, self.processor, prompt,
                image=images or None, max_tokens=max_tokens, **kwargs,
            ):
                self._deadline = None
                reused = getattr(response, "cached_tokens", 0) or reused
                yield response
        finally:
            self._deadline = None
            self._report_pool(before, reused)

    def decode_token(self, token_id: int) -> str:
        return self.processor.tokenizer.decode([token_id])


class TextRunner:
    supports_images = False
    tool_format = QWEN_XML
    supports_cache = True

    def __init__(self, model, tokenizer):
        self.model, self.tokenizer = model, tokenizer
        self.prompt_cache = None
        self._marks_shared = False
        self._openings = {}
        self.cache_hits = 0
        self.cache_misses = 0
        self.cached_tokens_total = 0

    def enable_cache(self, max_bytes, max_entries=32):
        """Prefix caching: keep finished KV caches, reuse the longest prefix.

        Mirrors mlx_lm.server: entries are keyed by prompt + generated tokens
        so the next agent turn (which echoes the assistant reply) hits. A
        cache that cannot be trimmed also keeps a snapshot taken at the end of
        the prompt, and one where the part other conversations share ends
        (see stream). The LRU is bounded by bytes and entries; eviction
        happens on insert.
        """
        from mlx_lm.models.cache import LRUPromptCache, can_trim_prompt_cache, make_prompt_cache
        self.prompt_cache = LRUPromptCache(max_size=max_entries, max_bytes=int(max_bytes))
        self._cache_key = "model"  # trie key; nn.Module itself is not hashable
        # A trimmable cache is cut back to whatever two prompts share; only one
        # that cannot be needs to be told where that is.
        self._marks_shared = not can_trim_prompt_cache(make_prompt_cache(self.model))
        return f"[cache] prefix cache enabled (cap {max_bytes / 1e9:.1f} GB, prompt_cache_gb overrides)"

    def prompt_cost(self):
        """What a prompt token costs in memory (see prompt_cap.memory_tokens).
        With the prefix cache on, a request holds its cache and one copy (the
        snapshot, or the entry it started from), and the cache's byte cap is
        set aside for what is already stored."""
        from mlx_lm.models.cache import make_prompt_cache
        per_token, fixed = _probe_cache(self.model, make_prompt_cache)
        cached = self.prompt_cache is not None
        return {"per_token": per_token, "fixed": fixed, "copies": 2 if cached else 1,
                "reserve": self.prompt_cache.max_bytes if cached else 0}

    def cache_stats(self):
        if self.prompt_cache is None:
            return None
        return {
            "entries": len(self.prompt_cache),
            "bytes": int(self.prompt_cache.nbytes),
            "max_bytes": int(self.prompt_cache.max_bytes),
            "hits": self.cache_hits,
            "misses": self.cache_misses,
            "cached_tokens_total": self.cached_tokens_total,
        }

    def _fetch_cache(self, tokens):
        """Return (cache, tokens_to_process, cached_count) for this prompt.

        The model must see at least one token to produce logits (mlx_lm
        raises on an empty prompt), so an exact hit steps back one token when
        the cache can be trimmed. A copy that would leave nothing cached is
        discarded rather than charged against the cap.
        """
        from mlx_lm.models.cache import (
            can_trim_prompt_cache, make_prompt_cache, trim_prompt_cache,
        )
        cache, rest = self.prompt_cache.fetch_nearest_cache(self._cache_key, tokens)
        if cache is not None and not rest and can_trim_prompt_cache(cache):
            trim_prompt_cache(cache, 1)
            rest = tokens[-1:]
        cached = len(tokens) - len(rest)
        if cache is None or cached <= 0 or not rest:
            return make_prompt_cache(self.model), list(tokens), 0
        return cache, list(rest), cached

    def template(self, messages, num_images=0, tools=None, thinking=None, effort=None):
        kwargs = {"tools": tools} if tools else {}
        if thinking is not None:
            kwargs["enable_thinking"] = thinking

        def render(messages):
            return self.tokenizer.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=True, **kwargs)

        return self._mark_shared(render(messages), messages, kwargs, render)

    shared_min = 64   # a shorter shared part is not worth a copy of the cache
    _OPENINGS = 8     # system texts and tool lists remembered
    _PROBES = ("0", "x")

    def _mark_shared(self, prompt, messages, settings, render):
        """`prompt`, knowing how many of its first tokens another conversation
        with the same system text and tools starts with too."""
        if not self._marks_shared:
            return prompt
        opening = self._opening(messages, settings, render)
        shared = _common_length(prompt, opening)
        if shared < len(opening):  # remembered from another day? a template may write the date
            shared = _common_length(prompt, self._opening(messages, settings, render, again=True))
        images = getattr(prompt, "images", ())
        if images:  # an image is told apart by its key, not by its tokens
            shared = min(shared, images[0][0])
        if shared < self.shared_min:
            return prompt
        if isinstance(prompt, ImagePrompt):
            prompt.shared = shared
            return prompt
        return SharedPrompt(prompt, shared)

    def _opening(self, messages, settings, render, again=False):
        """The tokens every conversation with these system messages and
        settings (the tools among them) starts with: what two renders with
        another first message have in common. Where that ends depends on the
        template (tools before or after the system text, a header for the
        first turn), so it is read off the template's own output."""
        head = next((i for i, m in enumerate(messages) if m.get("role") != "system"),
                    len(messages))
        mark = hashlib.sha256(json.dumps(
            [messages[:head], settings], sort_keys=True, default=str).encode()).digest()
        if again or mark not in self._openings:
            try:
                probes = [render([*messages[:head], {"role": "user", "content": text}])
                          for text in self._PROBES]
                opening = probes[0][:_common_length(*probes)]
            except Exception:  # a template that turns the probe down: nothing shared, nothing lost
                opening = []
            if mark not in self._openings and len(self._openings) >= self._OPENINGS:
                self._openings.pop(next(iter(self._openings)))
            self._openings[mark] = opening
        return self._openings[mark]

    def stream(self, prompt, images=None, max_tokens=1024, temperature=None,
               top_p=None, logits_processors=None, deadline=None):
        from mlx_lm import stream_generate
        from mlx_lm.sample_utils import make_sampler
        kwargs = {}
        if temperature is not None or top_p is not None:
            kwargs["sampler"] = make_sampler(
                temp=temperature if temperature is not None else 1.0,
                top_p=top_p if top_p is not None else 1.0,
            )
        if logits_processors:
            kwargs["logits_processors"] = logits_processors
        if deadline is not None:
            kwargs["prompt_progress_callback"] = functools.partial(self._still_in_time, deadline)

        source = prompt
        cache, key, cached = None, None, 0
        if self.prompt_cache is not None and not isinstance(prompt, str):
            tokens = list(prompt)
            key = list(getattr(prompt, "cache_key", tokens))
            cache, _, cached = self._fetch_cache(key)
            prompt = tokens[cached:]
            kwargs["prompt_cache"] = cache
            if cached:
                self.cache_hits += 1
                self.cached_tokens_total += cached
            else:
                self.cache_misses += 1
        processed = len(prompt)
        snapshot, prefill_s = None, 0.0
        completed = False
        try:
            embeddings = self._embeddings(source, cached)
            if key is not None and self._wants_snapshot(cache, prompt, key):
                started = time.perf_counter()

                def rows(part):
                    return None if embeddings is None else embeddings[part]

                shared, whole = getattr(source, "shared", 0), len(prompt) - 1
                # tokens of this prompt that other conversations start with too
                ahead = shared - cached
                if 0 < ahead < whole:
                    opening = self._prefill_snapshot(
                        cache, prompt[:ahead], deadline=deadline,
                        embeddings=rows(slice(None, ahead)), span=(0, whole))
                    if self._has_room_beside(opening, shared, len(key) - 1):
                        # Stored at once: it is whole and sound whatever becomes
                        # of this request, and the next conversation needs it.
                        self.prompt_cache.insert_cache(
                            self._cache_key, key[:shared], opening, cache_type="system")
                else:
                    ahead = 0
                # a prompt that ends with its opening: the snapshot is the opening
                kind = "system" if len(key) - 1 == shared else "user"
                snapshot = (key[:-1], self._prefill_snapshot(
                    cache, prompt[ahead:-1], deadline=deadline,
                    embeddings=rows(slice(ahead, -1)), span=(ahead, whole)), kind)
                prefill_s = time.perf_counter() - started
                prompt, embeddings = prompt[-1:], rows(slice(-1, None))
            if embeddings is not None:
                kwargs["input_embeddings"] = embeddings
            for response in stream_generate(
                self.model, self.tokenizer, prompt, max_tokens=max_tokens, **kwargs
            ):
                response.cached_tokens = cached
                # Usage counts the full prompt; prompt_tps stays what was
                # measured over the tokens actually processed.
                response.prompt_tokens = processed + cached
                if prefill_s and response.prompt_tps:
                    response.prompt_tps = processed / (prefill_s + len(prompt) / response.prompt_tps)
                if key is not None:
                    key.append(response.token)
                yield response
            completed = True
        except GeneratorExit:
            # Cancelled by the caller. The last step was scheduled lazily;
            # force it now so a failure surfaces here, not in a later request.
            completed = self._cache_is_sound(cache)
            raise
        finally:
            # The LRU enforces the byte cap on insert (superseded prefixes are
            # dropped first), so a failed request evicts nothing, but for the
            # opening it read and stored on its way.
            if completed and snapshot is not None:
                self._drop_superseded(snapshot[0])
            if completed and key is not None and len(key) > processed + cached:
                self.prompt_cache.insert_cache(self._cache_key, key, cache)
            if completed and snapshot is not None:
                self.prompt_cache.insert_cache(
                    self._cache_key, snapshot[0], snapshot[1], cache_type=snapshot[2])

    def _has_room_beside(self, opening, shared, whole):
        """Whether the conversation's own snapshot, of `whole` tokens, still
        fits under the cap beside this copy of its first `shared`. If not the
        LRU would give up the snapshot for it, and every turn of the
        conversation would start from the opening again."""
        size = sum(layer.nbytes for layer in opening)
        return size * (1 + whole / shared) <= self.prompt_cache.max_bytes

    def _embeddings(self, prompt, cached):
        """What the model takes in place of the tokens after the first
        `cached`, or None when the tokens say it all."""
        return None

    @staticmethod
    def _wants_snapshot(cache, prompt, key):
        """A trimmable cache is cut back to any prefix of the final entry; one
        that cannot be (linear attention keeps a running state) is only reusable
        up to where it was stored. The next turn's history drops the reasoning,
        so it shares the prompt with this one, not the reply. The LRU never
        returns a one-token entry, so a two-token prompt is not worth a copy."""
        from mlx_lm.models.cache import can_trim_prompt_cache
        return len(prompt) > 1 and len(key) > 2 and not can_trim_prompt_cache(cache)

    @staticmethod
    def _still_in_time(deadline, processed, total):
        """mlx-lm reports in after each chunk of the prompt; a prompt that is
        through is left to produce its first token."""
        if processed < total and _past(deadline):
            raise PromptTimeout(processed, total)

    def _prefill_snapshot(self, cache, tokens, step=2048, deadline=None, embeddings=None,
                          span=None):
        """Process `tokens` as mlx_lm's generate_step does (same chunk size,
        same stream, same wired limit) and return a copy of the cache at that
        point. A request that restores the copy goes on in the same chunks as
        the one that made it. `span`: where these tokens start in what is
        being prefilled, and how long that is, for a timeout to report."""
        import mlx.core as mx
        from mlx_lm.generate import generation_stream, wired_limit
        with wired_limit(self.model, [generation_stream]), mx.stream(generation_stream):
            before, total = span or (0, len(tokens))
            for start in range(0, len(tokens), step):
                self._still_in_time(deadline, before + start, total)
                chunk = slice(start, start + step)
                extra = {} if embeddings is None else {"input_embeddings": embeddings[chunk][None]}
                self.model(mx.array(tokens[chunk])[None], cache=cache, **extra)
                mx.eval([c.state for c in cache])
                mx.clear_cache()
        return copy.deepcopy(cache)

    def _drop_superseded(self, key):
        """Before a snapshot at `key` is stored, drop what it makes dead weight:
        the conversation's earlier entries (strict prefixes of key) and the
        replies stored after them that the conversation did not keep (they
        extend one of those prefixes but not key). The opening shared with other
        conversations stays, and so does the previous snapshot:
        a client that forks the history for a side request (a title, a
        suggestion) must not leave the real next turn without a cache.
        Untrimmable entries are never dropped by the LRU itself, so without
        this each turn would be charged again for the whole history before
        it. Uses LRUPromptCache's internals, which both pinned mlx-lm versions
        share."""
        lru = self.prompt_cache
        stored = [(kind, tokens) for kind, queue in lru._lru._lrus.items()
                  for _, tokens in queue]

        def extends(tokens, prefix):
            return len(tokens) > len(prefix) and tokens[:len(prefix)] == prefix

        # A "system" entry is the opening other conversations share: it is
        # not this conversation's to drop, nor are the replies that follow it.
        prefixes = [tokens for kind, tokens in stored
                    if kind != "system" and extends(key, tokens)]
        previous = max((tokens for kind, tokens in stored
                        if kind == "user" and tokens in prefixes), key=len, default=None)
        stale = [tokens for kind, tokens in stored
                 if kind == "assistant" and tokens not in prefixes
                 and tokens[:len(key)] != key
                 and any(extends(tokens, prefix) for prefix in prefixes)]
        for tokens in [t for t in prefixes if t != previous] + stale:
            entry = lru._trie.pop(self._cache_key, tokens)
            lru._n_bytes -= entry.nbytes
            lru._n_bytes_by_type[entry.cache_type] -= entry.nbytes
            lru._lru.remove(self._cache_key, tokens)

    @staticmethod
    def _cache_is_sound(cache):
        try:
            import mlx.core as mx
            mx.eval([c.state for c in cache])
            return True
        except Exception:
            return False

    def decode_token(self, token_id: int) -> str:
        return self.tokenizer.decode([token_id])


_ORIENTATION = 0x0112  # the EXIF tag


def _is_refusal(exc):
    """A chat template turning the conversation down (its raise_exception)."""
    jinja = sys.modules.get("jinja2")
    return jinja is not None and isinstance(exc, jinja.TemplateError)


def _image_files(messages):
    return [part["image_url"]["url"] for message in messages
            if isinstance(message.get("content"), list)
            for part in message["content"] if part.get("type") == "image_url"]


def _fitted(height, width, max_pixels, block=1):
    """(height, width) scaled down until the image has at most max_pixels
    and takes no more blocks than a square image of max_pixels does. The
    model pads an image to whole blocks (one token each), so a sliver of
    few pixels can cost as much as a far larger image."""
    if not max_pixels:
        return height, width
    most = math.ceil(math.sqrt(max_pixels) / block) ** 2

    def fits(high, wide):
        return (high * wide <= max_pixels
                and math.ceil(high / block) * math.ceil(wide / block) <= most)

    scale = min(1.0, math.sqrt(max_pixels / (height * width)))
    while not fits(high := max(1, int(height * scale)), wide := max(1, int(width * scale))):
        scale *= 0.97  # a side rounded up to 1, or to a whole block: a little smaller
    return high, wide


def _upright_fitted(file, max_pixels, block=1):
    """What the model's reader should open: the file itself, or a PNG in
    memory when the picture must first be turned upright (a camera stores
    its rotation beside the pixels, and the reader ignores it) or scaled
    down (see _fitted). Scaling here keeps a huge image cheap: the reader
    decodes and composites whatever it is given at full size."""
    from PIL import Image, ImageOps
    with Image.open(file) as image:
        turned = image.getexif().get(_ORIENTATION, 1) in range(2, 9)
        if turned:
            image = ImageOps.exif_transpose(image)
        high, wide = _fitted(image.height, image.width, max_pixels, block)
        if not turned and (high, wide) == (image.height, image.width):
            return file
        image = image.convert("RGBA" if image.has_transparency_data else "RGB")
        if (high, wide) != (image.height, image.width):
            image = image.resize((wide, high), Image.LANCZOS)
        buffer = io.BytesIO()
        image.save(buffer, "PNG", compress_level=1)
    buffer.seek(0)
    return buffer


def _image_id(image):
    """A negative number no token has, the same for the same pixels."""
    digest = hashlib.sha256(repr(image.shape).encode() + image.tobytes())
    return -1 - int(digest.hexdigest()[:15], 16)


def _image_prompt(tokens, placeholder, images, pixel_values):
    """An ImagePrompt from the tokens of a prompt whose images the processor
    has written out as runs of the placeholder token, one run per image."""
    ids, pixels = (_image_id(image) for image in images), iter(pixel_values)
    key, spans = list(tokens), []
    for i, token in enumerate(tokens):
        if token != placeholder:
            continue
        if i == 0 or tokens[i - 1] != placeholder:
            spans.append([i, i, next(pixels)])
            image_id = next(ids)
        key[i], spans[-1][1] = image_id, i + 1
    if len(spans) != len(images):  # the rows would go to the wrong tokens, silently
        raise RuntimeError(f"{len(images)} images, but {len(spans)} runs of image tokens")
    return ImagePrompt(tokens, key, [tuple(span) for span in spans])


class InklingRunner(TextRunner):
    """Inkling 2 (mlx-lm's inkling2 model): its own effort setting, message
    format and image processor."""

    content_parts = True     # its template places a message's images itself
    max_image_pixels = None  # the engine's setting: a costlier image is scaled down

    def __init__(self, model, tokenizer, processor=None):
        super().__init__(model, tokenizer)
        self.processor = processor  # None: a checkpoint converted without its vision encoder

    @property
    def supports_images(self):
        return self.processor is not None

    def template(self, messages, num_images=0, tools=None, thinking=None, effort=None):
        kwargs = {"tools": tools} if tools else {}
        if effort is None and thinking is False:
            effort = "none"
        if effort is not None:
            kwargs["reasoning_effort"] = effort
        return self._mark_shared(
            self._tokens(messages, kwargs), messages, kwargs,
            lambda messages: self._render(messages, tokenize=True, **kwargs))

    def _tokens(self, messages, kwargs):
        files = _image_files(messages)
        if not files:
            return self._render(messages, tokenize=True, **kwargs)
        images = [self._load_image(n, file) for n, file in enumerate(files, 1)]
        text = self._render(messages, tokenize=False, **kwargs)
        try:
            text, media = self.processor(text, images=images)
        except ValueError as exc:  # a placeholder typed into the text: counts differ
            raise PromptError(str(exc)) from None
        return _image_prompt(
            self.tokenizer.encode(text, add_special_tokens=False),
            self.tokenizer.convert_tokens_to_ids(self.processor.image_token),
            images, media["pixel_values"])

    def _render(self, messages, **kwargs):
        try:
            return self.tokenizer.apply_chat_template(
                messages, add_generation_prompt=True, **kwargs)
        except Exception as exc:
            if not _is_refusal(exc):
                raise
            raise PromptError(str(exc)) from None

    def _load_image(self, number, file):
        from mlx_lm.processors import load_image
        try:
            return load_image(self.processor, _upright_fitted(
                file, self.max_image_pixels, getattr(self.processor, "block_size", 1)))
        except MemoryError:  # ours to answer for, not the client's image
            raise
        except Exception as exc:  # the reader's own words would name our temporary file
            raise PromptError(
                f"image {number} could not be read ({type(exc).__name__})") from None

    def _embeddings(self, prompt, cached):
        """Embeddings of the tokens after the first `cached`, with the image
        rows in place of the placeholders. Only images with tokens still to
        process are encoded, from their first token on."""
        pending = [image for image in getattr(prompt, "images", ()) if image[1] > cached]
        if not pending:
            return None
        import mlx.core as mx
        start = min(cached, pending[0][0])
        rows = self.model.embed_inputs(
            mx.array(prompt[start:]), pixel_values=[pixels for _, _, pixels in pending])
        rows = rows[cached - start:]
        mx.eval(rows)  # the prefill runs on another stream: compute the vision rows first
        return rows

    def output_parser(self):
        from .inkling import InklingParser
        return InklingParser()


def _quiet_libraries():
    # Load-time advisories the user can't act on (unknown custom model_type,
    # tokenizer-regex heuristics); the pack runtimes own those choices.
    try:
        from transformers.utils import logging as hf_logging
        hf_logging.set_verbosity_error()
    except Exception:
        pass


def load_runner(model_dir):
    runner = _load_runner(Path(model_dir))
    if not isinstance(runner, InklingRunner):  # its parser already writes Qwen XML
        runner.tool_format = detect_format(model_dir)
    return runner


def _load_runner(model_dir):
    _quiet_libraries()
    cfg_path = model_dir / "config.json"
    cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
    model_type = cfg.get("model_type", "")

    if model_type.startswith("prism_") and (model_dir / "runtime").is_dir():
        sys.path.insert(0, str(model_dir / "runtime"))
        if cfg.get("components", {}).get("vision"):
            from vision_artifact import chat_config, load_vl_model
            model, processor, config = load_vl_model(model_dir)
            return VLMRunner(model, processor, chat_config(config))
        from artifact import load_model
        from mlx_lm.utils import load_tokenizer
        model, _ = load_model(model_dir)
        return TextRunner(model, load_tokenizer(model_dir))

    from .inkling import is_inkling
    if is_inkling(model_type):
        # mlx-vlm does not know it (and says so loudly): mlx-lm's own model, text in, text out
        from mlx_lm import load as lm_load
        from mlx_lm.processors import load_processor
        model, tokenizer = lm_load(str(model_dir))
        return InklingRunner(model, tokenizer, load_processor(cfg))

    def _short(e, n=180):
        s = " ".join(str(e).split())
        return s[:n] + ("…" if len(s) > n else "")

    try:
        from mlx_vlm import load as vlm_load
        from mlx_vlm.utils import load_config
        model, processor = vlm_load(str(model_dir))
        return VLMRunner(model, processor, load_config(str(model_dir)))
    except Exception as vlm_err:
        try:
            from mlx_lm import load as lm_load
            model, tokenizer = lm_load(str(model_dir))
            return TextRunner(model, tokenizer)
        except Exception as lm_err:
            raise RuntimeError(
                f"cannot load '{model_dir.name}' with the installed MLX stack\n"
                f"  mlx-vlm: {_short(vlm_err)}\n"
                f"  mlx-lm:  {_short(lm_err)}\n"
                f"  -> the model may need a newer mlx-vlm/mlx-lm; try updating mlxh"
            ) from None
