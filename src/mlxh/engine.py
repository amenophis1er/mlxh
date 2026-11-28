"""Single instrumented inference engine shared by every mlxh transport."""

from __future__ import annotations

import base64
import importlib.metadata
import json
import math
import os
import queue
import tempfile
import threading
import time
import traceback
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from .images import ImageEditRequest, ImageGenerationRequest

from . import prompt_cap
from .loader import PromptError, PromptTimeout, load_runner
from .toolcalls import QWEN_XML

MAX_DECODED_IMAGE = 25 * 1024 * 1024
AUDIO_PARTS = ("input_audio", "audio", "audio_url")


def _unlink(paths):
    for path in paths:
        Path(path).unlink(missing_ok=True)


class EngineError(Exception):
    def __init__(self, status_code: int, detail: str):
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


@dataclass
class LogprobsOptions:
    top: int = 0
    ids: list[int] = field(default_factory=list)
    allowed: list[int] = field(default_factory=list)
    as_ids: bool = False


@dataclass
class GenerationRequest:
    messages: list[dict]
    source: str
    max_tokens: int = 1024
    tools: list[dict] | None = None
    temperature: float | None = None
    top_p: float | None = None
    thinking: bool | None = None
    reasoning_effort: str | None = None  # reasoning.LEVELS; agrees with thinking
    logprobs: LogprobsOptions | None = None


@dataclass
class GenerationTerminal:
    finish_reason: str
    outcome: str
    prompt_tokens: int
    output_tokens: int
    generation_s: float
    tps: float
    cached_tokens: int = 0


@dataclass
class Job:
    request: GenerationRequest | ImageGenerationRequest | ImageEditRequest
    out: queue.Queue
    request_id: str = field(default_factory=lambda: f"req_{uuid.uuid4().hex[:24]}")
    cancelled: threading.Event = field(default_factory=threading.Event)


class ReasoningParser:
    """Split pre-opened or inline think blocks across arbitrary chunks."""

    def __init__(self, preopened=False):
        self.reasoning = preopened
        self.buffer = ""
        self._trim_answer_newline = False
        self.events = []

    @staticmethod
    def _tag_prefix_tail(text, tag):
        for size in range(min(len(text), len(tag) - 1), 0, -1):
            if tag.startswith(text[-size:]):
                return size
        return 0

    def feed(self, text, final=False):
        self.buffer += text
        answer, reasoning = [], []
        events = []

        def emit(kind, chunk):
            if not chunk:
                return
            if events and events[-1][0] == kind:
                events[-1] = (kind, events[-1][1] + chunk)
            else:
                events.append((kind, chunk))

        def record(kind, chunk):
            if kind == "text" and self._trim_answer_newline:
                chunk = chunk.lstrip("\n")
                if chunk:
                    self._trim_answer_newline = False
            (reasoning if kind == "reasoning" else answer).append(chunk)
            emit(kind, chunk)

        while self.buffer:
            tag = "</think>" if self.reasoning else "<think>"
            index = self.buffer.find(tag)
            if index >= 0:
                chunk, self.buffer = self.buffer[:index], self.buffer[index + len(tag):]
                record("reasoning" if self.reasoning else "text", chunk)
                was_reasoning = self.reasoning
                self.reasoning = not self.reasoning
                if was_reasoning:
                    self._trim_answer_newline = True
                continue
            keep = 0 if final else self._tag_prefix_tail(self.buffer, tag)
            chunk = self.buffer if not keep else self.buffer[:-keep]
            self.buffer = "" if not keep else self.buffer[-keep:]
            if chunk:
                record("reasoning" if self.reasoning else "text", chunk)
            break
        answer_text = "".join(answer)
        self.events = [(kind, chunk) for kind, chunk in events if chunk]
        return answer_text, "".join(reasoning)


class EngineLifecycle:
    """Own one runner, one MLX thread, one queue, and all live statistics."""

    def __init__(self, model_path: str, model_id: str, settings: dict[str, Any],
                 *, exit_on_load_failure=False):
        self.model_path = str(model_path)
        self.model_id = model_id
        self.settings = settings
        self.exit_on_load_failure = exit_on_load_failure
        self.runner = None
        self.prompt_cap = None  # set once the model is loaded
        self.memory_limit_bytes = self._resolve_memory_limit()
        # the most this model plans to use: its limit, or less (see _resolve_prompt_cap)
        self.memory_ceiling_bytes = self.memory_limit_bytes
        self.jobs: queue.Queue[Job] = queue.Queue()
        self.ready = threading.Event()
        self.failed: BaseException | None = None
        self.started = time.monotonic()
        self._stats = {
            "requests": 0,
            "tokens_generated": 0,
            "prompt_tokens": 0,
            "last_peak_memory_bytes": None,
            "busy": False,
            "current_request": None,
            "last_request": None,
        }
        self._stats_lock = threading.Lock()
        self._requests: dict[str, Job] = {}
        self._requests_lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._admission_lock = threading.Lock()

    @property
    def supports_images(self) -> bool:
        return bool(self.runner and self.runner.supports_images)

    @property
    def supports_image_edits(self) -> bool:
        return bool(self.runner and getattr(self.runner, "supports_edits", False))

    def start(self):
        if self._thread and self._thread.is_alive():
            return
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    def wait_ready(self, timeout=300):
        if self.ready.wait(timeout):
            if self.failed:
                raise EngineError(503, f"model failed to load: {self.failed}")
            return
        if self.failed:
            raise EngineError(503, f"model failed to load: {self.failed}")
        raise EngineError(503, "model is still loading")

    def submit(self, request: GenerationRequest | ImageGenerationRequest) -> Job:
        self.wait_ready()
        with self._admission_lock:
            if self.jobs.qsize() >= self.settings["max_queued"]:
                raise EngineError(503, "Server busy: too many queued generations")
            job = Job(request=request, out=queue.Queue())
            with self._requests_lock:
                self._requests[job.request_id] = job
            with self._stats_lock:
                self._stats["requests"] += 1
            self.jobs.put(job)
        return job

    def cancel(self, request_id: str, *, private_only=True, expected_source=None) -> bool:
        with self._requests_lock:
            job = self._requests.get(request_id)
        allowed_source = expected_source or ("chat" if private_only else None)
        if job is None or (allowed_source and job.request.source != allowed_source):
            return False
        job.cancelled.set()
        return True

    def _finish_job(self, job: Job):
        with self._requests_lock:
            self._requests.pop(job.request_id, None)

    def _set(self, key, value):
        with self._stats_lock:
            self._stats[key] = value

    def _resolve_memory_limit(self):
        """Effective MLX memory limit in bytes, or None when disabled (-1)."""
        from .cli import total_ram_bytes
        limit = self.settings["memory_limit_gb"]
        if limit > 0:
            return int(limit * 1e9)
        if limit == 0:
            ram = total_ram_bytes()
            return int(ram * 0.8) if ram else None
        return None

    def _configure_memory(self, mx):
        if self.memory_limit_bytes is not None:
            mx.set_memory_limit(self.memory_limit_bytes)
            note = ("" if self.settings["memory_limit_gb"] > 0
                    else " (auto 80% of RAM; memory_limit_gb overrides, -1 disables)")
            print(f"[mlx] memory limit {self.memory_limit_bytes / 1e9:g} GB{note}", flush=True)
        if self.settings["cache_limit_gb"] > 0:
            mx.set_cache_limit(int(self.settings["cache_limit_gb"] * 1e9))

    def _snapshot_peak(self, mx):
        try:
            self._set("last_peak_memory_bytes", int(mx.get_peak_memory()))
            mx.reset_peak_memory()
        except Exception:
            traceback.print_exc()


class InferenceEngine(EngineLifecycle):
    model_kind = "language"

    def _worker(self):
        try:
            import mlx.core as mx
            self._configure_memory(mx)
            print(f"Loading {self.model_id} from {self.model_path}...", flush=True)
            started = time.perf_counter()
            self.runner = load_runner(self.model_path)
            if hasattr(self.runner, "max_image_pixels"):
                self.runner.max_image_pixels = self.settings.get("max_image_pixels")
            if (self.settings["prompt_cache"]
                    and getattr(self.runner, "supports_cache", False)):
                self._enable_prompt_cache()
            self.prompt_cap = self._resolve_prompt_cap(mx)
            print(f"[prompt] limit {self.prompt_cap.describe()}", flush=True)
            try:
                self._set("last_peak_memory_bytes", int(mx.get_peak_memory()))
                mx.reset_peak_memory()
            except Exception as exc:
                print(f"[mlx] stats error: {exc}", flush=True)
            print(f"Ready in {time.perf_counter() - started:.1f}s "
                  f"(images: {'yes' if self.runner.supports_images else 'no'}, "
                  f"tool calls: {getattr(self.runner, 'tool_format', QWEN_XML).name})",
                  flush=True)
            self.ready.set()
        except BaseException as exc:
            self.failed = exc
            traceback.print_exc()
            self.ready.set()
            if self.exit_on_load_failure:
                os._exit(1)
            return

        while True:
            job = self.jobs.get()
            if job.cancelled.is_set():
                terminal = GenerationTerminal("cancelled", "cancelled", 0, 0, 0.0, 0.0)
                job.out.put(terminal)
                job.out.put(None)
                with self._stats_lock:
                    self._stats["last_request"] = self._last_snapshot(job, terminal)
                self._finish_job(job)
                continue

            started = time.perf_counter()
            last = None
            outcome = "completed"
            finish_reason = "stop"
            self._set("busy", True)
            with self._stats_lock:
                self._stats["current_request"] = {
                    "id": job.request_id,
                    "source": job.request.source,
                    "started_monotonic": time.monotonic(),
                }
            stream = None
            timeout = self.settings["gen_timeout_s"]
            try:
                stream = self._run_generation(
                    job.request, deadline=started + timeout if timeout else None)
                for response in stream:
                    last = response
                    job.out.put(response)
                    if job.cancelled.is_set():
                        outcome, finish_reason = "cancelled", "cancelled"
                        break
                    timeout = self.settings["gen_timeout_s"]
                    if timeout and time.perf_counter() - started > timeout:
                        print(f"[gen] timeout after {timeout}s, stopping", flush=True)
                        outcome, finish_reason = "timed_out", "timeout"
                        break
                else:
                    finish_reason = (getattr(last, "finish_reason", None) or "stop")
            except PromptTimeout as exc:
                outcome, finish_reason = "timed_out", "timeout"
                print(f"[gen] timeout after {timeout}s, still processing the prompt", flush=True)
                job.out.put(self._prompt_timeout_error(exc, timeout))
            except BaseException as exc:
                outcome, finish_reason = "failed", "error"
                job.out.put(exc)
            finally:
                if stream is not None:
                    try:
                        stream.close()
                    except Exception:
                        pass
                duration = time.perf_counter() - started
                prompt_tokens = int(getattr(last, "prompt_tokens", 0) or 0)
                output_tokens = int(getattr(last, "generation_tokens", 0) or 0)
                tps = float(getattr(last, "generation_tps", 0.0) or 0.0)
                terminal = GenerationTerminal(
                    finish_reason, outcome, prompt_tokens, output_tokens, duration, tps,
                    int(getattr(last, "cached_tokens", 0) or 0),
                )
                job.out.put(terminal)
                job.out.put(None)
                with self._stats_lock:
                    self._stats["busy"] = False
                    self._stats["current_request"] = None
                    self._stats["tokens_generated"] += output_tokens
                    self._stats["prompt_tokens"] += prompt_tokens
                    self._stats["last_request"] = self._last_snapshot(job, terminal)
                    try:
                        self._stats["last_peak_memory_bytes"] = int(mx.get_peak_memory())
                    except Exception as exc:
                        print(f"[mlx] stats error: {exc}", flush=True)
                try:
                    mx.reset_peak_memory()
                except Exception as exc:
                    print(f"[mlx] stats error: {exc}", flush=True)
                self._finish_job(job)

    def _prompt_cache_bytes(self):
        """Byte cap for the text prefix cache.

        prompt_cache_gb when set; else 25% of the effective memory limit;
        else (limit disabled) 20% of RAM.
        """
        from .cli import total_ram_bytes
        configured = float(self.settings.get("prompt_cache_gb", 0) or 0)
        if configured > 0:
            return int(configured * 1e9)
        if self.memory_limit_bytes:
            return int(self.memory_limit_bytes * 0.25)
        ram = total_ram_bytes()
        return int(ram * 0.2) if ram else 8 * 10**9

    @staticmethod
    def _prompt_timeout_error(exc, timeout):
        done = (f" after {exc.processed:,} of {exc.total:,} tokens"
                if exc.total else "")
        return EngineError(
            504, f"the prompt was still being processed when gen_timeout_s={timeout}s "
                 f"passed{done}; nothing was generated. Shorten the prompt, or allow "
                 "more time: `mlxh config gen_timeout_s N` (0 = no limit), then restart "
                 "the server.")

    def _resolve_prompt_cap(self, mx):
        """This model's prompt limit (see prompt_cap). Measuring what a token
        costs must never stop a model from loading: without it the limit is
        the context length alone."""
        setting = self.settings["max_prompt_tokens"]
        if setting:
            return prompt_cap.resolve(setting)
        from .cli import total_ram_bytes
        cost = None
        try:
            cost = self.runner.prompt_cost()
        except Exception as exc:
            print(f"[prompt] could not measure the cache: {exc}", flush=True)
        limit = self.memory_limit_bytes or int((total_ram_bytes() or 0) * 0.8)
        active = int(mx.get_active_memory())
        cap = prompt_cap.resolve(
            0, prompt_cap.context_length(self.model_path),
            prompt_cap.memory_tokens(limit, active, cost))
        answer = self.settings["max_tokens_cap"]
        if cap.source == "context" and cap.memory_tokens and answer > 0:
            # its context ends before its memory does: the longest prompt and
            # the longest answer together never fill the limit
            self.memory_ceiling_bytes = min(
                limit, prompt_cap.memory_bytes(cap.tokens + answer, active, cost))
        return cap

    def _enable_prompt_cache(self):
        banner = self.runner.enable_cache(self._prompt_cache_bytes())
        if banner:
            print(banner, flush=True)

    @staticmethod
    def _last_snapshot(job: Job, terminal: GenerationTerminal):
        return {
            "source": job.request.source,
            "duration_s": round(terminal.generation_s, 3),
            "prompt_tokens": terminal.prompt_tokens,
            "output_tokens": terminal.output_tokens,
            "outcome": terminal.outcome,
        }

    def _image_file(self, part, tmp_files):
        """The local file of an image part; a data: URL is written to one."""
        if not self.supports_images:
            raise EngineError(400, "this model does not support images")
        source = part.get("image_url")
        url = source.get("url") if isinstance(source, dict) else source
        if not isinstance(url, str):
            raise EngineError(400, "image_url must be a data: URL or a local file path")
        if url.startswith("data:"):
            try:
                payload = base64.b64decode(url.split(",", 1)[1], validate=True)
            except (IndexError, ValueError):  # ValueError: not base64, or not ASCII
                raise EngineError(400, "Malformed data: image URL") from None
            if len(payload) > MAX_DECODED_IMAGE:
                raise EngineError(413, "image is larger than the 25 MiB limit")
            file = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
            file.write(payload)
            file.close()
            tmp_files.append(file.name)
            return file.name
        if Path(url).is_file():
            return url
        raise EngineError(400, "image_url must be a data: URL or a local file path")

    def _content(self, parts, images, tmp_files):
        """A message's content parts as the runner takes them: their text, or
        (a runner whose template places images itself) the parts in order,
        each image an image_url part naming its local file. Audio reaches
        such a template by type alone, for it to turn down; nothing here
        plays it."""
        texts, kept = [], []
        for part in parts:
            kind = part.get("type")
            if kind == "text":
                texts.append(part.get("text", ""))
                kept.append({"type": "text", "text": texts[-1]})
            elif kind == "image_url":
                images.append(self._image_file(part, tmp_files))
                kept.append({"type": "image_url", "image_url": {"url": images[-1]}})
            elif kind in AUDIO_PARTS:
                kept.append({"type": kind})
        if getattr(self.runner, "content_parts", False) and len(kept) > len(texts):
            return kept
        return "\n".join(texts)

    def _extract_messages(self, raw_messages):
        messages, images, tmp_files = [], [], []
        try:
            for message in raw_messages:
                content = message.get("content", "")
                if isinstance(content, list):
                    content = self._content(content, images, tmp_files)
                normalized = {"role": message.get("role", "user"),
                              "content": content or ""}
                if message.get("tool_calls"):
                    calls = []
                    for call in message["tool_calls"]:
                        function = dict(call.get("function", {}))
                        if isinstance(function.get("arguments"), str):
                            try:
                                function["arguments"] = json.loads(function["arguments"])
                            except json.JSONDecodeError:
                                raise EngineError(
                                    400, "tool_calls arguments must be JSON"
                                ) from None
                        calls.append({**({"id": call["id"]} if call.get("id") else {}),
                                      "function": function})
                    normalized["tool_calls"] = calls
                # which call a tool result answers (templates such as Inkling's name it)
                for key in ("tool_call_id", "name"):
                    if isinstance(message.get(key), str) and message[key]:
                        normalized[key] = message[key]
                messages.append(normalized)
        except BaseException:
            _unlink(tmp_files)
            raise
        return messages, images, tmp_files

    def _run_generation(self, request: GenerationRequest, deadline=None):
        messages, images, tmp_files = self._extract_messages(request.messages)
        max_tokens = request.max_tokens
        if self.settings["max_tokens_cap"]:
            max_tokens = min(max_tokens, self.settings["max_tokens_cap"])
        thinking = request.thinking
        if thinking is None:
            thinking = {"on": True, "off": False}.get(self.settings["thinking"])
        fmt = getattr(self.runner, "tool_format", QWEN_XML)
        try:
            prompt = self.runner.template(
                fmt.prepare_history(messages), num_images=len(images), tools=request.tools,
                thinking=thinking, effort=request.reasoning_effort,
            )
        except PromptError as exc:
            _unlink(tmp_files)
            raise EngineError(400, str(exc)) from None
        except BaseException:
            _unlink(tmp_files)
            raise
        own_parser = getattr(self.runner, "output_parser", None)
        reasoning_parser = own_parser() if own_parser else ReasoningParser(
            isinstance(prompt, str) and prompt.rstrip().endswith("<think>")
        )
        cap = self.prompt_cap or prompt_cap.resolve(self.settings["max_prompt_tokens"])
        if cap.tokens:
            n_prompt = len(prompt) if isinstance(prompt, (list, tuple)) else len(prompt) // 4
            if n_prompt > cap.tokens:
                _unlink(tmp_files)
                raise EngineError(
                    400,
                    f"prompt is ~{n_prompt:,} tokens, over this model's limit of "
                    f"{cap.describe()}. Long prompts grow the KV cache and can exhaust "
                    "unified memory. To override for every model: `mlxh config "
                    f"max_prompt_tokens {n_prompt + 4096}` (-1 = no limit; or serve "
                    "--max-prompt-tokens N), then restart the server.",
                )
        print(f"[gen] start: {len(messages)} msgs, {len(images)} images, "
              f"{len(request.tools or [])} tools, max_tokens={max_tokens}"
              + (f", effort={request.reasoning_effort}" if request.reasoning_effort else ""),
              flush=True)
        started = time.perf_counter()
        last = None
        captured, processors = [], None
        if request.logprobs:
            import mlx.core as mx
            captured, capture = capture_float32_logprobs(mx)
            processors = [capture]
        logged_tokens = 0
        try:
            for response in self.runner.stream(
                prompt, images=images, max_tokens=max_tokens,
                temperature=request.temperature, top_p=request.top_p,
                logits_processors=processors, deadline=deadline,
            ):
                last = response
                answer_text, reasoning_text = reasoning_parser.feed(
                    response.text, final=response.finish_reason is not None
                )
                response.text = answer_text
                response.reasoning_text = reasoning_text
                response.phase_deltas = list(reasoning_parser.events)
                generation_tokens = int(response.generation_tokens)
                is_new = generation_tokens > logged_tokens
                if request.logprobs and is_new:
                    if not captured:
                        raise RuntimeError("model did not expose logits for a generated token")
                    values = captured.pop(0)
                    logged_tokens = generation_tokens
                    if response.finish_reason != "stop":
                        compute_logprobs(response, values, request.logprobs, mx)
                yield response
        finally:
            _unlink(tmp_files)
            done = int(getattr(last, "generation_tokens", 0) or 0)
            cached = int(getattr(last, "cached_tokens", 0) or 0)
            print(f"[gen] end: {done} tokens in {time.perf_counter() - started:.1f}s"
                  f" (prompt {int(getattr(last, 'prompt_tokens', 0) or 0)}, cached {cached})",
                  flush=True)

    def snapshot(self):
        with self._stats_lock:
            stats = dict(self._stats)
            current = stats["current_request"]
            if current:
                current = {
                    "id": current["id"],
                    "source": current["source"],
                    "elapsed_s": round(time.monotonic() - current["started_monotonic"], 3),
                }
        try:
            import mlx.core as mx
            mlx_stats = {
                "active_memory_bytes": int(mx.get_active_memory()),
                "cache_memory_bytes": int(mx.get_cache_memory()),
                "last_peak_memory_bytes": stats["last_peak_memory_bytes"],
            }
            mlx_version = importlib.metadata.version("mlx")
        except Exception:
            mlx_stats = {"active_memory_bytes": None, "cache_memory_bytes": None,
                         "last_peak_memory_bytes": stats["last_peak_memory_bytes"]}
            mlx_version = None
        return {
            "model": self.model_id,
            "model_kind": self.model_kind,
            "settings": self.settings,
            "capabilities": {"images": self.supports_images, "chat_protocol": 1,
                             "image_generation": False,
                             "image_edits": self.supports_image_edits},
            "mlx": mlx_stats,
            "memory": {"limit_bytes": self.memory_limit_bytes,
                       "ceiling_bytes": self.memory_ceiling_bytes},
            "prompt_cache": (self.runner.cache_stats()
                             if getattr(self.runner, "cache_stats", None) else None),
            "prompt_cap": self.prompt_cap.as_dict() if self.prompt_cap else None,
            "runtime": {
                "engine_version": 1,
                "uptime_s": int(time.monotonic() - self.started),
                "pid": os.getpid(),
                "ready": self.ready.is_set() and self.failed is None,
                "busy": stats["busy"],
                "queue_depth": self.jobs.qsize(),
                "requests": stats["requests"],
                "prompt_tokens": stats["prompt_tokens"],
                "tokens_generated": stats["tokens_generated"],
                "mlx_version": mlx_version,
                "current_request": current,
                "last_request": stats["last_request"],
            },
        }


def capture_float32_logprobs(mx):
    captured = []

    def capture(_tokens, logits):
        logits32 = logits.astype(mx.float32)
        normalized = logits32 - mx.logsumexp(logits32, axis=-1, keepdims=True)
        captured.append(normalized.squeeze(0))
        return logits

    return captured, capture


def compute_logprobs(response, logprobs, opts: LogprobsOptions, mx):
    vocab = int(logprobs.shape[-1])
    for field, ids in (("logprob_token_ids", opts.ids),
                       ("allowed_token_ids", opts.allowed)):
        bad = [token_id for token_id in ids if token_id >= vocab]
        if bad:
            raise EngineError(400, f"{field} contains id {bad[0]} outside vocab size {vocab}")
    top_ids = []
    k = min(opts.top, vocab)
    if k:
        indices = mx.argpartition(-logprobs, k - 1)[:k]
        values = logprobs[indices]
        order = mx.argsort(-values)
        top_ids = [int(item) for item in indices[order].tolist()]
    selected = list(dict.fromkeys([*top_ids, *opts.ids]))
    values = [float(value) for value in logprobs[mx.array(selected)].tolist()] if selected else []
    ranked = sorted(zip(selected, values), key=lambda item: item[1], reverse=True)
    selected = [token_id for token_id, _ in ranked]
    values = [value for _, value in ranked]
    if not all(math.isfinite(value) for value in values):
        raise RuntimeError("model returned a non-finite requested logprob")
    token_lp = float(logprobs[int(response.token)].item())
    if not math.isfinite(token_lp):
        raise RuntimeError("model returned a non-finite generated-token logprob")
    response.logprobs_out = (selected, values, token_lp)
