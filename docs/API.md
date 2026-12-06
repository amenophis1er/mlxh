# mlxh serve — REST API reference

`mlxh serve` starts a model manager on `http://127.0.0.1:1060` (configurable
via `port`/`host`). The request `model` selects an installed model whose worker
loads on demand. `mlxh serve <model>` remains fixed-model mode. Authentication:
none — any bearer token / API key is
accepted. The server binds to localhost by default and must not be exposed
beyond it as-is.

Three client dialects are served side by side:

| Dialect | Endpoints | Typical clients |
|---|---|---|
| OpenAI chat | `POST /v1/chat/completions`, `GET /v1/models` | OpenAI SDKs, LangChain, most tooling |
| OpenAI Responses | `POST /v1/responses` | Codex (modern versions speak only this) |
| Anthropic | `POST /v1/messages`, `POST /v1/messages/count_tokens` | Anthropic SDKs, Claude Code |

Plus `GET /mlxh/info` (mlxh-specific).

Browser clients: the server answers CORS checks, preflight requests
included, for the origins `cors_origins` names. By default those are browser
extensions and pages served from this machine. A preflight from any other
origin gets a **403**; its other requests run, and the browser keeps the
answer from the page.

## Execution model

Each worker runs one generation at a time (no continuous batching). Further
requests for that model queue, up to `max_queued`; beyond that the worker
answers **503**. Different workers run independently and may execute
concurrently.
A streaming request is stopped when its client disconnects; one that is not
streamed runs to completion once started.
With `prompt_cache` on (default), a request skips the tokens it shares with an
earlier one that is still cached: the next turn of a conversation, and a new
conversation whose prompt starts like an earlier one's. For a model whose
cache cannot be cut back (Inkling 2), what a new conversation reuses is the
opening that its chat template renders the same whatever the first message
says: as a rule the system text and the tools, which must then be the same
to the token, and for a template that writes the reasoning setting there
(Inkling 2 does) the same setting too. An opening of fewer than 64 tokens is
not kept. `usage` reports the tokens skipped as cached.
Models that also take images are served through mlx-vlm, which keeps its own
cache and may decline to keep or restore one when free memory is short: the
request then reads its whole prompt again. The worker log says so (`[apc]
prompt cache short of memory in this request`), and `mlxh status` counts it
as `refused` in the PROMPT CACHE column, beside the size of what is kept.
mlx-vlm does not count every such case: a cache that stays at 0.0 GB after
long prompts has kept nothing either.

Server-side limits (see README "Server controls"):

- `max_tokens` is clamped to `max_tokens_cap` (default 16384).
- A prompt longer than the model's limit is rejected with **400** and a
  message naming the size, the limit and why it is what it is. By default
  each model has its own: its context length, or the prompt its cache can
  hold in the memory left after the model loads, whichever is smaller.
  `max_prompt_tokens` replaces it for every model (N), or removes it (-1).
  `GET /mlxh/info` reports the limit in force as `prompt_cap`.
- A generation exceeding `gen_timeout_s` (default 600) is stopped and
  returned as-is. A prompt still being processed at that point has produced
  nothing: it is stopped at its next chunk (2048 tokens) and the request
  fails with **504**.
- MLX memory is capped (default 80% of RAM); allocations beyond it fail the
  request with **500**, not the machine.
- That cap is one budget for all the models a manager has loaded. Idle models
  are unloaded to make room for one that has to load; if the busy ones still
  leave too little, the request fails with **503** and says who holds the
  memory. A request for a model that is already loaded is never refused.

A model's reasoning (`<think>…</think>`, or Inkling's thinking messages) never
appears in the answer text. Each dialect returns it separately: chat
completions as `message.reasoning_content` (and `delta.reasoning_content` when
streaming), Anthropic as a `thinking` block before the text, Responses as a
`reasoning` output item with `reasoning_text` content
(`response.reasoning_text.delta` when streaming). The field or item is left
out when the model did not reason. The `thinking` setting (`auto`/`on`/`off`)
controls whether the model reasons at all.

Anthropic thinking blocks carry a `signature` (a hash of the text) so clients
can send them back; mlxh does not check it, and thinking blocks sent back are
not shown to the model again.

## OpenAI dialect

### POST /v1/chat/completions

Request fields honored: `messages`, `tools`, `max_tokens` (or
`max_completion_tokens`), `temperature`, `top_p`, `stream`,
`reasoning_effort` (see [Reasoning effort](#reasoning-effort)). In manager mode,
`model` must name an installed model (`GET /v1/models` lists available names).
In fixed-model mode the server serves the model it was started with and
ignores the request's `model` field.

Message content may be a string or OpenAI content parts. Image parts are
supported when the model has a vision tower:

```json
{"type": "image_url", "image_url": {"url": "data:image/png;base64,…"}}
```

A local file path is also accepted as the `url` (localhost server, local
files).

A tool result may carry images too: a `tool` message whose content is a
list of parts, an Anthropic `tool_result` with `image` blocks, or a Responses
`function_call_output` whose `output` lists `input_image` items.

Inkling 2 takes an image wherever its template allows one: in user messages
and in tool results, each at its place among the text parts. It reads images
at their own size, one token per 40×40-pixel block the image covers, so the
image counts toward the prompt limit. An image with more than
`max_image_pixels` (2048×2048 by default, about 2,700 tokens), or one that
would cost more tokens than a square image of that size, is scaled down
first, and a photo whose EXIF says it was taken sideways is turned upright.
An image in a system or assistant message, an image that cannot be read, and
audio parts (`input_audio`) are a 400 for this model. Other models ignore
audio parts.

Tool calling is symmetric with OpenAI: send `tools` (function specs), get
back `tool_calls` with `finish_reason: "tool_calls"`; return results as
`role: "tool"` messages. The server never executes tools. `tool_choice` is
not enforced (the model decides).

Each model family writes calls its own way; mlxh picks the parser from the
model's chat template when it loads (the worker log says which):

| Format | Written as | Models |
|---|---|---|
| `qwen_xml` (default) | `<tool_call><function=NAME><parameter=KEY>…</parameter></function></tool_call>` | Qwen3.5, Qwen 4, Bonsai, Inkling 2 |
| `gemma4` | `<\|tool_call>call:NAME{key:<\|"\|>text<\|"\|>,n:3}<tool_call\|>` | Gemma 4 |
| `hermes` | `<tool_call>{"name": NAME, "arguments": {…}}</tool_call>` | Qwen2.5, Hermes |

Argument values come back as the model wrote them: a Gemma 4 or Hermes
string that looks like a number stays a string. A call that does not parse
is returned as text, and so is everything after it: text inside a broken
call is never read as a call of its own. A family with none of these
markers in its template is read as `qwen_xml`.

Gemma 4's template has no place for text an assistant wrote before its tool
call, so that text is left out when the conversation is sent back to the
model.

Streaming is standard SSE `chat.completion.chunk` events ending with
`data: [DONE]`; the final chunk carries `usage`. When `tools` are present the
answer is buffered and delivered once parseable (a tool call must be read
whole); reasoning still streams as it is generated. Comment lines (`: ping`)
are emitted every 15s while the model is
still processing the prompt — SSE-legal, ignored by clients.

```bash
curl http://localhost:1060/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"hi"}],"max_tokens":100}'
```

```python
from openai import OpenAI
client = OpenAI(base_url="http://localhost:1060/v1", api_key="mlxh")
r = client.chat.completions.create(model="local", stream=True,
    messages=[{"role": "user", "content": "hi"}])
```

#### Token log-probabilities

Non-streaming chat completions can return full-vocabulary token
log-probabilities. This supports targeted-readout clients such as OpenJev.

| Field | Type | Behavior |
|---|---|---|
| `logprobs` | boolean | Include per-generated-token log-probabilities. |
| `top_logprobs` | integer, 0–128 | Include the top-k tokens from the full vocabulary. |
| `logprob_token_ids` | integer array | Also include these exact token IDs at every position. |
| `return_tokens_as_token_ids` | boolean | Return `token_id:N` labels instead of decoded strings. |
| `allowed_token_ids` | integer array | Accepted and validated for vLLM helper compatibility, but does not constrain sampling. |
| `chat_template_kwargs.enable_thinking` | boolean | Override the server's `thinking` setting for this request. |

`top_logprobs` is the descending union of the full-vocabulary top-k and all
requested `logprob_token_ids`, without renormalization. `allowed_token_ids`
is deliberately ignored because it affects vLLM sampling, while targeted
readout uses the unmasked scores. Normalization is computed in float32 even
when model logits are BF16. Streaming with `logprobs: true` returns **400**.

```json
{
  "choices": [{
    "message": {"role": "assistant", "content": "A"},
    "logprobs": {
      "content": [{
        "token": "A",
        "logprob": -0.0213,
        "bytes": [65],
        "top_logprobs": [
          {"token": "A", "logprob": -0.0213, "bytes": [65]},
          {"token": "C", "logprob": -4.11, "bytes": [67]}
        ]
      }]
    },
    "finish_reason": "stop"
  }]
}
```

Without `logprobs: true`, each choice contains `"logprobs": null`. With
`return_tokens_as_token_ids: true`, every token is formatted as
`token_id:N` and `bytes` is `null`. Otherwise, `bytes` is the UTF-8 encoding
of the decoded token; byte-fallback tokens may decode as U+FFFD, so this field
is best-effort. Log-probabilities describe raw generated tokens: tool-call
parsing and thinking suppression can rewrite the visible response afterward.
Use `chat_template_kwargs: {"enable_thinking": false}` when token/text
alignment matters.

### GET /v1/models

One entry: the loaded model, `id` = its mlxh name.

### POST /v1/responses

The OpenAI Responses API subset Codex needs. Honored: `instructions`,
`input` (string, or items: `message` with `input_text`/`input_image`/
`output_text` content, `function_call`, `function_call_output`), flat
`tools` (function type), `max_output_tokens`, `temperature`, `top_p`,
`stream`, `reasoning.effort` (same values as `reasoning_effort`).
Reasoning items are skipped.

Output items are `reasoning` (with `reasoning_text` content, when the model
reasoned), `message` (with `output_text` content) and `function_call`.
Streaming follows the Responses event protocol: `response.created`,
`response.output_item.added`, `response.content_part.added`,
`response.reasoning_text.delta` / `.done`, `response.output_text.delta` /
`.done`, `response.content_part.done`, `response.output_item.done`,
`response.completed` — with `: ping` comment keepalives during prompt
processing, and `response.failed` on errors.

### Reasoning effort

`reasoning_effort` (chat completions) and `reasoning.effort` (Responses)
take `none`, `minimal`, `low`, `medium`, `high`, `xhigh` or `max`; anything
else is a **400**. Anthropic `thinking` maps onto the same levels:

| `thinking` | Level |
|---|---|
| `{"type": "disabled"}` | `none` |
| `{"type": "enabled", "budget_tokens": N}`, N < 4096 | `low` |
| same, 4096 ≤ N < 16384 | `medium` |
| same, N ≥ 16384 | `high` |
| `{"type": "adaptive"}` or absent | the server's `thinking` setting |

Also a **400**: `reasoning` or `thinking` that is not an object, a
`thinking.type` other than the three above, and `enabled` without a positive
integer `budget_tokens`.

Inkling 2 receives the level as its template's `reasoning_effort`. Other
models only switch reasoning: `none` turns it off, any other level on. A
level in the request wins over `chat_template_kwargs.enable_thinking` and
over the server's `thinking` setting. That includes agent clients that send
the field on their own: Claude Code's `thinking` block and Codex's
`reasoning.effort` now decide, where the server's setting used to.

## Anthropic dialect

### POST /v1/messages

Request fields honored: `system` (string or text blocks), `messages` with
content blocks (`text`, `image` base64 source, `tool_use`, `tool_result`),
`tools` (`name`/`description`/`input_schema`), `max_tokens`, `temperature`,
`top_p`, `stream`, `thinking` (see [Reasoning effort](#reasoning-effort)).
System-role messages appearing mid-conversation (agent
"system reminders") are demoted to user messages rather than rejected.

Responses are Anthropic message objects: `content` blocks (`thinking`,
`text`, `tool_use`), `stop_reason` (`end_turn` / `max_tokens` / `tool_use`),
`usage` with `input_tokens`/`output_tokens` and `cache_read_input_tokens`
(prompt tokens the prefix cache supplied, not counted in `input_tokens`).

Streaming follows the Anthropic event protocol: `message_start` (emitted
immediately), `content_block_start` / `content_block_delta`
(`thinking_delta`, `signature_delta`, `text_delta`, `input_json_delta`) /
`content_block_stop`, `message_delta`
(with `stop_reason` and usage), `message_stop` — with `ping` events every
15s during prompt processing so agent clients don't mistake a slow model for
a dead network. Errors mid-stream arrive as an `error` event.

```python
import anthropic
client = anthropic.Anthropic(base_url="http://localhost:1060", api_key="mlxh")
r = client.messages.create(model="local", max_tokens=100,
    messages=[{"role": "user", "content": "hi"}])
```

### POST /v1/messages/count_tokens

Returns `{"input_tokens": N}` — a character-based estimate (length/4), good
enough for context budgeting, not exact.

## mlxh

### GET /mlxh/info

```bash
curl -s http://127.0.0.1:1060/mlxh/info | jq .
```

Returns the configuration and live diagnostics of this local server process:

```json
{
  "model": "bonsai2",
  "settings": {"max_queued": 4, "max_tokens_cap": 16384},
  "capabilities": {"images": true, "chat_protocol": 1},
  "mlx": {
    "active_memory_bytes": 13200000000,
    "cache_memory_bytes": 1200000000,
    "last_peak_memory_bytes": 13900000000
  },
  "memory": {"limit_bytes": 54975581388, "ceiling_bytes": 54975581388},
  "runtime": {
    "engine_version": 1,
    "uptime_s": 3601,
    "pid": 12345,
    "ready": true,
    "busy": false,
    "queue_depth": 0,
    "requests": 42,
    "prompt_tokens": 98304,
    "tokens_generated": 183456,
    "mlx_version": "0.32.0",
    "current_request": null,
    "last_request": {
      "source": "chat",
      "duration_s": 4.8,
      "prompt_tokens": 230,
      "output_tokens": 91,
      "outcome": "completed"
    }
  }
}
```

Memory values are exact byte counts. `queue_depth` counts pending work, not the
active generation; `busy` reports that separately. `last_peak_memory_bytes` is
the stable peak snapshot from the last finished generation attempt (or model
load before the first request). `memory.limit_bytes` is the limit this worker
was given, and `memory.ceiling_bytes` the most it plans to use: less than the
limit when its context length ends before its memory does. Config edits after startup are not reflected
until restart. `mlxh status` presents this endpoint as a table and `mlxh status
--json` adds the locally discovered `port` to the payload.

`current_request` identifies live work and includes its source and elapsed
time; `last_request` is a single completion/failure/timeout/cancellation
snapshot, not retained history. The version and capability fields are used by
the terminal client to reject an old server cleanly.

`POST /mlxh/generate` and `DELETE /mlxh/requests/{id}` are versioned,
localhost-only implementation details used by `mlxh chat`; they are not public
compatibility endpoints. The private request body is capped at 36 MiB before
JSON parsing, and decoded images are capped at 25 MiB each.

## Not implemented

`n > 1`, streaming logprobs, `response_format`/JSON mode, enforced `tool_choice`,
`stop` sequences, embeddings, audio/video input, reasoning summaries
(Responses `summary` is always empty). Manager mode routes supported
chat, Responses, Anthropic, and image endpoints by request model; fixed-model
mode continues to ignore request model selection.

## Image generation

An image-model server supports `POST /v1/images/generations` with the OpenAI
base64 response shape. Klein edit-capable servers also support
`POST /v1/images/edits` with multipart image references. See
[image generation and editing](IMAGES.md) for installation, supported fields,
SDK/CLI examples, limits, capabilities, and cancellation behavior.
