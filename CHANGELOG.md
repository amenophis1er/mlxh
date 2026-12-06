# Changelog

## Unreleased

## v0.2.11 — 2026-12-05

- **Qwen 4 loads**, with text and images (`mlx-community/Qwen4-35B-A3B-4bit`).
  mlx-vlm 0.8.3 knows the model, but not the layout mlx-lm writes its weights
  in, which is how the conversions on Hugging Face are stored: the worker
  stopped while loading. mlxh now installs mlx-vlm 0.8.3 with one change on
  top that reads that layout. The change is still an open pull request
  upstream (Neywa-Labs/mlx-vlm#2909), installed from its git commit, so
  installing mlxh now needs git. mlxh returns to a released mlx-vlm once
  one has it. Nothing else in mlx-vlm differs from 0.8.3.
  Measured on the 4-bit conversion: 32.7 GB loaded, a 13,000-token prompt
  read in 10.5 s, and 1.3 s for another conversation with the same system
  text. Reasoning is on or off: the levels in between that the model knows
  are not passed on. Its prompt cache has the limits of the other models
  served through mlx-vlm (see docs/API.md).

## v0.2.10 — 2026-12-04

- **Models that also take images keep their prompt cache when memory is not
  plentiful** (Bonsai 2 and 2.5, and other models whose cache cannot be cut
  back). mlx-vlm 0.7.1 priced such a cache by the most expensive token it had
  seen, and a short request made every later token look six to ten times
  dearer than it is: with another model loaded, it then dropped its cache at
  the start of every request, and follow-up turns read their whole prompt
  again (30 s and more instead of 1 to 3). mlxh now uses mlx-vlm 0.8.3,
  which counts the fixed part of a cache apart from the part that grows.
- **A cache refused for want of memory is no longer silent** on those
  models: the worker log says so, and `mlxh status` counts it (`refused`) and
  shows the size of the cache and its hits, as it does for text models.
- Requests are answered as before on those models: one that sets no
  temperature still gets the same answer every time, and reasoning stays off
  unless asked for. (mlx-vlm 0.8 would otherwise take both from the model's
  own files.) One thing does change: a model folder that brings its own
  Python file for its architecture (`model_file` in its config.json) is no
  longer loaded with it, because mlx-vlm stopped running such code unasked.

## v0.2.9 — 2026-12-04

- **A new conversation reuses the system text and tools of an earlier one**
  on models whose cache cannot be cut back (Inkling 2). Such a cache is only
  reusable where a copy of it was stored, and the only copy was at the end
  of each prompt, so two conversations with the same system prompt shared
  nothing: an agent that starts a conversation per task read its whole
  prompt again every time. A copy is now also kept where the part that
  conversations share ends, found from the chat template's own output. The
  cache gives it up after the replies and snapshots of single conversations,
  unless such openings outnumber them. Models whose cache can be cut back
  already did this and are unchanged.
  Measured on Inkling 2 Mini with a 12,400-token system prompt: the first
  turn of a second conversation went from 12.8 s to 0.4 s.

## v0.2.8 — 2026-11-28

- **Browser clients work**: a browser extension, or a page served from this
  machine, could send a request and then not read the answer, because the
  server never answered the browser's CORS check; clients showed it as a
  network error. The server now names those origins in its replies and
  answers preflight requests. Other websites still cannot read answers.
  The new `cors_origins` setting (or `mlxh serve --cors-origins`) chooses
  who can: `local` (the default), `*`, `off`, or exact origins.

## v0.2.7 — 2026-11-28

- **One memory budget for all loaded models**: each model worker used to
  plan on 80% of RAM for itself, so two loaded models planned on more than
  the machine has, and MLX memory cannot be swapped: the machine froze.
  `memory_limit_gb` is now the budget for every model the manager has
  loaded, and what they plan to use never adds up to more than it. A model
  that has to load gets what the others' plans leave and works out its
  prompt limit from that; idle models are unloaded to make room, the
  longest idle first; if the busy ones still leave too little, the request
  gets a 503 naming who holds the memory. A loaded model always runs. A
  large model plans on the whole budget, so loading another unloads it; a
  model whose context ends before its memory does plans on less and, once
  the manager has seen that, stays loaded beside others. A model alone gets
  the limit it always had. `-1` turns the budget off. Not covered: a second
  mlxh server or another app using the GPU.

## v0.2.6 — 2026-11-28

- **A long tool call no longer looks like a dead connection**: while the
  model writes a tool call, a stream has nothing to send, and keep-alives
  only went out when the model itself was idle. A file of a few thousand
  tokens meant minutes of silence, so agent clients dropped the connection
  (pi after 300 seconds: `UND_ERR_BODY_TIMEOUT`) and sent the same request
  again, in a loop. A stream now sends a keep-alive whenever it has been
  silent for 15 seconds, on chat completions, Responses and Anthropic.
- **A streamed request stops when its client leaves**: generation used to
  run to its end with nobody listening, and the client's retry waited
  behind it. It is now cancelled within about 15 seconds.

## v0.2.5 — 2026-11-28

- **Inkling 2 reads images**: `image_url` parts (chat completions), `image`
  blocks (Anthropic) and `input_image` (Responses) now reach Inkling 2's
  vision encoder, in user messages and in tool results, at their place among
  the text. `mlxh chat` offers `/image` for it. An image costs one token per
  40×40-pixel block it covers and counts toward the prompt limit. One that
  has more than `max_image_pixels`, or would cost more tokens than a square
  image of that size (a long sliver), is scaled down first; a photo stored
  sideways with its rotation in EXIF is turned upright. The prompt cache
  tells two images of the same size apart, and a follow-up turn only encodes
  images it has not processed yet. For this model an audio part, an image in
  a system or assistant message, and an image that cannot be read are a 400
  saying so; before, an image was a 400 and audio was ignored. A checkpoint
  converted without its vision encoder still answers images with a 400.
- **Images in tool results on the Anthropic and Responses APIs**: an `image`
  block inside a `tool_result`, and an `input_image` inside a
  `function_call_output`, now reach the model, for every model that takes
  images. Before, Anthropic dropped the image and Responses pasted its
  base64 into the prompt as text. Chat completions already carried them.
- **Tool results on the Anthropic and Responses APIs name their call**: the
  `tool_use_id` / `call_id` of a result is now passed on to the model's
  template, as chat completions already did. Gemma 4 cannot write a tool
  result without it, so sending one back on either API was a 500 since
  v0.2.3 gave it tool calls; Inkling 2 now sees which call a result answers.
- A malformed image part (`image_url` missing, null or not text, base64 that
  is not ASCII) is a 400, not a 500. `image_url` may also be given as a
  plain string.
- A request that fails while its prompt is built (over the limit, or any
  other error) no longer leaves its decoded images behind in the temporary
  directory.

## v0.2.4 — 2026-11-27

- **Prompt limit per model**: the fixed 8192-token cap is gone. Each model
  now gets its own limit when it loads: its context length, or the prompt
  its cache can hold in the memory left under `memory_limit_gb`, whichever
  is smaller. What a token costs is read off the model's real cache, so
  models that keep most layers in a sliding window (Inkling 2, Gemma 4) get
  the room they actually have. The 400 for an oversized prompt says which of
  the two applied; `mlxh status` and `/mlxh/info` (`prompt_cap`) show the
  limit. `max_prompt_tokens` now means 0 = per model (the default), N = that
  limit for every model, -1 = off. Existing config files are read as they
  were meant: a stored 8192 (the old default, which every saved file
  carries) becomes per model, a stored 0 (the old "off") becomes -1, and any
  other value stays the limit for every model. `--max-prompt-tokens 0` on
  the command line now means per model, not off.
- **`gen_timeout_s` now covers prompt processing**: a prompt still being
  processed when the timeout passes is stopped at its next 2048-token chunk
  and the request fails with a 504 that says how far it got. Before, the
  whole prompt was processed, however long it took, and the request was cut
  after its first token.

## v0.2.3 — 2026-11-27

- **Prompt cache across agent turns**: a cache that cannot be trimmed
  (Inkling 2, Qwen 3.5-style hybrids loaded through mlx-lm) is also kept as
  it stood at the end of each prompt, so the next turn reuses everything up
  to the end of the previous prompt even though clients send the history
  back without the model's reasoning. A conversation keeps its two latest
  snapshots and its latest reply; older ones and the replies its history
  dropped are removed, so the cap is not charged again for the same turns,
  and a side request that forks the history does not cost the next turn its
  cache. `prompt_cache_gb` counts stored entries; a request in flight holds
  up to two more copies of its own context. Trimmable caches are unchanged.
- **Cached tokens in usage**: `prompt_tokens_details.cached_tokens` on chat
  completions, `input_tokens_details.cached_tokens` on Responses, and
  `cache_read_input_tokens` on Anthropic messages (whose `input_tokens` now
  leaves them out, as Anthropic's does; `cache_creation_input_tokens` is
  always 0). `mlxh status` shows each resident worker's prompt cache.
- **Reasoning effort per request**: chat completions `reasoning_effort`,
  Responses `reasoning.effort` (`none` … `high`, plus `xhigh`/`max`) and
  Anthropic `thinking` (`disabled`, or `enabled` with `budget_tokens`: under
  4096 is `low`, under 16384 `medium`, else `high`). Inkling 2 gets the level
  in its template; other models switch thinking off for `none` and on
  otherwise. The request wins over `enable_thinking` and the `thinking`
  setting; unknown values are a 400. Behaviour change: agent clients that
  send these fields unasked (Claude Code's `thinking`, Codex's
  `reasoning.effort`) now override `thinking off`/`on` on the server, where
  the fields were ignored before.
- **Reasoning in API responses**: the model's reasoning, which was dropped,
  now comes back beside the answer: `reasoning_content` on chat completions
  (message and stream deltas), a signed `thinking` block on Anthropic, and a
  `reasoning` output item on Responses. Answer text stays free of reasoning,
  and streamed text still stops at a tool call.
- Stream fixes that came with it. Responses streaming held back the last 11
  characters of every answer (all of a short one such as `Paris`) and never
  sent them as deltas; streamed text now waits only for a tail that could
  still become a tool call. Its `output_item.done` ids match the ones
  streamed. On Anthropic and Responses streams, a tool call that does not
  parse and any text after a tool call are now sent as text, as the
  non-streaming responses have them. `mlxh chat` no longer drops characters
  from an answer that starts with whitespace.
- **Tool calls for Gemma 4 and Hermes-style models**: the tool-call parser is
  now chosen per model from its chat template at load: Qwen XML (the default,
  unchanged), Gemma 4's `<|tool_call>call:NAME{…}<tool_call|>`, and Hermes
  JSON `<tool_call>{"name": …, "arguments": …}</tool_call>`, including the
  doubled brace and missing closing tag Qwen2.5 writes. Streamed text stops
  at each format's own marker, and values round-trip exactly (a quoted
  `"3"` stays a string). A call that cannot be read is returned as text
  along with what follows it, so text quoted inside a call's arguments is
  never run as a call. `mlxh chat --tools` now sends each tool result with
  its call's id and name, which Gemma's template needs to label them.

## v0.2.2 — 2026-11-25

- **Inkling 2 Mini** (`mlx-community/Inkling-2-Mini-4bit`): served from its own
  runtime, `mlxh inkling install` (offered on `mlxh pull`), with mlx-lm pinned
  to the reviewed commit of ml-explore/mlx-lm#2086. mlxh's own environment stays
  on mlx-lm 0.31.3, because newer mlx-lm moves the classes the Prism (Bonsai)
  packs import. Inkling's tagged messages map onto mlxh's reasoning split and
  tool calls; thinking `off` asks for no effort. Text only for now; the
  `-oQ4e-mtp` packing does not load with that commit. Its prompt cache cannot
  be trimmed, so only a strict prefix is reused across turns.
- The image runtime's installer is now shared by both optional runtimes;
  `mlxh update` refreshes each one present.

## v0.2.1 — 2026-11-11

- **Prefix cache for text-only models**: `TextRunner` (models loaded through
  mlx-lm, including Prism text packs) now reuses the KV cache across requests
  via mlx-lm's `LRUPromptCache`, so agent follow-up turns only process new
  tokens. Bounded by the new `prompt_cache_gb` setting (0 = auto: 25% of the
  memory limit) and 32 entries; `mlxh status` shows entries, size and hits.
  Each response carries `cached_tokens` for the usage-reporting work in #5.
- **Image runtime**: pin Pillow below 13.0, which fails to import on
  Python 3.11 and broke `mlxh images install`; failed staging environments
  (~1.3 GB each) are now removed instead of accumulating.
- **Install/service fixes**: `install.sh` works under macOS bash 3.2 without
  `GITHUB_TOKEN`; `mlxh service restart` waits for launchd to drop the job;
  the manager refuses unknown paths before loading a worker and rejects
  non-numeric `--*-gb` flags up front.
- **CI**: the Apple Silicon job runs on macos-15 (macos-14 was retired).

## v0.2.0 — 2026-09-25

- **Model manager**: `mlxh serve` now starts a model-free API manager that loads
  independent model workers on demand, supports concurrent resident models,
  routes requests by model, and unloads idle workers. Status reports per-model
  worker state and activity. Fixed-model serving remains available with
  `mlxh serve NAME`.
- **Image generation and editing**: install optional image support, pull
  supported image models, and generate from the `mlxh image` interactive CLI
  or OpenAI-compatible Images API. The CLI supports seeds, steps, dimensions,
  output format/directory, local image references, and reference-based edits.
- **API instrumentation**: chat, image, and service requests use the shared
  engine/manager lifecycle and expose consistent request, token, timing,
  queue, and memory diagnostics.
- **Updates**: `mlxh update` / `mlxh upgrade` updates managed and uv-tool
  installations without touching models or configuration, and resynchronizes
  an installed image runtime. `mlxh --version` reports the package version.
- **Targeted logprobs**: non-streaming OpenAI chat completions can return
  full-vocabulary token log-probabilities, including the vLLM-compatible
  targeted-ID fields used by the frozen OpenJev helper.
- **Chat output**: streamed responses now use a live Rich Markdown renderer
  for headings, lists, tables, links, and fenced code blocks; pipes and
  `NO_COLOR` still receive plain output. The response footer includes total
  wall-clock execution time alongside output tokens and generation speed.
- **Chat input**: multiline terminal pastes remain one editable message and
  wait for an explicit Enter before generation starts.
- **Chat images**: Ctrl-V reads the macOS image clipboard and inserts an
  `[Image #N]` marker; `/image [path-or-URL]` also stages a clipboard, local,
  or bounded remote image. Pi registrations now advertise each local model's
  image-input capability, so Pi forwards images to vision models.

## v0.1.1 — 2026-09-23

- **Live diagnostics**: `GET /mlxh/info` now reports MLX memory, process
  uptime/readiness, queue activity, request and token counters, and a stable
  peak-memory snapshot. New `mlxh status` and `mlxh status --json` commands
  expose the same data for people and scripts.
- **Persistent server**: `mlxh service install|uninstall|restart` manages an
  opt-in per-user macOS LaunchAgent. It validates the configured model,
  forces localhost binding, safely handles occupied ports and reinstalls,
  writes an atomic plist, and integrates with `mlxh uninstall`.
- **Service reliability**: launcher discovery honors `MLXH_LAUNCHER`, load
  failures retain full tracebacks in `service.log`, and service lifecycle
  errors preserve the installed plist rather than leaving an unmanaged job.

## v0.1.0 — 2026-09-22

Alpha: developed and tested on one machine
(MacBook Pro M5 Pro, 48 GB, macOS 26); interfaces may change.

- **Models**: `search` (params/size/downloads from Hugging Face), `pull`
  (with provenance recorded as repo@revision), `link` (symlink existing
  dirs in), `list`, `mv`, `rm`, one models dir where the filesystem is
  the registry (`models_dir` config, `$MLXH_MODELS_DIR` override).
- **Chat**: interactive REPL with markdown-styled streaming, readline
  prompt history, image input (`/image`), `/reset`, `/exit`, `/help`,
  and an arrow-key model selector when no name is given. `run` pulls if
  needed and chats right away. No bundled tools: `--tools` (or the
  `chat_tools` config key) loads user-owned `~/.mlxh/tools.py`; a
  weather/time/calculator example ships in `examples/tools.py`.
- **Serve**: OpenAI-compatible API on port 1060 by default ("MLX" in
  Roman numerals — rare on purpose) (`/v1/chat/completions` streaming and
  non-streaming, `/v1/models`), tool calling (OpenAI `tools` in,
  `tool_calls` out), vision via `image_url` parts. Single dedicated
  generation thread (MLX streams are per-thread), disconnect-proof job
  queue, controls: `max_queued`, `max_tokens_cap`, `memory_limit_gb`,
  `cache_limit_gb`, `gen_timeout_s`.
- **Guardrails**: `pull` refuses models that don't fit free disk or
  unified memory (`--force` to override the memory check). The server
  auto-caps MLX memory at 80% of RAM and rejects prompts over
  `max_prompt_tokens` (default 8192) — a failed request instead of a
  frozen machine when a huge context balloons the KV cache.
- **Three API dialects**: OpenAI chat completions, the OpenAI Responses
  API (`/v1/responses`, what modern Codex requires), and the Anthropic
  Messages API.
- **Anthropic API + launch**: `serve` also speaks the Anthropic Messages
  API (`/v1/messages`, streaming and non-streaming, tool use, images,
  count_tokens), so Claude Code works against local models.
  `mlxh launch claude|codex|pi [--model NAME]` starts a server if
  needed, wires the agent (env vars, Codex model_provider overrides, or
  pi's models.json), and runs it (`--dry-run` prints the wiring;
  `--no-mcp` shrinks Claude Code's prompt for local models).
- **Home menu**: bare `mlxh` opens an interactive menu — launch a coding
  agent, chat, serve, or list models with arrow keys.
- **Prompt caching + thinking**: the server reuses KV blocks across
  requests (mlx-vlm automatic prefix caching; `prompt_cache` config) so
  same-prefix follow-ups skip prompt reprocessing. `thinking auto/on/off`
  controls reasoning models; templates that pre-open a think block have
  the reasoning stripped from API responses and rendered dimmed in chat
  (`--thinking` / `--no-thinking`).
- **Loaders**: stock MLX models via mlx-vlm/mlx-lm, Prism Hadamard packs
  via their bundled runtime, behind one Runner interface.
- **Install**: `curl | bash` (self-bootstrapping installer),
  `uv tool install git+…`, or `./install.sh` from a checkout; everything
  under `~/.mlxh`; `mlxh uninstall` removes it all.
