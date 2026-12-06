# mlxh

A small harness for running local MLX models on Apple Silicon: pull weights
from Hugging Face, chat in the terminal (with tools and images), and serve an
OpenAI-compatible REST API. Everything it manages lives under one directory,
so uninstalling is complete and clean.

**Status: alpha.** Built and tested on a single machine (MacBook Pro M5 Pro,
macOS 26). It works well there; expect rough edges elsewhere, and expect
interfaces to change. No support commitments.

Supports these model families:

- **Prism Hadamard packs** (e.g. `prism-ml/Ternary-Bonsai-2-27B-mlx-2bit`) —
  loaded through the runtime code bundled inside the pack.
- **Stock MLX models** (anything `mlx_vlm` / `mlx_lm` loads, e.g. most of
  `mlx-community/*`).
- **Inkling 2 Mini** (`mlx-community/Inkling-2-Mini-4bit`) — text and images
  in, reasoning and tool calls, from its own runtime: `mlxh inkling install`.
- **Local image generation** with MFLUX: FLUX.1 Schnell, FLUX.2 Klein 4B, and
  Qwen Image 2512. See [image generation](docs/IMAGES.md).

## Install

Quick install, no clone needed (requires [uv](https://docs.astral.sh/uv/) and git):

```bash
curl -fsSL https://raw.githubusercontent.com/amenophis1er/mlxh/main/install.sh | bash
```

Or as a uv tool (isolated env, managed by uv):

```bash
uv tool install git+https://github.com/amenophis1er/mlxh
```

Or from a checkout:

```bash
git clone https://github.com/amenophis1er/mlxh.git && cd mlxh && ./install.sh
```

Either way it installs to `~/.mlxh` with the launcher in `~/.local/bin`;
override locations with `MLXH_HOME` / `MLXH_BIN`. Re-running the installer
updates the app code in place (models and config are untouched).
Update an existing installation at any time with `mlxh update` (or
`mlxh upgrade`); use `--yes` to skip its confirmation prompt. This supports
the managed installer and `uv tool` installs, and keeps models/config intact.

## Use

Running bare `mlxh` opens an interactive home menu: launch a coding agent,
chat, serve, or list models — arrow keys and enter.

```bash
mlxh run mlx-community/Qwen2.5-0.5B-Instruct-4bit   # pull if needed, chat right away
mlxh search qwen3                        # find MLX models on Hugging Face
mlxh pull prism-ml/Ternary-Bonsai-2-27B-mlx-2bit --name bonsai2   # download
mlxh link ~/some/existing/model --name mymodel                    # or symlink one in
mlxh list

mlxh chat bonsai2                        # interactive: /image <path>, /reset, Ctrl-D
mlxh chat bonsai2 -- --tools             # with your tools from ~/.mlxh/tools.py
mlxh chat bonsai2 -- -p "one question"   # one-shot (args after the name pass through)
mlxh chat bonsai2 -- --thinking          # show model reasoning, dimmed (--no-thinking skips it)

mlxh serve                               # model manager API at :1060; workers load on demand
mlxh serve bonsai2                       # pin one model directly (compatibility mode)
mlxh image klein                         # interactive image generation
mlxh image klein "A fox in a bookshop" --output ~/Pictures/fox.png
mlxh launch claude --model gemma4-12b --no-mcp   # run Claude Code on a local model
mlxh config port 1234                    # persistent defaults

mlxh mv gemma-4-E4B-it-MLX-4bit gemma4   # rename to a nicer alias
mlxh rm bonsai2                          # delete pulled weights (links: symlink only)
mlxh uninstall                           # remove ~/.mlxh + launcher, after confirmation
```

All models live in one directory and the filesystem is the registry: any
subdirectory holding a `config.json` is usable — no bookkeeping. The location
is the `models_dir` config key (default `~/.mlxh/models`), overridable per
invocation with `$MLXH_MODELS_DIR`. `link` drops a symlink there, so linked
models show up like pulled ones but `rm` never touches the original files.

## Server controls

Set persistently with `mlxh config <key> <value>`, or per run with
`mlxh serve [<name>] --<key> <value>`:

| Key | Default | Meaning |
|---|---|---|
| `max_queued` | 4 | pending generations beyond the active one before 503 |
| `max_tokens_cap` | 16384 | server-side ceiling on requested `max_tokens` (0 = off) |
| `memory_limit_gb` | 0 = auto | memory for all loaded models together; auto is 80% of RAM, -1 disables (see below) |
| `cache_limit_gb` | 0 (off) | MLX buffer-cache limit (frees memory between requests) |
| `gen_timeout_s` | 600 | hard stop for a single generation (0 = off) |
| `max_prompt_tokens` | 0 | reject larger prompts with a 400: 0 = each model's own limit (its context length, or what memory allows), N = the same limit for every model, -1 = off |
| `prompt_cache` | true | reuse KV blocks across requests — same-prefix follow-ups skip reprocessing (agents: 4-20x faster TTFT) |
| `prompt_cache_gb` | 0 | byte cap for the text-model prefix cache (LRU); 0 = auto: 25% of the memory limit, or 20% of RAM when no limit is set |
| `thinking` | auto | model reasoning: `auto` (model default), `on`, `off` |
| `max_image_pixels` | 4194304 | image width × height ceiling (also subject to model limits). For Inkling 2 it also applies to images sent in: one that is larger, or would cost more tokens than a square image of that size, is scaled down to fit |
| `image_steps` | 0 | image denoising steps; 0 uses the selected model's MFLUX default, maximum 100 |
| `worker_idle_timeout_s` | 300 | manager only: unload an idle worker after this many seconds; 0 unloads immediately |
| `cors_origins` | local | browser clients that may read the server's answers: `local` (browser extensions and pages served from this machine), `*` (any website), `off`, or exact origins such as `https://app.example.com`; several can be given, separated by commas |

`mlxh status` shows live memory, queue, traffic, and process statistics for
the local server; use `mlxh status --json` for scripts.

Chat, coding agents, and REST clients all use the same instrumented server
engine. `mlxh chat` reuses a compatible same-model server when one is running;
otherwise it starts a temporary server and stops it on exit. This keeps one
model copy in memory and makes chat activity visible in `mlxh status`. If the
configured port is serving another model, chat refuses instead of silently
talking to the wrong one.

`mlxh serve` is model-free: `GET /v1/models` lists installed models, and each
API request's `model` selects an isolated worker. Workers load on first use,
remain resident for `worker_idle_timeout_s` after their last request, and can
serve concurrently with workers for other models when both fit in
`memory_limit_gb`. `mlxh serve NAME` remains
available as a directly pinned single-model server. The API manager defaults
to localhost; expose it only behind your own authentication boundary.

Browser extensions and pages served from this machine (`http://localhost:3000`
and the like) can use the API directly: the server answers their CORS checks.
Other websites cannot read its answers unless `cors_origins` names them; `*`
lets any page you visit use your models, so name the site instead when you can.

To keep the API manager available across logins, run `mlxh service install`.
The per-user
LaunchAgent always binds to localhost and can be restarted with `mlxh service
restart`; remove it with `mlxh service uninstall` or `mlxh uninstall`.
LaunchAgents start at login rather than before login, and append unrotated
manager output to `~/.mlxh/service.log`; worker logs are in `~/.mlxh/workers/`.

The last two exist because long contexts are a real hazard on unified memory:
KV cache grows with prompt length, and an unbounded request can exhaust RAM
and freeze the whole machine. The server fails a request rather than take
the machine down. Each model's prompt limit is worked out when it loads,
from its context length and from what one token costs in its cache against
the memory left under `memory_limit_gb`; `mlxh status` shows it.

`memory_limit_gb` is one budget for every model the manager has loaded: what
the loaded models plan to use never adds up to more than it, so a loaded
model can always run. A model that has to load is given what the others'
plans leave, and works out its prompt limit from that. Idle models are
unloaded to make room, the longest idle first. If the models that are busy
still leave too little, the request gets a 503 naming who holds the memory,
instead of both running the machine out of RAM. A large model plans on the
whole budget, so loading another one unloads it. A model whose context ends
before its memory does plans on less, and once the manager has loaded it
and seen that, it stays loaded beside others. The budget covers this
manager's models only: a second mlxh server, or another app using the GPU,
is not counted. A long
prompt also takes time (Inkling 2 Mini: 37 s for 32k tokens, over 6 minutes
for 128k on an M-series 64 GB machine). A prompt still being processed when
`gen_timeout_s` passes is stopped at its next chunk with a 504, so raise
the timeout for prompts that long.

Each model worker retains its existing serial queue. Different model workers
are independent processes and may infer concurrently; they share Apple Silicon
unified memory. mlxh does not impose a model-count cap, so choose resident and
inference concurrency for your machine and monitor `mlxh status`/Activity
Monitor for memory pressure.

The API supports `/v1/chat/completions` (streaming + non-streaming),
`/v1/models`, tool calling (OpenAI `tools` in, `tool_calls` out), and vision
via `image_url` parts (base64 data URLs or local paths). Point any OpenAI
client at `http://localhost:1060/v1` (the default port: MLX is the Roman
numeral for 1060) with any API key:

```bash
curl http://localhost:1060/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"model":"bonsai2","messages":[{"role":"user","content":"hi"}],"max_tokens":100}'
```

Non-streaming chat completions also expose targeted token log-probabilities;
see [running OpenJev through mlxh](docs/openjev.md) for the reference helper
setup and calibration caveats.

The server also speaks the **Anthropic Messages API** (`/v1/messages`,
streaming with keepalive pings, tool use, images, `count_tokens`), which is
what Claude Code uses. `GET /mlxh/info` reports the live settings of a
running server. Full endpoint reference, request/response shapes, limits and
SDK examples: [docs/API.md](docs/API.md).

## Coding agents

```bash
mlxh launch claude --model gemma4-12b --no-mcp
mlxh launch codex --model gemma4-12b
mlxh launch pi --model gemma4-12b
mlxh launch claude --dry-run             # print the env + command instead
```

`launch` starts a server if none is running (and stops it again when the
agent exits), wires the agent up, and runs it. Anything after `--` passes
through to the agent. claude is wired via `ANTHROPIC_BASE_URL`; codex via
`-c model_provider` overrides against the server's Responses API (works with
ChatGPT-account Codex, which ignores `OPENAI_BASE_URL`); pi by registering an
`mlxh` provider in `~/.pi/agent/models.json` (merged non-destructively, with
the compat flags plain OpenAI-compatible servers need).

Practical notes:

- Coding agents send very large prompts. `--no-mcp` (claude only) launches
  without MCP servers, cutting the prompt from ~50k to ~16k tokens — start
  there. For full-MCP sessions, raise `max_prompt_tokens` accordingly and
  make sure the model + context fits your memory.
- The prompt cache makes follow-up turns fast. A conversation's first turn
  pays full prompt processing (~40s on a 12B for Claude Code's core prompt)
  only when nothing cached starts the same way: a new conversation reuses
  what its prompt has in common, from the start, with an earlier one. With
  the same system text and tools that is usually everything up to its own
  first message.
- If the local model errors, Claude Code may silently fall back to a real
  Anthropic model on your account — watch for its "Switched to …" notice.
- Model advice: a 12B-class stock model works well; heavily-compressed
  large models (Bonsai) are slow at agent-scale contexts.

## Chat images

Vision models accept local files, web images, and the macOS image clipboard:

```text
Ctrl-V
/image ~/Desktop/screenshot.png
/image https://example.com/diagram.png
/image
```

Ctrl-V reads the image clipboard and inserts an editable `[Image #N]` marker;
the no-argument `/image` form does the same without a marker. Cmd-V remains the
terminal's normal text paste. If a terminal or client pastes an image as a local file path,
mlxh recognizes the path anywhere in the prompt, so
`What's this? /tmp/screenshot.png` attaches the image and sends the question.
URL downloads are limited to 25 MB, validated as images, and—like clipboard
captures—removed after the next message is processed.

Chat responses are rendered as live Markdown in an interactive terminal,
including headings, lists, tables, links, and fenced code blocks. Redirected
output and `NO_COLOR` keep the model's original plain text.

## Chat tools

mlxh ships **no tools** — by default the chat is a plain model REPL. To give
the model tools, create `~/.mlxh/tools.py` (a file you own) and start a chat
with `--tools`, or make that the default with `mlxh config chat_tools on`.
The contract is two module-level names:

- `TOOL_REGISTRY`: `{"tool_name": callable(**kwargs) -> dict}`
- `TOOL_SPECS`: the same tools described in the OpenAI function-tool format

A ready-made example (live weather via Open-Meteo, current time, a safe
calculator) ships in [examples/tools.py](examples/tools.py):

```bash
cp examples/tools.py ~/.mlxh/tools.py
mlxh chat <model> -- --tools
```

Every tool execution is printed as it happens, and tools run with your user's
permissions — only put code in `tools.py` that you'd run yourself. The API
server never executes tools: it returns `tool_calls` to the API client in the
standard OpenAI format, and the client runs its own.

Throughput numbers from the machine this was built on are in
[docs/BENCHMARKS.md](docs/BENCHMARKS.md).

## Notes and limits

- One generation at a time (a second concurrent API request waits, then 503s).
- Tool calls are parsed in three formats, picked from the model's chat
  template: Qwen-style `<tool_call>` XML (Qwen 3.5, Qwen 4, Bonsai, Inkling 2),
  Gemma 4's `<|tool_call>` and Hermes-style JSON (Qwen 2.5). Other families
  are read as Qwen XML, so their calls come back as plain text.
- Video input is not supported; images are.
- The server binds to 127.0.0.1 by default and has no authentication — don't
  expose it beyond localhost as-is.
- Prism packs execute loader code bundled with the downloaded weights. Review
  `runtime/*.py` in a pack before first use, the same way you'd review any
  `trust_remote_code` model.
