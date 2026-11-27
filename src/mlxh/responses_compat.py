"""OpenAI Responses API translation (the subset Codex uses).

Modern Codex only speaks `wire_api = "responses"`. Requests are translated
into the internal OpenAI-chat-style body the server already understands;
results are wrapped back into Responses objects / SSE events.
Pure functions — no FastAPI, no model code.
"""

import json
import time
import uuid

from . import reasoning


def _content_to_parts(content):
    if isinstance(content, str):
        return content
    parts = []
    for block in content or []:
        kind = block.get("type", "")
        if kind in ("input_text", "output_text", "text"):
            parts.append({"type": "text", "text": block.get("text", "")})
        elif kind == "input_image":
            url = block.get("image_url", "")
            if isinstance(url, dict):
                url = url.get("url", "")
            if url:
                parts.append({"type": "image_url", "image_url": {"url": url}})
        elif kind == "input_audio":  # no payload: the engine only says which models refuse it
            parts.append({"type": "input_audio"})
    return parts


def _tool_output(out):
    """A tool's output as message content: a string as it is, a list with
    images (a screenshot) as parts, anything else as JSON text."""
    if isinstance(out, str):
        return out
    if isinstance(out, list) and any(
            isinstance(part, dict) and part.get("type") == "input_image" for part in out):
        return _content_to_parts(out)
    return json.dumps(out)


def _effort(options):
    if options is None:
        return None
    if not isinstance(options, dict):
        raise reasoning.ReasoningError("reasoning must be an object")
    return reasoning.level(options.get("effort"), "reasoning.effort")


def to_openai_body(body):
    """Responses API request -> internal chat-style request body."""
    messages = []
    instructions = body.get("instructions")
    if instructions:
        messages.append({"role": "system", "content": instructions})

    items = body.get("input", [])
    if isinstance(items, str):
        items = [{"type": "message", "role": "user", "content": items}]
    for item in items:
        kind = item.get("type", "message")
        if kind == "message":
            # Codex sends "developer" for its instructions; strict chat
            # templates (Bonsai) reject roles they don't know.
            role = {"developer": "system", "system": "system",
                    "assistant": "assistant", "tool": "tool"}.get(
                        item.get("role", "user"), "user")
            content = _content_to_parts(item.get("content"))
            messages.append({"role": role, "content": content})
        elif kind == "function_call":
            messages.append({"role": "assistant", "content": "", "tool_calls": [{
                "id": item.get("call_id", ""), "type": "function",
                "function": {"name": item.get("name", ""),
                             "arguments": item.get("arguments") or "{}"}}]})
        elif kind == "function_call_output":
            call_id = item.get("call_id")
            messages.append({"role": "tool",
                             **({"tool_call_id": call_id} if isinstance(call_id, str) and call_id else {}),
                             "content": _tool_output(item.get("output", ""))})
        # reasoning / other item types: skipped

    tools = [
        {"type": "function", "function": {
            "name": t.get("name", ""),
            "description": t.get("description", ""),
            "parameters": t.get("parameters", {}),
        }}
        for t in body.get("tools") or [] if t.get("type") == "function"
    ]

    # strict templates allow at most one system message, and only first
    for i, m in enumerate(messages):
        if i > 0 and m.get("role") == "system":
            m["role"] = "user"

    out = {"messages": messages,
           "max_tokens": body.get("max_output_tokens") or body.get("max_tokens") or 4096}
    if tools:
        out["tools"] = tools
    for key in ("temperature", "top_p"):
        if body.get(key) is not None:
            out[key] = body[key]
    effort = _effort(body.get("reasoning"))
    if effort is not None:
        out["reasoning_effort"] = effort
    return out


def new_id(prefix):
    return f"{prefix}_{uuid.uuid4().hex[:24]}"


def reasoning_item(item_id, text, status="completed"):
    return {"id": item_id, "type": "reasoning", "status": status, "summary": [],
            "content": [{"type": "reasoning_text", "text": text}] if text else []}


def message_item(item_id, text, status="completed"):
    return {"id": item_id, "type": "message", "role": "assistant", "status": status,
            "content": [{"type": "output_text", "text": text, "annotations": []}] if text else []}


def output_items(text, tool_calls, reasoning="", ids=None):
    """Output in generation order; ids maps "reasoning"/"message" to streamed item ids."""
    ids = ids or {}
    items = []
    if reasoning:
        items.append(reasoning_item(ids.get("reasoning") or new_id("rs"), reasoning))
    if text:
        items.append(message_item(ids.get("message") or new_id("msg"), text))
    for tc in tool_calls or []:
        items.append({
            "id": f"fc_{uuid.uuid4().hex[:24]}", "type": "function_call",
            "status": "completed",
            "call_id": tc["id"],
            "name": tc["function"]["name"],
            "arguments": tc["function"]["arguments"],
        })
    return items


def response_object(resp_id, model_id, output, usage, status="completed"):
    return {
        "id": resp_id, "object": "response", "created_at": int(time.time()),
        "status": status, "model": model_id, "output": output,
        "usage": usage, "error": None, "incomplete_details": None,
    }


def usage_of(prompt_tokens, output_tokens, cached_tokens=0):
    return {"input_tokens": prompt_tokens, "output_tokens": output_tokens,
            "total_tokens": prompt_tokens + output_tokens,
            "input_tokens_details": {"cached_tokens": cached_tokens}}


def sse_event(kind, data):
    return f"event: {kind}\ndata: {json.dumps(data)}\n\n"
