"""Identify whole turns in Chat Completions and Anthropic Messages histories."""

from .types import HistoryError, Layout


def _identifier(value, i: int) -> str:
    if not isinstance(value, str) or not value.strip():
        raise HistoryError("invalid_call_id", i)
    return value


def _blocks(content, i: int) -> list:
    if isinstance(content, str):
        return []
    if not isinstance(content, list) or not content:
        raise HistoryError("invalid_content", i)
    for block in content:
        if not isinstance(block, dict) or not isinstance(block.get("type"), str):
            raise HistoryError("invalid_block", i)
        if block["type"] == "text" and not isinstance(block.get("text"), str):
            raise HistoryError("invalid_text", i)
    return content


def _chat(message: dict, i: int) -> tuple[list[str], list[str]]:
    role = message["role"]
    if role not in ("system", "developer", "user", "assistant", "tool"):
        raise HistoryError("unsupported_role", i)
    if message.get("tool_call_id") is not None and role != "tool":
        raise HistoryError("unexpected_tool_call_id", i)

    calls = []
    entries = message.get("tool_calls")
    if entries is not None:
        if role != "assistant" or not isinstance(entries, list):
            raise HistoryError("invalid_tool_calls", i)
        for entry in entries:
            if not isinstance(entry, dict) or entry.get("type") not in ("function", "custom"):
                raise HistoryError("unsupported_tool_call", i)
            kind = entry["type"]
            data = entry.get(kind)
            field = "arguments" if kind == "function" else "input"
            if (
                not isinstance(data, dict)
                or not isinstance(data.get("name"), str)
                or not data["name"].strip()
                or not isinstance(data.get(field), str)
            ):
                raise HistoryError("invalid_tool_call", i)
            calls.append(_identifier(entry.get("id"), i))

    content = message.get("content")
    if (
        content is None
        and role == "assistant"
        and (calls or isinstance(message.get("refusal"), str))
    ):
        return calls, []
    for block in _blocks(content, i):
        if block["type"] == "text":
            continue
        if role == "user" and block["type"] in ("image_url", "input_audio", "file"):
            continue
        if role == "assistant" and block["type"] == "refusal":
            continue
        raise HistoryError("unsupported_block", i)
    results = [_identifier(message.get("tool_call_id"), i)] if role == "tool" else []
    return calls, results


def _anthropic(message: dict, i: int) -> tuple[list[str], list[str]]:
    role = message["role"]
    if role not in ("user", "assistant"):
        raise HistoryError("unsupported_role", i)
    if message.get("tool_calls") is not None or message.get("tool_call_id") is not None:
        raise HistoryError("unexpected_tool_fields", i)
    calls, results = [], []
    for pos, block in enumerate(_blocks(message.get("content"), i)):
        kind = block["type"]
        if kind == "tool_use" and role == "assistant":
            caller = block.get("caller")
            if caller is not None and (
                not isinstance(caller, dict) or caller.get("type") != "direct"
            ):
                raise HistoryError("unsupported_tool_caller", i)
            if (
                not isinstance(block.get("name"), str)
                or not block["name"].strip()
                or not isinstance(block.get("input"), dict)
            ):
                raise HistoryError("invalid_tool_call", i)
            calls.append(_identifier(block.get("id"), i))
        elif kind == "tool_result" and role == "user":
            if pos != len(results):
                raise HistoryError("results_must_come_first", i)
            # A running result acknowledges an async tool without closing it.
            if block.get("status") == "running":
                raise HistoryError("unsupported_async_result", i)
            if "content" in block and not isinstance(block["content"], (str, list)):
                raise HistoryError("invalid_result_content", i)
            results.append(_identifier(block.get("tool_use_id"), i))
        elif kind == "text":
            continue
        elif role == "user" and kind in ("image", "document"):
            continue
        elif role == "assistant" and kind in ("thinking", "redacted_thinking"):
            continue
        else:
            raise HistoryError("unsupported_block", i)
    return calls, results


def layout(messages: list, format: str) -> Layout:
    """Validate tool groups before identifying any permissible cuts."""
    if format not in ("chat", "anthropic"):
        raise HistoryError("unsupported_format", 0)
    if not isinstance(messages, list) or not messages:
        raise HistoryError("empty_history", 0)
    parse = _chat if format == "chat" else _anthropic
    starts, calls, pinned = [], [], []
    seen, pending = set(), set()
    previous_user = False
    for i, message in enumerate(messages):
        if not isinstance(message, dict) or not isinstance(message.get("role"), str):
            raise HistoryError("invalid_message", i)
        if message.get("type", "message") != "message" or "call_id" in message:
            raise HistoryError("unsupported_item", i)
        role = message["role"]
        if role == "function" or message.get("function_call") is not None:
            raise HistoryError("legacy_function_call", i)
        opened, closed = parse(message, i)

        # Nothing may interrupt a parallel result group, even a pinned instruction.
        if pending and not closed:
            raise HistoryError("missing_tool_result", i)
        for ident in closed:
            if ident not in pending:
                code = "duplicate_tool_result" if ident in seen else "orphan_tool_result"
                raise HistoryError(code, i)
            pending.remove(ident)
        if format == "anthropic" and pending:
            raise HistoryError("missing_tool_result", i)

        if role in ("system", "developer"):
            pinned.append(i)
            continue
        if not starts and role != "user":
            raise HistoryError("expected_user", i)
        if role == "user" and not closed and not previous_user:
            starts.append(i)
        previous_user = role == "user"

        for ident in opened:
            if ident in seen:
                raise HistoryError("duplicate_call_id", i)
            seen.add(ident)
            pending.add(ident)
            calls.append(i)

    if pending:
        raise HistoryError("missing_tool_result", calls[-1])
    if not starts:
        raise HistoryError("expected_user", len(messages) - 1)
    return Layout(format, "messages", tuple(starts), tuple(calls), tuple(pinned))
