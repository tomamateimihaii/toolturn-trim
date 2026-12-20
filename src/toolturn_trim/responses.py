"""Check a self-contained Responses input array with local tool execution."""

from .types import HistoryError, Layout

CALLS = {"function_call": "function_call_output", "custom_tool_call": "custom_tool_call_output"}


def _id(item, index):
    key = item.get("call_id")
    if not isinstance(key, str) or not key.strip():
        raise HistoryError("missing_call_id", index)
    return key


def layout(items: list) -> Layout:
    starts, calls, pinned = [], [], []
    seen, pending = set(), {}
    last_user = False
    for i, item in enumerate(items):
        if not isinstance(item, dict):
            raise HistoryError("invalid_item", i)
        kind = item.get("type", "message")
        if not isinstance(kind, str) or "tool_calls" in item or "tool_call_id" in item:
            raise HistoryError("unsupported_item", i)
        if item.get("status") not in (None, "completed"):
            raise HistoryError("unfinished_item", i)
        if kind == "message":
            if "call_id" in item or item.get("function_call") is not None:
                raise HistoryError("unexpected_tool_fields", i)
            if not isinstance(item.get("content"), (str, list)):
                raise HistoryError("invalid_content", i)
            if isinstance(item["content"], list):
                for block in item["content"]:
                    if not isinstance(block, dict) or block.get("type") not in (
                        "input_text",
                        "input_file",
                        "input_image",
                        "output_text",
                        "refusal",
                    ):
                        raise HistoryError("unsupported_block", i)
            if pending:
                raise HistoryError("missing_result", i)
            role = item.get("role")
            if role in ("system", "developer"):
                pinned.append(i)
                continue
            if role == "user":
                if not last_user:
                    starts.append(i)
                last_user = True
                continue
            if role != "assistant":
                raise HistoryError("unsupported_role", i)
        elif "role" in item:
            raise HistoryError("unexpected_role", i)
        if not starts:
            raise HistoryError("expected_user", i)
        last_user = False

        if kind in ("reasoning", "message"):
            # Preserve reasoning alongside the calls it was emitted with.
            continue
        if kind in CALLS:
            key = _id(item, i)
            if key in seen:
                raise HistoryError("duplicate_call", i)
            if not isinstance(item.get("name"), str) or not item["name"].strip():
                raise HistoryError("missing_tool_name", i)
            data = "arguments" if kind == "function_call" else "input"
            if not isinstance(item.get(data), str):
                raise HistoryError("invalid_call_input", i)
            seen.add(key)
            pending[key] = CALLS[kind]
            calls.append(i)
        elif kind in CALLS.values():
            key = _id(item, i)
            if key not in pending:
                raise HistoryError("duplicate_result" if key in seen else "orphan_result", i)
            if pending.pop(key) != kind:
                raise HistoryError("wrong_result_type", i)
            if not isinstance(item.get("output"), (str, list)):
                raise HistoryError("missing_output", i)
        else:
            raise HistoryError("unsupported_item", i)
    if pending:
        raise HistoryError("missing_result", len(items) - 1)
    if not starts:
        raise HistoryError("expected_user")
    return Layout("responses", "input", tuple(starts), tuple(calls), tuple(pinned))
