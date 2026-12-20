"""Plan whole-turn cuts, measuring the complete request including its fixed fields."""

from bisect import bisect_left
from collections.abc import Callable
from copy import deepcopy

from . import messages, responses
from .codec import encode
from .types import BudgetError, HistoryError, Layout, Result


def _detect(body, items):
    if "system" in body:
        return "anthropic"
    if isinstance(body.get("tools"), list) and any(
        isinstance(tool, dict) and "input_schema" in tool for tool in body["tools"]
    ):
        return "anthropic"
    for item in items:
        if isinstance(item, dict) and isinstance(item.get("content"), list):
            for part in item["content"]:
                if isinstance(part, dict) and part.get("type") in (
                    "tool_use",
                    "tool_result",
                    "thinking",
                    "redacted_thinking",
                    "document",
                    "image",
                ):
                    return "anthropic"
    return "chat"


def inspect(body: dict, format: str) -> Layout:
    if not isinstance(body, dict) or ("messages" in body) == ("input" in body):
        raise HistoryError("expected_one_history")
    for name in ("previous_response_id", "conversation", "prompt"):
        if body.get(name) is not None:
            raise HistoryError("server_side_history")
    field = "input" if "input" in body else "messages"
    items = body[field]
    if not isinstance(items, list) or not items:
        raise HistoryError("expected_nonempty_array")
    if field == "input":
        if format not in ("auto", "responses"):
            raise HistoryError("format_mismatch")
        return responses.layout(items)
    if format == "responses":
        raise HistoryError("format_mismatch")
    if format == "auto":
        format = _detect(body, items)
    return messages.layout(items, format)


def _token_count(counter, body):
    count = counter(deepcopy(body))
    if type(count) is not int or count < 0:
        raise ValueError("count_tokens must return a nonnegative integer")
    return count


def trim(
    request: dict,
    *,
    max_messages: int | None = None,
    max_bytes: int | None = None,
    max_tokens: int | None = None,
    count_tokens: Callable[[dict], int] | None = None,
    format: str = "auto",
) -> Result:
    """Return a separate request preserving the longest fitting suffix of whole turns.

    Pass a pure count_tokens(request) function with max_tokens for an exact local
    tokenizer or a custom cost model. Without limits the full history is checked.
    """
    for limit in (max_messages, max_bytes, max_tokens):
        if limit is not None and (type(limit) is not int or limit < 1):
            raise ValueError("budgets must be positive integers")
    if (max_tokens is not None) != (count_tokens is not None):
        raise ValueError("pass max_tokens and count_tokens together")
    if count_tokens is not None and not callable(count_tokens):
        raise ValueError("count_tokens must be callable")

    layout = inspect(request, format)
    field = layout.field
    items = request[field]
    pins = set(layout.pinned)
    # A nonempty array uses one comma per item except the first. Account for
    # every item once, including multibyte content, regardless of turn count.
    weights = [len(encode(item)) + 1 for item in items]
    size = len(encode({**request, field: []})) - 1 + sum(weights)
    before = {
        "messages": len(items),
        "bytes": size,
        "turns": len(layout.starts),
        "calls": len(layout.calls),
    }
    if count_tokens is not None:
        before["tokens"] = _token_count(count_tokens, request)
    limits = {"messages": max_messages, "bytes": max_bytes, "tokens": max_tokens}

    cursor = removed = 0
    for dropped, start in enumerate(layout.starts):
        while cursor < start:
            if cursor not in pins:
                size -= weights[cursor]
                removed += 1
            cursor += 1
        length = len(items) - removed
        fits = (max_messages is None or length <= max_messages) and (
            max_bytes is None or size <= max_bytes
        )
        # Custom tokenizers need not be monotone under text removal. Try feasible
        # boundaries in order instead of binary-searching the token counts.
        if not fits and dropped + 1 < len(layout.starts):
            continue
        kept = [items[i] for i in layout.pinned if i < start] + items[start:]
        candidate = {**request, field: kept}
        after = {
            "messages": length,
            "bytes": size,
            "turns": len(layout.starts) - dropped,
            "calls": len(layout.calls) - bisect_left(layout.calls, start),
        }
        if count_tokens is not None:
            after["tokens"] = (
                before["tokens"] if not dropped else _token_count(count_tokens, candidate)
            )
            fits = fits and after["tokens"] <= max_tokens
        report = {
            "schema_version": 1,
            "format": layout.format,
            "limits": limits,
            "before": before,
            "after": after,
            "fits": fits,
            "dropped_turns": dropped,
            "first_kept_user_index": start,
            "pinned_indices": list(layout.pinned),
        }
        if fits:
            # Re-validate with the same format, including any pinned instructions
            # that now precede the first retained user message.
            if dropped:
                inspect(candidate, layout.format)
            return Result(deepcopy(candidate), report)
    raise BudgetError(report)
