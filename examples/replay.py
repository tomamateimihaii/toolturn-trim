"""Replay a synthetic rail fare assistant offline across three request formats."""

import json
from copy import deepcopy

from toolturn_trim import BudgetError, HistoryError, trim

INSTRUCTIONS = "Compare train fares in euros. Use only prices returned by fare."
SCHEMA = {
    "type": "object",
    "properties": {"city": {"type": "string"}, "day": {"type": "string"}},
    "required": ["city", "day"],
    "additionalProperties": False,
}


def exchange(api, day, prices):
    """Keep the original call IDs and outputs, including both parallel calls."""
    calls, results = [], []
    for city, price in zip(("Vienna", "Prague"), prices, strict=True):
        key = f"call_{day}_{city}"
        args = {"city": city, "day": day}
        output = json.dumps({"eur": price})
        function = {"name": "fare", "arguments": json.dumps(args)}
        if api == "Chat":
            calls.append({"type": "function", "id": key, "function": function})
            results.append({"role": "tool", "tool_call_id": key, "content": output})
        elif api == "Responses":
            calls.append({"type": "function_call", "call_id": key, **function})
            results.append({"type": "function_call_output", "call_id": key, "output": output})
        else:
            calls.append({"type": "tool_use", "id": key, "name": "fare", "input": args})
            results.append({"type": "tool_result", "tool_use_id": key, "content": output})

    question = {"role": "user", "content": f"Compare Vienna and Prague on {day}."}
    if api == "Chat":
        return [question, {"role": "assistant", "tool_calls": calls}, *results]
    if api == "Responses":
        return [question, *calls, *results]
    return [question, {"role": "assistant", "content": calls}, {"role": "user", "content": results}]


def scenario(api):
    field = "input" if api == "Responses" else "messages"
    initial = [
        {"role": "user", "content": "I want to travel by train."},
        {"role": "assistant", "content": "Which destinations and dates?"},
    ]
    old = exchange(api, "Friday", (49, 62))
    old.append({"role": "assistant", "content": "Vienna costs 49 euros and Prague costs 62."})
    current = exchange(api, "Saturday", (71, 54))
    pinned = [{"role": "developer", "content": INSTRUCTIONS}]
    function = {"name": "fare", "description": "Look up a train fare.", "parameters": SCHEMA}
    if api == "Anthropic":
        pinned = []
        request = {
            "model": "claude-sonnet-4-5",
            "max_tokens": 256,
            "system": INSTRUCTIONS,
            "tools": [{"name": "fare", "input_schema": SCHEMA}],
        }
    elif api == "Chat":
        request = {"model": "gpt-4o", "tools": [{"type": "function", "function": function}]}
    else:
        request = {"model": "gpt-4o", "tools": [{"type": "function", **function}]}
    request[field] = pinned + initial + old + current
    return request, field, pinned, initial, old, current


def replay(api):
    request, field, pinned, initial, old, current = scenario(api)
    original = deepcopy(request)
    size = len(request[field])
    minimum = len(pinned) + len(current)
    # Start on Friday's results, cutting off the assistant's calls.
    tail = len(current) + (2 if api == "Anthropic" else 3)
    sliced = {**request, field: pinned + request[field][-tail:]}
    try:
        trim(sliced)
    except HistoryError:
        pass
    else:
        raise AssertionError(f"{api} accepted orphaned fare results")

    # Enumerate every positive cap. Expect the longest intact suffix of turns.
    choices = [pinned + initial + old + current, pinned + old + current, pinned + current]
    for cap in range(1, size + 1):
        try:
            plan = trim(request, max_messages=cap)
        except BudgetError:
            if cap >= minimum:
                raise
            continue
        if cap < minimum:
            raise AssertionError(f"{api} split the current turn at cap {cap}")
        expected = next(items for items in choices if len(items) <= cap)
        # Exact equality also verifies instructions, schemas, call IDs and real outputs.
        if plan.request != {**original, field: expected} or request != original:
            raise AssertionError(f"{api} changed the request or retained the wrong items at {cap}")
        trim(plan.request)

    print(
        f"{api:10} Slice rejected. At cap {len(pinned) + tail}, kept {minimum} of {size} "
        f"items. Cap {minimum - 1} correctly failed."
    )
    return size


if __name__ == "__main__":
    count = sum(replay(api) for api in ("Chat", "Anthropic", "Responses"))
    print(f"Passed {count} message budgets and 3 orphan checks offline.")
