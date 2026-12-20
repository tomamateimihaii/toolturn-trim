"""Turn boundaries and result matching for the two messages dialects."""

import unittest
from copy import deepcopy
from itertools import permutations

from toolturn_trim.messages import layout
from toolturn_trim.types import HistoryError, Layout

USER = {"role": "user", "content": "Compare the options."}
ANSWER = {"role": "assistant", "content": "Ready."}
SYSTEM = {"role": "system", "content": "Use metric units."}
TEXT = {"type": "text", "text": "Also check tomorrow."}


def chat_calls(*ids):
    function = {"name": "lookup", "arguments": "{}"}
    return {
        "role": "assistant",
        "content": None,
        "tool_calls": [{"type": "function", "id": name, "function": function} for name in ids],
    }


def chat_result(name):
    return {"role": "tool", "tool_call_id": name, "content": "42"}


def uses(*ids):
    return {
        "role": "assistant",
        "content": [
            {"type": "tool_use", "name": "lookup", "id": name, "input": {}} for name in ids
        ],
    }


def result(name):
    return {"type": "tool_result", "tool_use_id": name, "content": "42"}


def feedback(*blocks):
    return {"role": "user", "content": list(blocks)}


class MessageTests(unittest.TestCase):
    def invalid(self, messages, dialect, index, code=None):
        with self.assertRaises(HistoryError) as caught:
            layout(messages, dialect)
        self.assertEqual(caught.exception.index, index)
        self.assertRegex(caught.exception.code, r"^[a-z_]+$")
        if code:
            self.assertEqual(caught.exception.code, code)
        self.assertNotIn("private_value", str(caught.exception))

    def test_pins_and_consecutive_user_inputs(self):
        developer = {"role": "developer", "content": [TEXT]}
        messages = [SYSTEM, USER, USER, ANSWER, developer, USER, ANSWER, SYSTEM]
        self.assertEqual(
            layout(messages, "chat"), Layout("chat", "messages", (1, 5), (), (0, 4, 7))
        )
        self.assertEqual(layout([USER, USER, ANSWER, USER], "anthropic").starts, (0, 3))

    def test_chat_parallel_results_in_any_order_and_another_round(self):
        for order in permutations("abc"):
            messages = [
                USER,
                chat_calls("a", "b", "c"),
                *map(chat_result, order),
                chat_calls("d"),
                chat_result("d"),
                ANSWER,
                USER,
            ]
            before = deepcopy(messages)
            plan = layout(messages, "chat")
            self.assertEqual(plan, Layout("chat", "messages", (0, 8), (1, 1, 1, 5), ()))
            self.assertEqual(messages, before)

    def test_chat_custom_call(self):
        call = {"type": "custom", "id": "a", "custom": {"name": "notes", "input": "text"}}
        assistant = {"role": "assistant", "tool_calls": [call], "function_call": None}
        self.assertEqual(layout([USER, assistant, chat_result("a")], "chat").calls, (1,))

    def test_chat_parallel_results_cannot_be_interrupted(self):
        partial = [USER, chat_calls("a", "b"), chat_result("a")]
        for interruption in (USER, SYSTEM, ANSWER, chat_calls("c")):
            self.invalid(
                [*partial, interruption, chat_result("b")], "chat", 3, "missing_tool_result"
            )
        self.invalid(partial, "chat", 1, "missing_tool_result")

    def test_chat_orphans_duplicates_and_reused_ids(self):
        pair = [USER, chat_calls("a"), chat_result("a")]
        self.invalid([USER, chat_result("private_value")], "chat", 1, "orphan_tool_result")
        self.invalid([USER, chat_calls("a", "a")], "chat", 1, "duplicate_call_id")
        self.invalid([*pair, chat_result("a")], "chat", 3, "duplicate_tool_result")
        self.invalid([*pair, ANSWER, USER, chat_calls("a")], "chat", 5, "duplicate_call_id")

    def test_anthropic_mixed_results_remain_with_invoking_turn(self):
        for order in permutations("abc"):
            mixed = feedback(*map(result, order), TEXT)
            messages = [USER, uses("a", "b", "c"), mixed, ANSWER, USER]
            before = deepcopy(messages)
            plan = layout(messages, "anthropic")
            self.assertEqual(plan, Layout("anthropic", "messages", (0, 4), (1, 1, 1), ()))
            self.assertEqual(messages, before)

    def test_anthropic_all_results_must_precede_text_in_one_message(self):
        start = [USER, uses("a", "b")]
        a, b = result("a"), result("b")
        for tail, reason in [
            ([feedback(a, TEXT, b)], "results_must_come_first"),
            ([feedback(a), feedback(b)], "missing_tool_result"),
            ([ANSWER, feedback(a, b)], "missing_tool_result"),
            ([feedback(a, a)], "duplicate_tool_result"),
            ([feedback(a, result("private_value"))], "orphan_tool_result"),
            ([feedback(a, {**b, "status": "running"})], "unsupported_async_result"),
            ([feedback(a, {**b, "content": {}})], "invalid_result_content"),
        ]:
            with self.subTest(reason=reason):
                self.invalid(start + tail, "anthropic", 2, reason)
        self.invalid(start, "anthropic", 1, "missing_tool_result")
        self.invalid([USER, uses("a", "a")], "anthropic", 1, "duplicate_call_id")

    def test_legacy_and_provider_managed_tools_rejected(self):
        for message in [
            {"role": "function", "content": "private_value"},
            {**ANSWER, "function_call": {"name": "private_value"}},
        ]:
            self.invalid([USER, message], "chat", 1, "legacy_function_call")
        for kind in ("server_tool_use", "web_search_tool_result", "mcp_tool_use"):
            assistant = {"role": "assistant", "content": [{"type": kind, "id": "private_value"}]}
            self.invalid([USER, assistant], "anthropic", 1, "unsupported_block")
        self.invalid([USER, uses("a")], "chat", 1)
        self.invalid([USER, chat_calls("a")], "anthropic", 1)
        self.invalid([USER, {**ANSWER, "type": "function_call"}], "chat", 1)

    def test_invalid_shapes_and_missing_first_user(self):
        for dialect in ("chat", "anthropic"):
            self.invalid([], dialect, 0)
            self.invalid([ANSWER], dialect, 0, "expected_user")
            for bad in [None, {"role": []}, {}, feedback(None), feedback({"type": {}})]:
                self.invalid([USER, bad], dialect, 1)
        self.invalid([SYSTEM, ANSWER], "chat", 1, "expected_user")
        self.invalid([SYSTEM], "anthropic", 0)
        self.invalid([USER, chat_calls([])], "chat", 1, "invalid_call_id")
        self.invalid([USER, uses(" ")], "anthropic", 1, "invalid_call_id")
