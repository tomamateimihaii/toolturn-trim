import unittest
from itertools import permutations

from toolturn_trim import BudgetError, HistoryError, trim


def call(key):
    return {
        "type": "function_call",
        "name": "lookup",
        "call_id": key,
        "arguments": "{}",
        "status": "completed",
    }


def reply(key):
    return {"type": "function_call_output", "call_id": key, "output": "result"}


USER = {"role": "user", "content": "Question"}
ANSWER = {
    "role": "assistant",
    "type": "message",
    "content": [{"type": "output_text", "text": "OK"}],
}
TRACE = {"type": "reasoning", "summary": [], "status": None}


class ResponsesTests(unittest.TestCase):
    def invalid(self, *items):
        with self.assertRaises(HistoryError) as caught:
            trim({"input": list(items)})
        self.assertNotIn("private", str(caught.exception))

    def test_parallel_calls_with_reasoning_and_pinned_messages(self):
        pin = {"role": "developer", "content": "policy"}
        for order in permutations("xyz"):
            latest = [USER, TRACE, *map(call, "xyz"), *map(reply, order)]
            body = {"input": [USER, ANSWER, pin, *latest], "instructions": "Be concise"}
            cut = trim(body, max_messages=1 + len(latest))
            self.assertEqual(cut.request, {**body, "input": [pin, *latest]})
            self.assertEqual(cut.report["after"]["calls"], 3)
            self.assertEqual(cut.report["format"], "responses")
            with self.assertRaises(BudgetError):
                trim(body, max_messages=len(latest))

    def test_interrupted_or_unmatched_calls(self):
        for suffix in (
            [call("private")],
            [reply("private")],
            [call("a"), call("a"), reply("a")],
            [call("a"), reply("b")],
            [call("a"), reply("a"), reply("a")],
            [call("a"), reply("a"), call("a"), reply("a")],
            [call("a"), USER, reply("a")],
            [call("a"), ANSWER, reply("a")],
            [call("a"), {**reply("a"), "type": "custom_tool_call_output"}],
        ):
            self.invalid(USER, *suffix)

    def test_custom_output(self):
        items = [
            USER,
            {"type": "custom_tool_call", "name": "render", "call_id": "c", "input": "a"},
            {"type": "custom_tool_call_output", "call_id": "c", "output": []},
        ]
        self.assertEqual(trim({"input": items}).report["after"]["calls"], 1)

    def test_refs_invalid_items_and_unsupported_tools(self):
        for item in (
            {"type": "item_reference", "id": "private"},
            {"type": "web_search_call"},
            {**call("x"), "role": "assistant"},
            {"role": "tool", "content": "private"},
            {**call("x"), "status": "in_progress"},
            {**USER, "call_id": "private"},
            {**USER, "content": [{"type": "tool_result"}]},
            None,
            {**USER, "type": []},
            {**USER, "tool_calls": []},
        ):
            self.invalid(USER, item)
        for key in ("conversation", "previous_response_id", "prompt"):
            with self.assertRaises(HistoryError):
                trim({"input": [USER], key: "private"})

    def test_reject_broken_old_turn_even_if_dropped(self):
        with self.assertRaises(HistoryError):
            trim({"input": [USER, call("private"), ANSWER, USER]}, max_messages=1)

    def test_input_must_start_with_user(self):
        for item in (TRACE, ANSWER, call("a"), reply("a")):
            self.invalid(item, USER)
