import json
import unittest
from copy import deepcopy

from toolturn_trim import BudgetError, HistoryError, trim
from toolturn_trim.codec import encode


def msg(role, text):
    return {"role": role, "content": text}


def fixture():
    return {
        "model": "offline",
        "tools": [{"name": "private-tool"}],
        "messages": [
            msg("system", "fixed"),
            msg("user", "old"),
            msg("assistant", 'quote " here'),
            msg("developer", "private-policy"),
            msg("user", "🪴\n帳"),
            msg("assistant", "ok"),
            msg("user", "one"),
            msg("user", "two"),
        ],
    }


class TrimTests(unittest.TestCase):
    def test_every_byte_boundary_preserves_longest_suffix(self):
        body = fixture()
        items = body["messages"]
        candidates = [
            body,
            {**body, "messages": [items[0], *items[3:]]},
            {**body, "messages": [items[0], items[3], *items[6:]]},
        ]
        sizes = [
            len(json.dumps(b, ensure_ascii=False, separators=(",", ":")).encode())
            for b in candidates
        ]
        for cap in range(sizes[-1], sizes[0] + 1):
            best = next(i for i, size in enumerate(sizes) if size <= cap)
            result = trim(body, max_bytes=cap)
            self.assertEqual(result.request, candidates[best])
            self.assertEqual(result.report["after"]["bytes"], sizes[best])
            self.assertEqual(result.report["pinned_indices"], [0, 3])
            self.assertEqual(result.report["dropped_turns"], best)
        with self.assertRaises(BudgetError) as caught:
            trim(body, max_bytes=sizes[-1] - 1)
        self.assertEqual(caught.exception.report["after"]["bytes"], sizes[-1])
        self.assertFalse(caught.exception.report["fits"])

    def test_byte_and_message_budgets_intersect(self):
        body = fixture()
        size = len(encode(body))
        self.assertEqual(trim(body, max_messages=5, max_bytes=size).report["after"]["messages"], 4)
        self.assertEqual(
            trim(body, max_messages=8, max_bytes=size - 1).report["after"]["messages"], 6
        )

    def test_custom_tokenizer_counts_the_complete_candidate(self):
        body = fixture()
        seen = []

        def counter(candidate):
            self.assertIn("tools", candidate)
            n = len(candidate["messages"])
            seen.append(n)
            return {8: 130, 6: 95, 4: 105}[n]

        result = trim(body, max_tokens=100, count_tokens=counter)
        self.assertEqual(result.report["after"]["tokens"], 95)
        self.assertEqual(seen, [8, 6])
        with self.assertRaises(BudgetError) as caught:
            trim(body, max_tokens=90, count_tokens=counter)
        self.assertEqual(caught.exception.report["after"]["tokens"], 105)
        self.assertEqual(seen[-3:], [8, 6, 4])

    def test_nonmonotone_tokenizer(self):
        body = {"messages": [msg("user", "u"), msg("assistant", "a")] * 5}
        result = trim(
            body, max_tokens=10, count_tokens=lambda b: 5 if len(b["messages"]) in (8, 2) else 20
        )
        self.assertEqual(len(result.request["messages"]), 8)

    def test_immutable_inputs_and_report_excludes_payload(self):
        source = fixture()
        original = deepcopy(source)
        result = trim(source, max_messages=4)
        self.assertNotIn("private", json.dumps(result.report))
        result.request["messages"][0]["content"] = "changed"
        result.request["tools"].clear()
        self.assertEqual(original, source)

    def test_invalid_budget_values(self):
        for config in (
            {"max_tokens": 20},
            {"max_bytes": -1},
            {"max_messages": True},
            {"max_tokens": 1, "count_tokens": lambda _: -1},
            {"max_tokens": 1, "count_tokens": lambda _: False},
            {"count_tokens": lambda _: 10},
        ):
            with self.assertRaises(ValueError):
                trim(fixture(), **config)

    def test_ambiguous_or_malformed_bodies(self):
        for body in (
            None,
            {},
            {"messages": []},
            {"input": "text"},
            {**fixture(), "input": []},
            {**fixture(), "value": float("inf")},
            {**fixture(), "value": b"bytes"},
        ):
            with self.assertRaises(HistoryError):
                trim(body)
        with self.assertRaises(HistoryError):
            trim(fixture(), format="responses")

    def test_anthropic_unaffordable_exchange(self):
        body = {
            "messages": [
                msg("user", "check"),
                {
                    "role": "assistant",
                    "content": [{"type": "tool_use", "name": "count", "input": {}, "id": "id"}],
                },
                {
                    "role": "user",
                    "content": [{"type": "tool_result", "tool_use_id": "id", "content": "done"}],
                },
            ]
        }
        with self.assertRaises(BudgetError) as exc:
            trim(body, max_messages=2)
        self.assertEqual(exc.exception.report["format"], "anthropic")
        self.assertEqual(exc.exception.report["after"]["messages"], 3)
        self.assertEqual(trim(body, max_messages=3).request, body)
