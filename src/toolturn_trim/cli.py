"""Check a request or fit complete user turns within a byte or item limit."""

import argparse
import json
import sys
from pathlib import Path

from .codec import decode, encode
from .core import trim
from .types import BudgetError, HistoryError

_HINTS = {
    "expected_user": "Supply history starting with a user request after any instructions.",
    "missing_tool_result": "Restore each matching result immediately after the assistant call.",
    "missing_result": "Include the recorded output for every pending call before the next message.",
    "orphan_tool_result": "Restore the assistant call that produced this result.",
    "orphan_result": "Restore the matching call item before this output.",
    "results_must_come_first": "Put all tool results before other content in the user message.",
    "server_side_history": "Pass a self-contained request with the full local history.",
    "output_already_exists": "Choose a new output file.",
    "invalid_budget": "Provide positive integer limits.",
    "expected_one_history": "Provide one messages or input array in a JSON object.",
    "expected_nonempty_array": "Use a nonempty array for the history.",
}


def demo():
    def lookup(key):
        return {
            "id": key,
            "type": "function",
            "function": {"name": "lookup", "arguments": json.dumps({"item": key})},
        }

    def result(key, qty):
        return {"role": "tool", "tool_call_id": key, "content": str(qty)}

    return {
        "model": "offline-demo",
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "lookup",
                    "parameters": {"type": "object", "properties": {"item": {"type": "string"}}},
                },
            }
        ],
        "messages": [
            {"role": "developer", "content": "Report stock only from the inventory tool."},
            {"role": "user", "content": "How many pencils?"},
            {"role": "assistant", "tool_calls": [lookup("pencil")]},
            result("pencil", 8),
            {"role": "assistant", "content": "Eight pencils."},
            {"role": "user", "content": "Compare the pens and notebooks."},
            {"role": "assistant", "tool_calls": [lookup("pen"), lookup("notebook")]},
            result("notebook", 4),
            result("pen", 11),
        ],
    }


def _print(report, as_json):
    if as_json:
        print(json.dumps(report, indent=2))
        return
    if "error" in report:
        detail = f" at item {report['index']}" if report.get("index") is not None else ""
        code = report["error"]
        print(code + detail, file=sys.stderr)
        if code in _HINTS:
            print(_HINTS[code], file=sys.stderr)
        return
    old, new = report["before"], report["after"]
    if not report["fits"]:
        print(
            "Budget exceeded. The latest turn and pinned instructions require "
            f"{new['messages']} items and {new['bytes']} bytes. No file written.",
            file=sys.stderr,
        )
        return
    print(
        f"{report['format']} | {old['messages']} -> {new['messages']} items | "
        f"{old['bytes']} -> {new['bytes']} bytes"
    )
    noun = "exchange" if new["calls"] == 1 else "exchanges"
    print(f"Kept {new['turns']} of {old['turns']} turns and {new['calls']} complete tool {noun}.")
    if "naive_slice" in report:
        print("Keeping the last six messages would leave a result without its tool call.")
    if not report["written"]:
        print("Preview only. Use --out with a new path to save the request.")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="toolturn-trim", description=__doc__, allow_abbrev=False)
    parser.add_argument("request", nargs="?", help="UTF-8 request JSON file or - for stdin")
    parser.add_argument(
        "--format", choices=("auto", "chat", "anthropic", "responses"), default="auto"
    )
    parser.add_argument(
        "--max-messages", type=int, help="cap the number of messages or input items"
    )
    parser.add_argument("--max-bytes", type=int, help="cap the entire compact UTF-8 request")
    parser.add_argument("--out", type=Path, help="write the request to a new file on success")
    parser.add_argument("--json", action="store_true", help="print a machine-readable report")
    parser.add_argument(
        "--demo", action="store_true", help="use a built-in chat with parallel calls"
    )
    args = parser.parse_args(argv)
    if args.demo == (args.request is not None):
        parser.error("provide a request file or --demo")
    if args.demo and args.max_bytes is None and args.max_messages is None:
        args.max_messages = 7
    try:
        if args.demo:
            body = demo()
        else:
            raw = (
                sys.stdin.buffer.read() if args.request == "-" else Path(args.request).read_bytes()
            )
            body = decode(raw)
        result = trim(
            body, max_messages=args.max_messages, max_bytes=args.max_bytes, format=args.format
        )
        report = result.report
        if args.demo and args.max_messages == 7:
            # Even keeping the developer instruction, the tail starts on a tool result.
            items = body["messages"]
            try:
                trim({**body, "messages": items[:1] + items[-6:]})
            except HistoryError as exc:
                report["naive_slice"] = exc.code
        if args.out:
            content = encode(result.request)
            with args.out.open("xb") as stream:
                stream.write(content)
        report["written"] = args.out is not None
    except BudgetError as exc:
        _print({**exc.report, "written": False}, args.json)
        return 1
    except HistoryError as exc:
        _print({"error": exc.code, "index": exc.index, "written": False}, args.json)
        return 2
    except (OSError, ValueError, RecursionError) as exc:
        if isinstance(exc, FileExistsError):
            code = "output_already_exists"
        elif isinstance(exc, OSError):
            code = "file_error"
        elif isinstance(exc, RecursionError):
            code = "invalid_json"
        else:
            code = "invalid_budget"
        _print({"error": code, "written": False}, args.json)
        return 2
    _print(report, args.json)
    return 0
