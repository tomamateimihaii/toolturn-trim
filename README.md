# ToolTurn Trim

**Trim an agent's history without separating a tool result from its call.** ToolTurn Trim keeps the longest sequence of recent, whole user turns that fits your budget. It checks every call and result before removing anything. Use it as a Python library before sending the next request or as an offline CLI to debug a captured request.

Supports OpenAI Chat Completions, OpenAI Responses and Anthropic Messages with client-side tools. No model calls, credentials or runtime dependencies beyond Python 3.11+.

## Try it

In a virtual environment with Git installed, run

```sh
python -m pip install git+https://github.com/tomamateimihaii/toolturn-trim.git
toolturn-trim --demo --out demo.json
```

```text
chat | 9 -> 5 items | 929 -> 645 bytes
Kept 1 of 2 turns and 2 complete tool exchanges.
Keeping the last six messages would leave a result without its tool call.
```

The example has room for seven items including a developer instruction. A simple tail slice starts in the middle of the first exchange. The check marks show what each strategy retains.

| Original history | Last six + instruction | Whole turns |
| --- | :---: | :---: |
| Developer instruction | ✓ | ✓ |
| User asks for pencil stock | | |
| Assistant calls the inventory tool | | |
| Tool returns the pencil count | **✓ orphan** | |
| Assistant answers | ✓ | |
| User asks about pens and notebooks | ✓ | ✓ |
| Assistant makes two parallel calls | ✓ | ✓ |
| Notebook result | ✓ | ✓ |
| Pen result | ✓ | ✓ |

Try `toolturn-trim --demo --max-messages 4`. The current turn and the pinned instruction need five items. The command exits with code 1 and leaves the output unwritten.

## Use it in an agent

```python
from toolturn_trim import trim

request = {
    "model": "demo",
    "messages": [
        {"role": "developer", "content": "Use metric units."},
        {"role": "user", "content": "How long is the bridge?"},
        {"role": "assistant", "content": "230 metres."},
        {"role": "user", "content": "Look up the station distance."},
    ],
}
plan = trim(request, max_messages=3, max_bytes=8192)
print(plan.request["messages"])  # Developer instruction and latest question
print(plan.report["dropped_turns"])  # 1
```

Pass `plan.request` to your client. The original dictionary is unchanged. Use `trim(request)` to check the full tool history without removing anything.

- Catch `HistoryError` for invalid or unsupported histories. Its `code` and zero-based `index` identify the problem without printing the prompt. After an interrupted tool call, recover actual results from the execution log before continuing. Repeating a tool with side effects can duplicate work.
- Catch `BudgetError` when even the latest complete turn cannot fit. Its `report["after"]` describes the shortest candidate. Increase the budget or reduce oversized tool outputs upstream.

### Token budgets

The Python API accepts a function that counts the tokens in a complete candidate request. Pass your own local tokenizer and chat template, including any tool schemas. Reserve space for the response separately.

```python
def prepare(request, count_prompt_tokens):
    return trim(
        request,
        max_tokens=12000,
        count_tokens=count_prompt_tokens,
        max_messages=200,
    ).request
```

The counter receives a copy and must return a nonnegative integer. It should be deterministic and side-effect free. For exact selection, ToolTurn Trim tries feasible cuts from longest to shortest. A custom counter can run once per candidate, even if its counts vary non-monotonically. The built-in byte and message checks scan the history once to compute sizes. Byte limits measure compact UTF-8 JSON, including top-level options, tool definitions and instructions. They don't estimate provider token usage.

## Check a saved request

```sh
toolturn-trim request.json --json
toolturn-trim request.json --max-messages 60 --max-bytes 64000 --out trimmed.json
toolturn-trim trimmed.json --format chat --json
```

Use `-` for stdin. Without `--out`, only a report is printed. The CLI writes compact JSON to a **new** file. That file includes your actual prompts, tool arguments and results. Keep it private. The report contains counts, original indices and error codes. Exit codes are 0 for success, 1 for an impossible budget and 2 for invalid input, unsupported history or file errors.

## What stays together

A turn begins with a user request. Consecutive user messages stay together. The turn includes subsequent assistant messages, intermediate reasoning items and tool exchanges until the next independent user request. A result returned in a user message stays with its call, including any feedback in that message. Every system or developer instruction is retained in order, even when it appears later in the conversation. Other top-level fields are preserved.

| Format | History field | Pairing rule |
| --- | --- | --- |
| `chat` | `messages` | Each assistant tool call must have a matching contiguous tool reply. Parallel replies can arrive in any order. |
| `responses` | `input` array | Function and custom tool calls pair with outputs by `call_id`. Reasoning items are retained with their turn. |
| `anthropic` | `messages` | All direct tool uses must be answered at the start of the next user message, before any text. |

The default `--format auto` uses the request shape. Plain text messages without provider-specific fields default to chat. Set the format explicitly for ambiguous inputs.

This is a structural check of full local request bodies. It rejects duplicate IDs, unmatched results, unfinished calls and unsupported history forms, including server-side references and provider-managed tools. It won't invent missing output, execute tools, or edit session logs. It doesn't validate every SDK field or preserve facts from dropped turns. Keep essential context in instructions or the latest question. Providers can also ignore earlier reasoning when preceding context changes.

## Reproduce the failure

[Claude Quickstarts #520](https://github.com/anthropics/claude-quickstarts/issues/520) describes truncation leaving a result with no corresponding call. [LangGraph #9556](https://github.com/langchain-ai/langgraph/issues/9556) documents a message inserted between parallel replies. The offline rail fare example builds a fresh history for each format, rejects three broken slices, and checks all 35 positive message caps across the fixtures.

```sh
git clone https://github.com/tomamateimihaii/toolturn-trim.git
cd toolturn-trim
python -m pip install .
python examples/replay.py
python -m unittest discover -s tests -v
```

See [Anthropic's tool result ordering](https://platform.claude.com/docs/en/agents-and-tools/tool-use/handle-tool-calls), [OpenAI's function calling guide](https://developers.openai.com/api/docs/guides/function-calling) and [reasoning guidance](https://developers.openai.com/api/docs/guides/reasoning) for provider-specific requirements.

[MIT license](LICENSE)
