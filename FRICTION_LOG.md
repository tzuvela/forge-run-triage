# Friction log

Written while building this project. Each entry: what was being done, what happened, what was expected, and a suggestion. Versions: `wandb` 0.31.3, `weave` 0.54.1, `openai` 3.71.0, Python 3.13, December 2026.

## 1. Structured output from `gpt-oss-120b` on Serverless Inference is mostly unusable, with no error

**Doing:** choosing the model triage calls, on Serverless Inference with `response_format` set to a JSON schema (`client.chat.completions.parse` in the OpenAI SDK, which sends `type: json_schema`, `strict: true`).

**What happened:** `openai/gpt-oss-120b` answered with JSON that matched the schema's shape but not its meaning: fields filled with runs of whitespace, `…` and `?`, hundreds of blank lines, or a short stub (`"reply": "Hi …"`). Every response had `finish_reason: "stop"`, HTTP 200 and no error. One answer named the event `"analysis"`, the name of the model's reasoning channel in its Harmony format, which suggests the schema constraint is applied where the model expects to reason first.

The structured-output example from the docs, sent 8 times per model (`probes/structured_output.py`), twice:

| Model | `json_schema` (the docs' example) | Same prompt, no `response_format` | `json_object` mode |
|---|---|---|---|
| `openai/gpt-oss-120b` | 1/16 right | 7/8 | 8/8 |
| `openai/gpt-oss-20b` | 16/16 | | |

On triage's own schema, 6 requests per model: `gpt-oss-120b` 1/6 usable (median 39s, up to 3,792 completion tokens of padding); `gpt-oss-20b`, `Llama-3.3-70B-Instruct`, `Qwen3.6-35B-A3B` and `DeepSeek-V4-Flash-0731` 6/6 each, in 2–8s.

**Expected:** a schema-valid, sensible answer, as from the other models; or, if the combination isn't supported, an error saying so.

**Why it matters:** the junk is valid JSON, so nothing downstream fails. Triage's `verify` caught bad causes and evidence IDs, but a well-formed diagnosis with the reply `"Hi …"` would have passed and gone to the customer. `verify` now also rejects a reply too short to send.

**Workaround:** use another model for structured output; `gpt-oss-20b` worked every time. Or use `json_object` mode with `gpt-oss-120b` and validate the JSON yourself.

**Suggestion:** fix `json_schema` for `gpt-oss-120b` (the 20B model shares the format and works, so it looks like a serving configuration difference), or return an error for the unsupported combination. Until then, a line on the structured-output page saying which models support it.
