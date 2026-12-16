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

## 2. `wandb login` doesn't log Weave in: `weave.init()` asks for the key again, every time

**Doing:** logging in once with `wandb login`, as the Forge quickstart shows, then running a script that calls `weave.init()`.

**What happened:** `wandb login` saved the key in `~/.netrc` under `machine api.forge.coreweave.com` and confirmed: *"Currently logged in as: tino-zuvela (tzuvela) to https://api.forge.coreweave.com"*. `wandb.Api()` then worked. `weave.init("run-triage")` didn't find the key and started a login: *"Please login to Weights & Biases (https://wandb.ai) to continue... You can find your API key in your browser here: https://wandb.ai/authorize?ref=weave"*, then a key prompt. It saved nothing, so it asked again on the next run. In a job with no terminal, the prompt gets no answer. (In this project's sandbox a proxy added the key to every request, so the run carried on after the prompt; what happens without one wasn't observed.)

**Cause, from the source:** the two packages disagree on the default server. `wandb` 0.31.3 uses `https://api.forge.coreweave.com` (`wandb/sdk/lib/urls.py`) and, when reading `.netrc`, falls back to the `api.wandb.ai` entry. `weave` 0.54.1 uses `https://api.wandb.ai` (`weave/trace/env.py`) and looks only for that entry. So a key saved by an older `wandb` works for both, and a key saved by the current one works only for `wandb`.

Weave's links also point to `wandb.ai` (*"View Weave data at https://wandb.ai/tzuvela/run-triage/weave"*), while `wandb` prints `forge.coreweave.com` links for the same account.

**Expected:** one login for both, as the docs imply: the Serverless Inference examples call `weave.init()` with the same key.

**Workaround:** set `WANDB_API_KEY` (the quickstart's first option); both packages read it.

**Suggestion:** have `weave` read the `.netrc` entry for `api.forge.coreweave.com` too (the host mapping already exists in `wandb/sdk/lib/urls.py`), and print Forge links.

## 3. Right after a run finishes, `scan_history()` returns no rows, without an error

**Doing:** reading a run with the public API as soon as `train.py` finished, to triage it.

**What happened:** `run.state` was `finished` and `run.historyLineCount` was 100, but `scan_history()` returned no rows, `lastHistoryStep` was `-1` and `summary` was empty. `history()`, which samples, returned all 100 rows. About a minute later everything was there (`probes/fresh_run.py`):

```
    2s after finish: state=finished  historyLineCount=100  lastHistoryStep=-1  summary keys=0  history()=100 rows  scan_history()=0 rows
   54s after finish: state=finished  historyLineCount=100  lastHistoryStep=-1  summary keys=0  history()=100 rows  scan_history()=0 rows
   63s after finish: state=finished  historyLineCount=100  lastHistoryStep=99  summary keys=5  history()=100 rows  scan_history()=100 rows
```

`scan_history()` pages up to `lastHistoryStep`, so while that is `-1` it reads nothing.

**Why it matters:** anything that reads a run as soon as it finishes (an evaluation, a report, a support tool) sees an empty run that looks complete. Triage would have told the customer their run logged nothing.

**Workaround:** wait until `lastHistoryStep` is set whenever `historyLineCount` is above 0; `fetch_run` in `triage.py` does, and fails with the reason after two minutes.

**Suggestion:** have `scan_history()` raise or warn when `historyLineCount` is above 0 but `lastHistoryStep` is `-1`, and say in its docstring that a just-finished run can read as empty.

## 4. A killed run: no data until `wandb sync`, which skips it, then recovers part of it

**Doing:** killing a training process with `SIGKILL`, as the OOM killer would (`train.py killed`), then looking for its data.

**What happened:**
- The SDK's background process exited with the script. A run killed one second in showed in Forge as `running`, with no history and no console log, even though 123 steps had been logged; 6 to 8 minutes later it turned `crashed`. A run killed after 30 seconds had streamed 121 of its 123 steps first.
- The steps were in the run's local folder (`wandb/run-*/run-*.wandb`). `wandb sync <folder>` uploaded nothing: *"Skipped 1 online run(s). Include with --no-skip-online."*
- `wandb sync --no-skip-online <folder>` uploaded steps 0–82 (83 of 123) and the console log, then: *"ERROR Failed to sync all data ...: the file ends with an incomplete record. If the run is still running, retry after it finishes or use `wandb beta sync --live`."* The run's state changed from `crashed` to `failed`.

**Expected:** a crashed online run is the case where syncing the local copy helps most, so either sync it by default or name the flag in the docs for crashed runs. The error describes a run that is still running; this one was dead, and its last records were never written.

**Suggestion:** when the process that wrote the file is gone, say that the end of the file was cut off by the crash and how many steps were recovered, instead of suggesting `--live`.

## 5. Reading runs with `wandb.Api()` makes later training subprocesses share its service, and a killed one stays "running"

**Doing:** building the evaluation dataset: a script reads runs with `wandb.Api()`, then starts `train.py` as a subprocess once per scenario, one of them killed with `SIGKILL`.

**What happened:** the killed run stayed `running` in Forge, with its heartbeat still updating 9 minutes after its process died. Started from a terminal, the same fault turned `crashed` within 6 to 8 minutes. Reading a run with `wandb.Api()` starts a `wandb-core` service and sets `WANDB_SERVICE` in the script's environment:

```
before: None
after reading a run: 3-3806-unix-/tmp/wandb-3806-3811-3730865162/socket
```

Every subprocess inherits the variable, so `train.py` logged through the parent's service instead of starting its own. When `train.py` was killed, the service, still alive in the parent, kept the run's heartbeat going.

**Expected:** a read-only API call not to change how later runs are logged. Sharing a service with child processes helps in multiprocessing, but here nothing asked for it: it came from reading data.

**Why it matters:** any orchestrator that checks runs with the API and then launches training jobs (a scheduler, a sweep driver, a test harness) hides its jobs' crashes: they show as running until the orchestrator exits.

**Workaround:** start subprocesses without `WANDB_SERVICE` in their environment, as `evaluate.py` now does.

**Suggestion:** don't export `WANDB_SERVICE` from a service the public API started for itself.
