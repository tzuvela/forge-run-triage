# Forge Run Triage

A training job with reproducible faults that logs to CoreWeave Forge (W&B Models), and a tool that answers support tickets about its runs from the runs' own data. The tool calls a model on Forge Serverless Inference, every triage is a trace in W&B Weave, and it is evaluated with Weave evaluations on tickets about real runs.

Tested with Python 3.13, `wandb` 0.31.3, `weave` 0.54.1, `openai` 3.71.0 and `openai/gpt-oss-20b` on Serverless Inference, in December 2026.

## Results in Forge

- Training runs: [`tzuvela/faulty-training`](https://forge.coreweave.com/wandb/tzuvela/faulty-training). Each run's name starts with its fault, and the fault is also a tag.
- Triage traces and evaluations: the Weave project [`tzuvela/run-triage`](https://wandb.ai/tzuvela/run-triage/weave) (Weave prints `wandb.ai` links; see the friction log, entry 2). Each evaluation is named after its ticket set, model and version, for example `dev-tickets · openai/gpt-oss-20b · v3`, and shows every ticket's trace, output and scores:

  | Version | Development | Held-out |
  |---|---|---|
  | v2 | [evaluation](https://wandb.ai/tzuvela/run-triage/r/call/01a28108-a51e-71d7-9d47-95eea69cdc48) | [evaluation](https://wandb.ai/tzuvela/run-triage/r/call/01a28113-3a6f-7b11-bbc5-00b0bca2eb4b) |
  | v3 (current) | [evaluation](https://wandb.ai/tzuvela/run-triage/r/call/01a2810d-642f-7e13-9a64-237baf88f82c) | [evaluation](https://wandb.ai/tzuvela/run-triage/r/call/01a28111-158a-71c5-bb52-a09976153e7e) |
  | v4 (reverted) | [evaluation](https://wandb.ai/tzuvela/run-triage/r/call/01a28115-1fcf-769c-9e05-4a56a03c53c3) | [evaluation](https://wandb.ai/tzuvela/run-triage/r/call/01a28116-5b21-72bf-8f8f-64ac5681a061) |

  v1's evaluations use the superseded `triage-tickets` dataset (below).

## Stage 1: a training job with the faults customers report

`train.py` trains a two-layer network in NumPy on a toy problem (two interleaved half-moons), so it runs anywhere without a GPU, and logs it to Forge. Each fault is one a customer could report as a W&B problem:

| Fault | What the code does | What the customer sees | What the run's data shows |
|---|---|---|---|
| `none` | trains normally | | a finished run, finite metrics, a clean console log |
| `diverge` | learning rate 12, 60 times the normal one | the loss chart stops partway | `train/loss` is NaN from step 65 |
| `step_rewind` | logs validation metrics with `step=epoch`, behind the training step | no validation charts | the SDK's warning in the console log: *"Tried to log to step 0 that is less than the current step 40 ... this data will be ignored"* |
| `crash` | a renamed key raises `KeyError` in epoch 3 | the run is marked **Failed** | state `failed`, and a traceback in the console log |
| `stall` | the data loader waits 3 seconds on 5 batches of epoch 2 | a slow run | 5 steps of 3 s each, against a median step of 0.2 ms |
| `killed` | the process kills itself with `SIGKILL` in epoch 3, as the OOM killer would | **Running** for 6 to 8 minutes, then **Crashed**, with no error anywhere | state `crashed`, a stale heartbeat, a clean console log |

## Stage 2: Run Triage

`triage.py` takes a support ticket and ends in one of four outcomes: **DIAGNOSE** (a cause from `playbook.py`, citing evidence), **NO_ISSUE_FOUND**, **ASK** (one question to the customer, then carry on with the answer) or **ESCALATE** (a packet for an engineer).

1. `find_run` finds the run in the ticket: a Forge link, an older `wandb.ai` link or a run path. If there's none, triage asks for one, once.
2. `collect_evidence` reads the run with the public API (`wandb.Api().run()`: state, heartbeat, config, the full history with `scan_history()`, the console log with `console_logs()`) and turns it into numbered facts. Python measures everything: NaN values, slow steps against the median, the SDK's warnings, the last traceback.
3. `decide` makes one call to Serverless Inference, with structured output: an outcome, a cause, the evidence IDs it rests on, and the reply.
4. `check_decision` checks the decision deterministically. A diagnosis must cite every kind of evidence its playbook cause requires; "no issue found" must cite the run's state, a metric or a clean log, and fails if the evidence shows any problem; and text for the customer must be long enough to send and must not quote evidence IDs.
5. A rejected decision goes back to the model once, with the reasons. If the second one fails too, triage escalates. Python writes every escalation packet (the checks that failed, the evidence, the ticket, and the model's notes marked as unverified), so a rejected answer can't reach the customer.

Each step is a Weave op, so every triage is one trace, with the model call's prompt, output, tokens and latency inside it.

This is the evidence for a killed run, as triage collected it for a development ticket:

```
E1 [run_summary] Run tzuvela/faulty-training/sllofkrk has state 'crashed'. It logged 121 steps over 30.1s.
E2 [config] Config: batch_size=32, epochs=5, hidden_units=32, learning_rate=0.2, optimizer=sgd
E3 [run_crashed] The run's state is 'crashed': it stopped before finishing (last heartbeat 2026-12-16T22:37:18Z, 9 minutes ago).
E4 [metric_logged] epoch: 2 values, steps 40 to 81, last value 1.
E5 [metric_logged] train/learning_rate: 119 values, steps 0 to 120, last value 0.2.
E6 [metric_logged] train/loss: 119 values, steps 0 to 120, last value 0.365.
E7 [metric_logged] val/accuracy: 2 values, steps 40 to 81, last value 0.886.
E8 [metric_logged] val/loss: 2 values, steps 40 to 81, last value 0.2579.
E9 [log_without_errors] The console log has 3 lines, no traceback and no warning that logged data was ignored.
```

No playbook cause fits a run that stopped with no error, so the right answer is to escalate: someone needs to look at the machine it ran on (memory, preemption, the scheduler's logs), which triage can't see.

## Evaluation

`evaluate.py` runs triage over two sets of tickets as a Weave evaluation. Each ticket is about a real run: building a set runs `train.py` once per ticket, waits until Forge has all of each run, and publishes the tickets as a Weave dataset. The **development** set (10 tickets) is what every change was made against. The **held-out** set (8 tickets, `--holdout`: older links, run paths, a link to a run that doesn't exist, noisier wording) was written and committed before any version of triage ran on it. Every version was run three times per ticket. In v3's evaluations, a triage (reading the run, and one or two model calls) took 11 to 17 seconds on average, four tickets at a time.

| Version | Development | Held-out | Wrong answers past the checks | Replies to customers quoting evidence IDs | Judge: grounded |
|---|---|---|---|---|---|
| v1: first version | 30/30, not valid: the run config named the fault | | 0 | | 14/30 (first judge) |
| v2: the fault out of the runs; two prompt rules | 30/30 | 24/24 | 0 | 15 of 42 | 26/30, 21/24 |
| v3: `check_decision` rejects quoted evidence IDs (current) | 29/30 | 22/24 | 0 | 0 of 39 | 29/30, 21/24 |
| v4: v3, and the schema and the rejection say where IDs belong (reverted) | 27/30 | 21/24 | 0 | 0 of 36 | 25/30, 21/24 |

The judge's scores are from `DeepSeek-V4-Flash-0731` with its second prompt, except v1's. v2's development evaluation ran with the first judge, so its replies were scored again afterwards.

"Wrong answers past the checks" are wrong diagnoses or "no issue found" replies that passed `check_decision` and would reach the customer. An escalation goes to a person, so it never counts.

**v1 was right for the wrong reason.** It scored 30/30, but the training script put the fault's name in the run config (`fault=killed`), and triage reads the config. One reply said so: *"the config shows `fault=killed`"*. The crash fault had a comment on its failing line, which the traceback printed: *"the bug is in the training code, not in W&B"*. The fault is now a tag, which triage doesn't read, the comment moved up a line, and both ticket sets were rebuilt from new runs under new names. One trace of the problem remains: the project is called `faulty-training`, which says something is wrong, though not what.

**v2: two prompt rules from reading the judge's rejections.** A "no issue found" reply had invented a cause ("a sync hiccup") and told the customer to clear their cache, and a NaN loss became "infinite". The prompt now says not to guess why the customer saw something different, and to give values exactly as the evidence does.

**v3: evidence IDs in replies.** Reading all 30 of v2's development replies by hand showed what the judge doesn't look for: 8 of the 24 replies meant for a customer quoted internal evidence IDs, such as *"The warning in the console (evidence E5) shows..."* or *"Evidence E6 shows exactly 5 val/accuracy entries"*, though the prompt forbids it. `check_decision` now rejects text for the customer that quotes an ID, which sends it back to the model once with the reason. No reply quoted one since, but the second tries didn't always recover: the model quoted the IDs again, dropped its citations along with them, or escalated by itself. That cost 1 right answer of 30 on the development set and 2 of 24 on the held-out set, all on "no issue found" tickets. An escalated ticket is answered by a person, and a reply that quotes internal IDs looks broken to a customer, so v3 stays, but the cost is real.

**v4 was reverted.** I tried to make the second try work: the reply's schema description says no IDs, and the rejection says to keep citing them in the evidence field. It was designed after seeing v3's held-out misses, so the held-out set wasn't new to it, and the rule for keeping it was set before it ran: at least as many right as v3 on both sets, with no wrong answers past the checks. It got 27/30 and 21/24; on its second tries the model quoted the same IDs again. The samples are small, and three tickets in 54 may be noise, but the rule said revert. A fix that doesn't depend on the model is the next step: Python can take bracketed IDs such as "(E5)" out of a reply, and reject only what's left.

**What the held-out tickets found.** On the ticket whose link points to a run that doesn't exist, v4's model answered "no issue found" three times; `check_decision` caught each one, because the evidence says the run couldn't be read, and the ticket was escalated. Neither the checks nor the judge look at the fix a reply recommends: in one held-out reply, the model recommended `log({"eval/loss": loss}, step=current_epoch)`, the very pattern that dropped the customer's data. The playbook's fix is data, so Python could put it in the reply word for word instead.

**The judge.** `check_decision` checks the structure of a decision, not every sentence of the reply. `reply_grounded`, an LLM judge, does: every fact the reply states about the run must be in the evidence. Its first version, `Llama-3.3-70B-Instruct`, found 14 of v1's 30 replies grounded. I read every rejection: two were real (the invented sync problem and "infinite"), and most of the rest were the judge counting diagnoses, the customer's own words, or a log line that was in the evidence as unsupported facts. Its prompt now names those as not facts about the run, and tells it to look for a quoted line before it flags one. On the same 30 replies, Llama with the new prompt found 18 grounded, and `DeepSeek-V4-Flash-0731` found 27; of DeepSeek's 3 rejections, 1 was right (a "spike" in a learning rate that was 12 throughout), 1 borderline and 1 too strict. DeepSeek is now the judge. On v2's development replies it found 26 of 30 grounded; of its 4 rejections, 1 was right (an escalation note said "train/epoch 2, 119 logged steps", where the evidence has an `epoch` of 1 and 121 steps) and 3 were too strict (two diagnoses, and "no slow steps" in an escalation, which is true but shown only by the absence of a slow-step fact). The judge's scores are a pointer to replies worth reading, not a measure on their own.

## What I found about Forge

`FRICTION_LOG.md` has the details, reproductions and suggestions. In short:

1. **`gpt-oss-120b`'s structured output on Serverless Inference is mostly junk, with no error**: valid JSON full of whitespace and `…`, 1 usable answer in 16 on the docs' own example, against 16 in 16 for `gpt-oss-20b`. The same prompt without a schema works. This is why triage uses `gpt-oss-20b`, and why `check_decision` rejects a reply too short to send.
2. **`wandb login` doesn't log Weave in.** `wandb` 0.31 saves the key for `api.forge.coreweave.com`; `weave` 0.54 looks only for `api.wandb.ai`, and prompts for a key on every run. Setting `WANDB_API_KEY` works for both.
3. **Right after a run finishes, `scan_history()` returns nothing, for about a minute, without an error**, while `history()` returns every row. `fetch_run` waits until the history is indexed.
4. **A killed run's data is only partly recoverable**: `wandb sync` skips it unless given `--no-skip-online`. With the flag, it recovered 83 of 123 steps, then suggested `wandb beta sync --live` for a process that was dead.
5. **Reading runs with `wandb.Api()` sets `WANDB_SERVICE`**, so training jobs started afterwards share the reader's service, and a killed one keeps heartbeating as `running`.

## Design notes

- **Python measures, the model interprets, Python checks.** Only `decide` calls a model. `find_run` is a regular expression, `collect_evidence` turns the run into numbered facts, and `check_decision` is deterministic. Rules the model broke, such as quoting evidence IDs, became checks.
- **Why a model at all?** For a clean fault signature, a threshold would do. The model earns its place reading a vague ticket, matching it to the run (a customer who says "W&B broke my run" when their code raised `KeyError`), deciding when to ask, and writing the reply.
- **Bounded loops.** At most one question to the customer, and one second try after a rejection.
- **Fail closed on runs.** `fetch_run` reads until Forge has indexed the run's history, for up to two minutes. If Forge can't return the run (a wrong link, a project the key can't read, a run still being indexed), the reason becomes the evidence, and `check_decision` won't accept a diagnosis or "no issue found" without real evidence, so triage escalates with the reason instead of crashing.
- **The playbook is data.** `playbook.py` lists each cause, what it looks like, its fix and the evidence it needs; adding a cause doesn't touch the prompt.
- **A killed run is escalated, not diagnosed.** The data shows that the run stopped, not why. A support engineer would ask about the machine, so that is where triage hands over.

The deterministic parts are covered by 36 tests, including end-to-end ones with Forge and the model replaced by scripted fakes: `.venv/bin/python -m pytest -q`.

## Run it

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
cp .env.example .env   # add your Forge API key
.venv/bin/python train.py diverge
.venv/bin/python triage.py "My loss chart just stops partway through training. <run link>"
.venv/bin/python evaluate.py "what changed" 3 --judge
```

**To run it, follow `RUNBOOK.md`.**
