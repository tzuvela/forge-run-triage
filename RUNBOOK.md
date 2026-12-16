# Runbook

How to install and run everything, in order. For what it does and why, see the README.

Tested on 16 December 2026 with the versions in the README. Model answers vary a little between runs, so expect the same kind of output rather than identical text.

## 0. What you need

- Python 3.11 or later
- A CoreWeave Forge account and an API key: **Settings → API keys** at forge.coreweave.com. Keys start with `wandb_v1_`; copy the whole key.
- Serverless Inference available on the account. One triage costs one or two calls to `gpt-oss-20b`.

## 1. Install

```bash
git clone https://github.com/tzuvela/forge-run-triage
cd forge-run-triage
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## 2. Configure

```bash
cp .env.example .env
```

Put your key in `.env` as `WANDB_API_KEY`. Use the variable rather than `wandb login`: `weave` 0.54 doesn't find a key that `wandb` 0.31 saved with `wandb login`, and asks for it again on every run (`FRICTION_LOG.md`, entry 2).

## 3. Tests

```bash
.venv/bin/python -m pytest -q
```

All 36 should pass. They need no key or network, so a failure here is an install problem.

## 4. Break a training run

```bash
.venv/bin/python train.py diverge
```

It prints the run's link. Open it: `train/loss` stops being drawn at step 65, where it turned NaN. The other faults: `none`, `step_rewind` (validation metrics dropped, with a warning in the **Logs** tab), `crash` (a `KeyError`, the run turns **Failed**), `stall` (5 slow steps in epoch 2) and `killed` (the process kills itself in epoch 3, after about 30 seconds; the run shows **Running** for 6 to 8 minutes, then **Crashed**).

## 5. Triage a ticket

Wait a minute after the run finishes: Forge indexes a run's history after it ends (`FRICTION_LOG.md`, entry 3). Triage waits for that by itself, for up to two minutes.

```bash
.venv/bin/python triage.py "My loss chart just stops partway through training. Did W&B lose my data? <run link>"
```

```
Outcome: DIAGNOSE (loss_diverged)
Cited: E5, E6, E10

It looks like your training loss became NaN at step 65 and stayed NaN for the rest of the run. ...
```

Without a link, it asks once:

```bash
.venv/bin/python triage.py "My validation metrics are missing from the charts."
```

```
Triage asks: Could you send the link to one run where this happened? It's the address of the run's page in Forge.
Your reply:
```

Every triage is one trace in Weave, in the `run-triage` project; the 🍩 link it prints opens it. It shows each step (`find_run`, `collect_evidence`, `decide`, the model call with its tokens) with its inputs and outputs.

## 6. Evaluations

The first run of each dataset creates it: one training run per ticket, so every ticket points at a real run. That takes about 10 minutes, mostly waiting for the killed run to turn **Crashed**. Later runs reuse the dataset.

```bash
.venv/bin/python evaluate.py "local run" 3 --judge
.venv/bin/python evaluate.py "local run" 3 --judge --holdout
```

Each prints one line per ticket and a total:

```
3/3  expected DIAGNOSE        got DIAGNOSE loss_diverged, ...
...
Correct: 29/30. Wrong answers that got past the checks: 0.
```

The second number should always be 0. The first varies between runs: in testing, 29/30 on the development set and 22/24 on the held-out set, the misses being escalations of tickets whose right answer was "no issue found" (README, v3). Weave prints a link to the evaluation, with every ticket's trace, output and scores; the project's evaluations can be compared side by side there. `--model` evaluates another Serverless Inference model, for example `--model meta-llama/Llama-3.3-70B-Instruct`.

## 7. Recover a killed run

A killed run keeps only what reached Forge before the kill. The rest may be in the run's local folder:

```bash
.venv/bin/wandb sync --no-skip-online wandb/run-<date>-<run id>
```

Without `--no-skip-online` it uploads nothing. Expect an error about an incomplete record at the end: the kill cut off the last write. In the test, 83 of 123 steps came back, and the run's state changed to **Failed** (`FRICTION_LOG.md`, entry 4).

## 8. Reproduce the friction log

```bash
.venv/bin/python probes/structured_output.py 8
.venv/bin/python probes/fresh_run.py
```

The first sends the structured-output example from CoreWeave's docs to `gpt-oss-120b` and `gpt-oss-20b`, 8 times each (entry 1). The second logs a short run and reads it back every 5 seconds until `scan_history()` returns its rows (entry 3).

## If something goes wrong

| Symptom | Fix |
|---|---|
| `weave.init` asks for an API key | Set `WANDB_API_KEY` in `.env`; `wandb login` alone isn't enough for Weave (entry 2) |
| `401` from Forge | Wrong key, or only part of it: keys start with `wandb_v1_` |
| Triage escalates with "Forge could not return the run" | The link is mistyped, the run is in a project the key can't read, or its history wasn't indexed within two minutes: wait a minute and try again |
| Triage escalates with "The model could not decide" | Serverless Inference unreachable, out of credits, or the answer didn't match the schema. The reason is in the packet |
| A killed run stays **Running** for much longer than 8 minutes | Something else is still sending its heartbeat: a parent process that shares its `wandb-core` service (entry 5) |
| The first evaluation is slow | Normal: it waits for the killed run to turn **Crashed** |
