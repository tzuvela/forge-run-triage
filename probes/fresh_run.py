"""Reproduce: right after a run finishes, scan_history() returns no rows, without an error.

    python probes/fresh_run.py

Starts a short run, then reads it back every 5 seconds until scan_history() returns its rows.
FRICTION_LOG.md, entry 3, has the results.
"""

import time

import wandb
from dotenv import load_dotenv

load_dotenv()

with wandb.init(project="faulty-training", job_type="probe") as run:
    for step in range(100):
        run.log({"loss": 1 / (step + 1)})
    path = f"{run.entity}/{run.project}/{run.id}"
finished = time.monotonic()

while True:
    seen = wandb.Api().run(path)  # a new Api each time: it caches runs
    scan = sum(1 for _ in seen.scan_history())
    sampled = len(seen.history(pandas=False))
    print(f"{time.monotonic() - finished:5.0f}s after finish: state={seen.state}  historyLineCount={seen.historyLineCount}  "
          f"lastHistoryStep={seen.lastHistoryStep}  summary keys={len(dict(seen.summary))}  "
          f"history()={sampled} rows  scan_history()={scan} rows", flush=True)
    if scan == 100:
        break
    time.sleep(5)
