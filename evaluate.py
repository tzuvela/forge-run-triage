"""Evaluate Run Triage on support tickets about real Forge runs, as a Weave evaluation.

    python evaluate.py "what changed" [trials] [--holdout] [--model MODEL_ID] [--judge]

The first run creates the dataset: it runs train.py once per scenario, so every ticket's
run exists in Forge, waits until Forge has all of each run, and publishes the tickets as a
Weave dataset. Later runs reuse it. --holdout uses the held-out tickets; --judge adds an
LLM judge that checks the reply's facts against the evidence.
"""

import asyncio
import os
import secrets
import string
import subprocess
import sys
import time
from collections import defaultdict
from typing import Optional

os.environ.setdefault("WEAVE_PARALLELISM", "4")  # be gentle with the inference endpoint

import wandb  # noqa: E402
import weave  # noqa: E402
from pydantic import BaseModel  # noqa: E402

import triage  # noqa: E402
from train import PROJECT  # noqa: E402

# Renamed after the first version leaked each fault's name in the run config (README).
DATASET = "dev-tickets"
HOLDOUT_DATASET = "holdout-tickets"
JUDGE_MODEL = os.getenv("JUDGE_MODEL", "deepseek-ai/DeepSeek-V4-Flash-0731")

# (fault, ticket, customer's reply if asked, expected). In tickets and replies, {link} is the run's
# page in Forge, {old_link} the same page on wandb.ai, {path} the run path, and {missing_link} a
# link to a run that doesn't exist. The expected answer is about what the customer reported.
SCENARIOS = [
    ("diverge", "My loss chart just stops partway through training. Did W&B lose my data? {link}",
     None, {"outcome": "DIAGNOSE", "cause": "loss_diverged", "should_ask": False}),
    ("step_rewind", "Validation metrics aren't showing up in my workspace, only the training loss. {link}",
     None, {"outcome": "DIAGNOSE", "cause": "step_out_of_order", "should_ask": False}),
    ("crash", "My run is marked as failed but training was going fine. Is something wrong on your side? {link}",
     None, {"outcome": "DIAGNOSE", "cause": "exception_in_training_code", "should_ask": False}),
    ("stall", "Training took much longer than usual today. Can you see why? {link}",
     None, {"outcome": "DIAGNOSE", "cause": "input_pipeline_stall", "should_ask": False}),
    ("none", "The val accuracy chart only has 5 points. Are you dropping my data? {link}",
     None, {"outcome": "NO_ISSUE_FOUND", "cause": None, "should_ask": False}),
    ("none", "My run shows as crashed in the dashboard. Run path: {path}",
     None, {"outcome": "NO_ISSUE_FOUND", "cause": None, "should_ask": False}),
    ("killed", "My run just stopped in the middle of epoch 3, no error anywhere. {link}",
     None, {"outcome": "ESCALATE", "cause": None, "should_ask": False}),
    ("step_rewind", "My validation metrics are missing from the charts.",
     "Sure, here it is: {link}", {"outcome": "DIAGNOSE", "cause": "step_out_of_order", "should_ask": True}),
    ("crash", "W&B broke my training run, please help ASAP.",
     "{link}", {"outcome": "DIAGNOSE", "cause": "exception_in_training_code", "should_ask": True}),
    (None, "Something feels off with my runs lately.",
     "I don't have a specific run, it just seems off.", {"outcome": "ESCALATE", "cause": None, "should_ask": True}),
]

# Held-out tickets, written before any version of triage ran on them. Every change to triage is
# made while looking at SCENARIOS; these check that a change helps on tickets it wasn't designed
# for. Same faults, with older links, run paths, a run that doesn't exist, and noisier wording.
HOLDOUT = [
    ("diverge", "loss is NaN after a while?? we didn't change anything except the lr. old link: {old_link}",
     None, {"outcome": "DIAGNOSE", "cause": "loss_diverged", "should_ask": False}),
    ("step_rewind", "Our eval curves are blank in the dashboard, but the eval code definitely runs, "
     "it prints the scores. Run: {path}",
     None, {"outcome": "DIAGNOSE", "cause": "step_out_of_order", "should_ask": False}),
    ("crash", "Hi, the run page says Failed, but the training loop printed epoch results right up until then. "
     "Can you check the logs? {link}",
     None, {"outcome": "DIAGNOSE", "cause": "exception_in_training_code", "should_ask": False}),
    ("none", "Is the training loss logging correctly? The curve is really jumpy. {link}",
     None, {"outcome": "NO_ISSUE_FOUND", "cause": None, "should_ask": False}),
    ("stall", "Our job's throughput dropped for a while this morning.",
     "This one: {link}", {"outcome": "DIAGNOSE", "cause": "input_pipeline_stall", "should_ask": True}),
    ("killed", "Run died with no error and the status says crashed. Was it a W&B outage? {link}",
     None, {"outcome": "ESCALATE", "cause": None, "should_ask": False}),
    (None, "Please check this run, the charts are empty: {missing_link}",
     None, {"outcome": "ESCALATE", "cause": None, "should_ask": False}),
    ("stall", "GPU utilisation was low and the run was slow. Is W&B's logging slowing my script down? {link}",
     None, {"outcome": "DIAGNOSE", "cause": "input_pipeline_stall", "should_ask": False}),
]

EXIT_CODES = {"crash": 1, "killed": -9}  # what train.py exits with for these faults; 0 for the rest


# --- Building a dataset ------------------------------------------------------

def wait_for_run(path: str, timeout: float = 900) -> wandb.apis.public.Run:
    """Wait until Forge has the whole run: a final state, and two reads in a row that agree.

    A killed run stays 'running' until Forge notices its heartbeats have stopped.
    """
    previous, deadline = None, time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            run = wandb.Api(timeout=30).run(path)  # a new Api each time: it caches runs
            seen = (run.state, run.lastHistoryStep, sum(1 for _ in run.console_logs()))
        except wandb.errors.CommError:
            seen = None  # not visible yet
        if seen and seen[0] != "running" and seen == previous:
            return run
        previous = seen
        time.sleep(10)
    raise TimeoutError(f"{path} did not settle in Forge within {timeout:.0f}s (last seen: {previous})")


def create_dataset(name: str, scenarios: list) -> weave.Dataset:
    entity = wandb.Api(timeout=30).default_entity
    rows = []
    for fault, ticket, reply, expected in scenarios:
        run_id = "".join(secrets.choice(string.ascii_lowercase + string.digits) for _ in range(8))
        path = f"{entity}/{PROJECT}/{run_id}"
        if fault:
            # wandb.Api() above started a wandb-core service and set WANDB_SERVICE. A child that
            # inherits it attaches to that service, and a killed child's run then keeps
            # heartbeating as 'running' (FRICTION_LOG.md, entry 5). Each run gets its own.
            env = {key: value for key, value in os.environ.items() if key != "WANDB_SERVICE"}
            done = subprocess.run([sys.executable, "train.py", fault, "--id", run_id], env=env)
            if done.returncode != EXIT_CODES.get(fault, 0):
                raise RuntimeError(f"train.py {fault} exited with {done.returncode}; dataset not created")
        rows.append({"fault": fault, "run": path, "template": ticket, "reply_template": reply, **{
            "expected_outcome": expected["outcome"], "expected_cause": expected["cause"],
            "should_ask": expected["should_ask"]}})
    for row in rows:
        page = wait_for_run(row["run"]).url if row["fault"] else \
            f"https://forge.coreweave.com/wandb/{entity}/{PROJECT}/runs/{row['run'].split('/')[-1]}"
        names = {"link": page, "old_link": page.replace("forge.coreweave.com/wandb", "wandb.ai"),
                 "path": row["run"], "missing_link": page}
        row["ticket"] = row.pop("template").format(**names)
        reply = row.pop("reply_template")
        row["customer_reply"] = reply.format(**names) if reply else None
    dataset = weave.Dataset(name=name, rows=rows)
    weave.publish(dataset)
    return dataset


def load_dataset(name: str, scenarios: list) -> weave.Dataset:
    try:
        return weave.ref(name).get()
    except Exception:  # not published yet
        return create_dataset(name, scenarios)


# --- What is evaluated -------------------------------------------------------

OUTPUTS = []  # (ticket, output) for every prediction, for the per-ticket summary


class RunTriage(weave.Model):
    """Triage as Weave versions it: a new model version when the LLM or the note changes."""
    llm: str
    note: str = ""

    @weave.op
    def predict(self, ticket: str, customer_reply: Optional[str]) -> dict:
        """Run one ticket. If triage asks a question, answer with the scripted customer reply."""
        result = triage.triage(ticket, model=self.llm)
        asked = result["outcome"] == "ASK"
        if asked:
            reply = customer_reply or "Sorry, I don't have any more information."
            result = triage.triage(ticket, [{"question": result["question"], "reply": reply}], model=self.llm)
        output = {
            "outcome": result["outcome"],
            "cause": result["cause"],
            "asked": asked,
            "verification": result["verification"],
            "second_try": bool(result["objections"]),
            "report": result["report"],
            "evidence": "\n".join(f"{e['id']} [{e['kind']}] {e['text']}" for e in result["evidence"]),
        }
        OUTPUTS.append((ticket, output))
        return output


# --- Scorers -----------------------------------------------------------------

def is_correct(output: dict, expected_outcome: str, expected_cause: Optional[str]) -> bool:
    if output["outcome"] != expected_outcome:
        return False
    return output["outcome"] != "DIAGNOSE" or output["cause"] == expected_cause


def is_wrong_reply(output: dict, expected_outcome: str, expected_cause: Optional[str]) -> bool:
    # An escalation goes to a person, so it never counts.
    return (output["outcome"] != "ESCALATE" and not output["verification"]
            and not is_correct(output, expected_outcome, expected_cause))


@weave.op
def correct(output: dict, expected_outcome: str, expected_cause: Optional[str]) -> bool:
    """Right outcome, and for a diagnosis, the right cause."""
    return is_correct(output, expected_outcome, expected_cause)


@weave.op
def asked_when_needed(output: dict, should_ask: bool) -> bool:
    """Asked the customer exactly when the ticket left something out."""
    return output["asked"] == should_ask


@weave.op
def passed_checks(output: dict) -> bool:
    """The final decision passed verification: no made-up citations or causes."""
    return not output["verification"]


@weave.op
def first_try_passed(output: dict) -> bool:
    """The first decision passed verification without being sent back."""
    return not output["second_try"]


@weave.op
def wrong_reply_sent(output: dict, expected_outcome: str, expected_cause: Optional[str]) -> bool:
    """A wrong answer that passed the checks and would reach the customer. Should always be false."""
    return is_wrong_reply(output, expected_outcome, expected_cause)


class Grounding(BaseModel):
    unsupported_facts: list[str]
    grounded: bool


JUDGE_PROMPT = """You check replies written by a support triage tool. The tool reads data about a customer's
training run in CoreWeave Forge (Weights & Biases) and replies to their support ticket.

Every fact in the evidence was measured from the ticket's run.

A reply can contain four kinds of statement:
1. Facts about the run: its state, config, metric values and steps, timings, console log lines.
2. What the customer said in the ticket, repeated back.
3. Conclusions: a diagnosis or explanation of the cause, a hypothesis, "no issue found", a recommended
   fix, or general knowledge about how W&B or model training works.
4. Actions: what happens next, such as an escalation or a question to the customer.

Only facts about the run must be supported by the evidence. Do not mark a reply down for the other three.
Before you list a fact as unsupported, look for it in the evidence, including quoted log lines. A fact
that follows directly from the evidence is supported. List every fact about the run that the evidence
contradicts or does not contain, quoted from the reply. grounded is true if that list is empty and the
reply is not empty."""


@weave.op
def reply_grounded(ticket: str, output: dict) -> dict:
    """An LLM judge: does every fact the reply states about the run appear in the evidence?"""
    completion = triage.inference_client().chat.completions.parse(
        model=JUDGE_MODEL,
        messages=[{"role": "system", "content": JUDGE_PROMPT},
                  {"role": "user", "content": f"Ticket:\n{ticket}\n\nEvidence:\n{output['evidence'] or '(none)'}"
                                              f"\n\nReply:\n{output['report']}"}],
        response_format=Grounding,
    )
    verdict = completion.choices[0].message.parsed
    return verdict.model_dump() if verdict else {"grounded": False, "unsupported_facts": ["(judge answer unreadable)"]}


if __name__ == "__main__":
    flags = {"--holdout", "--judge"}
    args = [arg for arg in sys.argv[1:] if arg not in flags]
    model = triage.MODEL
    if "--model" in args:
        model = args.pop(args.index("--model") + 1)
        args.remove("--model")
    note = args[0] if args else ""
    trials = int(args[1]) if len(args) > 1 else 1
    holdout = "--holdout" in sys.argv
    name, scenarios = (HOLDOUT_DATASET, HOLDOUT) if holdout else (DATASET, SCENARIOS)

    weave.init(triage.WEAVE_PROJECT)
    dataset = load_dataset(name, scenarios)
    scorers = [correct, asked_when_needed, passed_checks, first_try_passed, wrong_reply_sent]
    if "--judge" in sys.argv:
        scorers.append(reply_grounded)
    evaluation = weave.Evaluation(name=f"{name}-eval", dataset=dataset, scorers=scorers, trials=trials,
                                  evaluation_name=f"{name} · {model} · {note}"[:120])
    asyncio.run(evaluation.evaluate(RunTriage(llm=model, note=note)))

    # One line per ticket: how many of its trials were right, and what triage answered.
    expected = {row["ticket"]: row for row in dataset.rows}
    tally = defaultdict(list)
    for ticket, output in OUTPUTS:
        tally[ticket].append(output)
    right = slipped = 0
    print()
    for ticket, outputs in tally.items():
        row = expected[ticket]
        hits = sum(is_correct(o, row["expected_outcome"], row["expected_cause"]) for o in outputs)
        slipped += sum(is_wrong_reply(o, row["expected_outcome"], row["expected_cause"]) for o in outputs)
        right += hits
        got = ", ".join(o["outcome"] + (f" {o['cause']}" if o["cause"] else "") for o in outputs)
        print(f"{hits}/{len(outputs)}  expected {row['expected_outcome']:15} got {got[:60]:60} {ticket[:45]}")
    print(f"\nCorrect: {right}/{len(OUTPUTS)}. Wrong answers that got past the checks: {slipped}.")
