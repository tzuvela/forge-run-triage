"""Run Triage: turn a vague support ticket about a CoreWeave Forge training run into an outcome.

    ticket -> find_run --(link found)--> collect_evidence -> decide -> verify -> DIAGNOSE
                 |                                          |   ^       |       NO_ISSUE_FOUND
                 `--(no link)--> ASK the customer once      |   `-------'       ESCALATE
                                                            `--> ASK      (rejected: decide again, once)

Python measures (collect_evidence) and checks (verify); the model interprets (decide).
A rejected decision goes back to the model once, with the reasons; a second failure is
escalated, with a packet written in Python. Every step is a Weave op, so each ticket's
triage is one trace in Weave.
"""

import math
import os
import re
import statistics
import time
import warnings
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Literal, Optional

import wandb
import weave
from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel, Field

import playbook

load_dotenv()
# Weave's OpenAI integration serializes parse() results, and pydantic warns about the parsed field. Harmless.
warnings.filterwarnings("ignore", message="Pydantic serializer warnings")

MODEL = os.getenv("TRIAGE_MODEL", "openai/gpt-oss-20b")
INFERENCE_URL = "https://api.inference.wandb.ai/v1"
WEAVE_PROJECT = os.getenv("WEAVE_PROJECT", "run-triage")
FIRST_QUESTION = "Could you send the link to one run where this happened? It's the address of the run's page in Forge."
MAX_HISTORY_ROWS = 20_000
MAX_LOG_LINES = 20_000
MIN_REPLY_WORDS = 15
EVIDENCE_ID = re.compile(r"\bE\d+\b")

# A run's page: forge.coreweave.com/wandb/ENTITY/PROJECT/runs/ID (or wandb.ai/... from older links).
RUN_LINK = re.compile(r"(?:forge\.coreweave\.com/wandb|wandb\.ai)/([\w.-]+)/([\w.-]+)/runs/([\w-]+)")
# A run path, as the run's Overview tab shows it: ENTITY/PROJECT/ID, with an 8-character ID.
RUN_PATH = re.compile(r"(?<![\w/.-])([\w-]+)/([\w.-]+)/([a-z0-9]{8})(?![\w/-])")

RULES = f"""You are a technical support engineer for CoreWeave Forge (Weights & Biases), triaging a
customer's ticket about one of their training runs. You are given the ticket and numbered evidence
measured from the run: its state, config, logged metrics and console log.

Choose one outcome:
- DIAGNOSE: a playbook cause explains the problem the customer reports. Name it and cite the evidence
  IDs that show it. In the reply, explain what happened in this run and give the playbook's fix.
- NO_ISSUE_FOUND: the run does not show the problem the customer reports. Cite the evidence that shows
  it worked, and say what the run shows. Don't guess why they saw something different; suggest they
  check it is the same run, or send what they see.
- ASK: you need one specific fact from the customer to decide. Write that one question.
- ESCALATE: the run shows a problem that no playbook cause explains. In the reply, write notes for the
  engineer who takes over: facts (with evidence IDs), hypotheses, and what is still needed.

Playbook:
{playbook.as_text()}

Cite only evidence IDs from the list, and only causes from the playbook. Do not state facts about the
run that are not in the evidence, and give values exactly as the evidence does. Put evidence IDs in the
evidence field, never in a reply to the customer: they are internal. Write replies to the customer in a
kind, plain tone, under 150 words."""


class Decision(BaseModel):
    outcome: Literal["DIAGNOSE", "NO_ISSUE_FOUND", "ASK", "ESCALATE"]
    cause: Optional[str] = Field(description="Playbook cause name, only for DIAGNOSE")
    evidence: list[str] = Field(description="IDs of the evidence items you rely on, e.g. ['E2', 'E5']")
    question: Optional[str] = Field(description="The one question to ask, only for ASK")
    reply: str = Field(description="The reply to the customer, in words, with no evidence IDs; "
                                   "or, for ESCALATE, notes for the engineer, which may cite IDs")


@dataclass
class RunData:
    """What Forge returns about one run, reduced to what triage reads."""
    path: str
    state: str
    config: dict
    history: list[dict]        # every logged row, as scan_history returns them
    console_log: Optional[str]  # what the script printed, as the run's Logs tab shows it
    heartbeat_at: Optional[str] = None
    truncated: bool = False    # history was longer than MAX_HISTORY_ROWS


# --- Evidence: plain Python over the run -------------------------------------

def fetch_run(path: str, wait_seconds: float = 120) -> RunData:
    """Read one run from Forge with the public API.

    Forge indexes a run's history a little after the run ends. Until then the run reports
    its history lines (historyLineCount) but lastHistoryStep is -1, and scan_history returns
    no rows, without an error. So wait for the index; if it never comes, fail rather than
    read an empty history.
    """
    deadline = time.monotonic() + wait_seconds
    while True:
        run = wandb.Api(timeout=30).run(path)  # a new Api each time: it caches runs
        if not run.historyLineCount or run.lastHistoryStep >= 0:
            break
        if time.monotonic() > deadline:
            raise TimeoutError(f"Forge reports {run.historyLineCount} history lines for {path} "
                               f"but hasn't indexed them yet (lastHistoryStep is -1)")
        time.sleep(5)
    history, truncated = [], False
    for row in run.scan_history(page_size=1000):
        if len(history) == MAX_HISTORY_ROWS:
            truncated = True
            break
        history.append(row)
    lines = []
    try:
        for line in run.console_logs(per_page=1000):
            lines.append(line.content)
            if len(lines) == MAX_LOG_LINES:
                break
    except wandb.errors.CommError:
        lines = []  # no console log to read: console capture off, or never uploaded
    config = {key: value for key, value in run.config.items() if not key.startswith("_")}
    return RunData(path=path, state=run.state, config=config, history=history, console_log="\n".join(lines) if lines else None,
                   heartbeat_at=run.heartbeat_at, truncated=truncated)


def is_number(value) -> bool:
    """A scalar metric value. The API may return non-finite values as strings."""
    if isinstance(value, str):
        return value in ("NaN", "Infinity", "-Infinity")
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def is_finite(value) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(value)


def heartbeat_age(heartbeat_at: Optional[str], now: Optional[datetime] = None) -> str:
    """How long ago the run's process last reported in, e.g. ', 9 minutes ago'."""
    if not heartbeat_at:
        return ""
    then = datetime.fromisoformat(heartbeat_at.replace("Z", "+00:00"))
    minutes = ((now or datetime.now(timezone.utc)) - then).total_seconds() / 60
    return f", {minutes:.0f} minutes ago" if minutes >= 1 else ", under a minute ago"


def build_evidence(run: RunData, now: Optional[datetime] = None) -> list[dict]:
    """Turn a run into numbered facts, each saying where in Forge it came from."""
    evidence = []

    def add(kind, text, source, subject=None):
        evidence.append({"id": f"E{len(evidence) + 1}", "kind": kind, "text": text,
                         "source": source, "subject": subject})

    rows = sorted((row for row in run.history if "_step" in row), key=lambda row: row["_step"])
    runtime = max((row.get("_runtime") or 0 for row in rows), default=0)
    add("run_summary", f"Run {run.path} has state '{run.state}'. It logged {len(rows)} steps"
        + (f" (only the first {len(rows)} were read)" if run.truncated else "")
        + f" over {runtime:.1f}s.", "run")
    if run.config:
        add("config", "Config: " + ", ".join(f"{key}={value}" for key, value in sorted(run.config.items())), "config")

    heartbeat = f"last heartbeat {run.heartbeat_at}{heartbeat_age(run.heartbeat_at, now)}"
    if run.state == "failed":
        add("run_failed", "The run's state is 'failed': the script exited with an error.", "run")
    elif run.state in ("crashed", "killed"):
        add("run_crashed", f"The run's state is '{run.state}': it stopped before finishing ({heartbeat}).", "run")
    elif run.state == "running":
        add("run_still_running", f"The run's state is 'running' ({heartbeat}).", "run")

    keys = sorted({key for row in rows for key in row if not key.startswith("_")})
    for key in keys:
        points = [(row["_step"], row[key]) for row in rows if is_number(row.get(key))]
        if not points:
            continue  # not a scalar: an image, a table, a histogram
        last = points[-1][1]
        add("metric_logged", f"{key}: {len(points)} values, steps {points[0][0]} to {points[-1][0]}, "
            f"last value {f'{last:.4g}' if is_finite(last) else last}.", "history", key)
        bad = [(step, value) for step, value in points if not is_finite(value)]
        if bad:
            before = [(step, value) for step, value in points if step < bad[0][0] and is_finite(value)]
            last_good = f"last finite value {before[-1][1]:.4g} at step {before[-1][0]}" if before else "no finite value before it"
            add("metric_nonfinite", f"{key} became {bad[0][1]} at step {bad[0][0]} ({last_good}); "
                f"{len(bad)} of its {len(points)} values are not finite, the last at step {bad[-1][0]}.",
                "history", key)

    # Step times, from the wall-clock time W&B records with every logged step.
    times = [(row["_step"], row["_timestamp"]) for row in rows if is_finite(row.get("_timestamp"))]
    durations = [(step, now - before) for (_, before), (step, now) in zip(times, times[1:])]
    if len(durations) >= 10:
        median = statistics.median(seconds for _, seconds in durations)
        slow = [(step, seconds) for step, seconds in durations
                if seconds >= max(playbook.STALL_MIN_SECONDS, playbook.STALL_FACTOR * median)]
        if slow:
            add("step_time_gap", f"{len(slow)} steps took {min(s for _, s in slow):.1f} to {max(s for _, s in slow):.1f}s "
                f"each (steps {slow[0][0]} to {slow[-1][0]}); the median step took {median * 1000:.1f} ms. Those steps "
                f"account for {sum(s for _, s in slow):.1f}s of the run's {runtime:.1f}s.", "history")

    if run.console_log is None:
        add("log_missing", "The run has no console log, so what the script printed can't be checked.", "console log")
        return evidence
    lines = run.console_log.splitlines()
    dropped = [(number, line.strip()) for number, line in enumerate(lines, 1) if "less than the current step" in line]
    if dropped:
        warnings = "a warning" if len(dropped) == 1 else f"{len(dropped)} warnings"
        add("steps_dropped", f"The console log has {warnings} that logged data was ignored. "
            f"The first, line {dropped[0][0]}: \"{dropped[0][1]}\"", "console log")
    for number, line in enumerate(lines, 1):
        if re.search(r"\b\w+Warning: ", line) and "wandb:" not in line:
            add("code_warning", f"Console log line {number}: \"{line.strip()}\"", "console log")
            break  # the first one is enough
    starts = [number for number, line in enumerate(lines) if line.startswith("Traceback (most recent call last)")]
    if starts:
        start = starts[-1]
        end = next((n for n in range(start + 1, len(lines)) if lines[n] and not lines[n][0].isspace()), len(lines) - 1)
        frames = [line.strip() for line in lines[start:end] if line.strip().startswith('File "')]
        add("traceback", f"Console log lines {start + 1} to {end + 1}: a traceback ending in "
            f"\"{lines[end].strip()}\", raised at {frames[-1] if frames else 'an unknown location'}.", "console log")
    elif not dropped:
        add("log_without_errors", f"The console log has {len(lines)} lines, no traceback and no warning "
            "that logged data was ignored.", "console log")
    return evidence


# --- The steps ---------------------------------------------------------------

@weave.op
def find_run(ticket: str) -> Optional[str]:
    """The run the ticket is about, as ENTITY/PROJECT/ID, from a pasted link or run path."""
    match = RUN_LINK.search(ticket) or RUN_PATH.search(ticket)
    return "/".join(match.groups()) if match else None


@weave.op
def collect_evidence(path: str) -> list[dict]:
    try:
        run = fetch_run(path)
    except Exception as error:  # not found, no access, a wrong key, the network: record why, don't guess
        return [{"id": "E1", "kind": "run_unreadable", "source": "api", "subject": None,
                 "text": f"Forge could not return the run {path}: {type(error).__name__}: {str(error)[:200]}"}]
    return build_evidence(run)


def inference_client() -> OpenAI:
    project = os.getenv("INFERENCE_PROJECT")  # TEAM/PROJECT, to attribute usage; optional
    # The SDK's default timeout is 10 minutes; a triage shouldn't hang that long on one call.
    return OpenAI(base_url=INFERENCE_URL, api_key=os.getenv("WANDB_API_KEY"), project=project,
                  timeout=90, max_retries=1)


@weave.op
def decide(ticket: str, evidence: list[dict], previous: Optional[dict] = None,
           objections: Optional[list[str]] = None, model: str = MODEL) -> dict:
    listing = "\n".join(f"{e['id']} [{e['kind']}] {e['text']}" for e in evidence) or "(no run available)"
    retry = ""
    if objections:
        retry = (f"\n\nYour previous decision was {previous['outcome']} {previous['cause'] or ''} citing "
                 f"{', '.join(previous['evidence']) or 'nothing'}. It failed these checks:\n"
                 + "\n".join(f"- {problem}" for problem in objections)
                 + "\nDecide again from the evidence.")
    completion = inference_client().chat.completions.parse(
        model=model,
        messages=[{"role": "system", "content": RULES},
                  {"role": "user", "content": f"Ticket:\n{ticket}\n\nEvidence:\n{listing}{retry}"}],
        response_format=Decision,
    )
    decision = completion.choices[0].message.parsed
    if decision is None:
        raise ValueError(f"the model's answer didn't match the schema: {completion.choices[0].message.content!r:.200}")
    return decision.model_dump()


def check_decision(decision: dict, evidence: list[dict]) -> list[str]:
    """Problems with the model's decision. An empty list means it passed."""
    by_id = {e["id"]: e for e in evidence}
    problems = [f"{i} is not in the evidence" for i in decision["evidence"] if i not in by_id]
    cited = {by_id[i]["kind"] for i in decision["evidence"] if i in by_id}
    if decision["outcome"] in ("DIAGNOSE", "NO_ISSUE_FOUND") and len(decision["reply"].split()) < MIN_REPLY_WORDS:
        # A schema-valid answer can still be junk: a reply of "Hi ..." must not reach the customer.
        problems.append(f"the reply is too short to send ({len(decision['reply'].split())} words)")
    to_customer = decision["question"] if decision["outcome"] == "ASK" else decision["reply"]
    if decision["outcome"] != "ESCALATE" and EVIDENCE_ID.search(to_customer or ""):
        # The prompt forbids it, and the model still did it in 8 of 24 replies (README).
        quoted = sorted(set(EVIDENCE_ID.findall(to_customer)), key=lambda i: int(i[1:]))
        problems.append(f"the text for the customer quotes evidence IDs ({', '.join(quoted)}). Keep citing them "
                        "in the evidence field, and say in words what they show")
    if decision["outcome"] == "NO_ISSUE_FOUND":
        shown = sorted(playbook.PROBLEM_KINDS & {e["kind"] for e in evidence})
        if shown:
            problems.append(f"'no issue' contradicts the run, which shows {', '.join(shown)}")
        if not cited & {"run_summary", "metric_logged", "log_without_errors"}:
            problems.append("'no issue' must cite the run's state, a logged metric or its clean console log")
    if decision["outcome"] != "DIAGNOSE":
        return problems
    cause = playbook.PLAYBOOK.get(decision["cause"] or "")
    if cause is None:
        return problems + [f"'{decision['cause']}' is not a playbook cause"]
    missing = sorted(set(cause["evidence"]) - cited)
    if missing:
        problems.append(f"'{decision['cause']}' needs cited evidence of kind {missing}")
    return problems


def escalation_packet(ticket: str, evidence: list[dict], decision: Optional[dict],
                      objections: list[str], problems: list[str], note: str = "") -> str:
    """Written by Python, never by the model, so a rejected answer can't reach the customer."""
    lines = ["Escalated: triage could not confirm a cause."]
    if note:
        lines += ["", note]
    if objections:
        lines += ["", "The first proposed answer failed these checks:"] + [f"- {p}" for p in objections]
    if problems:
        lines += ["", f"The {'second' if objections else 'proposed'} answer failed these checks:"]
        lines += [f"- {p}" for p in problems]
    if decision and decision["outcome"] == "ASK":
        lines += ["", f"Still missing after one question: {decision['question']}"]
    if decision and decision["outcome"] == "ESCALATE" and not problems:
        lines += ["", "Triage notes (written by the model, not verified):", decision["reply"]]
    lines += ["", "Evidence collected:"]
    lines += [f"- {e['id']} [{e['kind']}] {e['text']} ({e['source']})" for e in evidence] or ["- none: no run to read"]
    lines += ["", "Ticket:", ticket]
    return "\n".join(lines)


@weave.op
def triage(ticket: str, conversation: Optional[list[dict]] = None, model: str = MODEL) -> dict:
    """Triage one ticket. `conversation` holds the one question asked so far and the customer's reply.

    Returns outcome ASK with a question when the customer needs to answer first; call again
    with the question and reply in `conversation`. Any other outcome is final.
    """
    conversation = conversation or []
    full_ticket = ticket + "".join(f"\n\nWe asked: {turn['question']}\nCustomer replied: {turn['reply']}"
                                   for turn in conversation)
    result = {"run": find_run(full_ticket), "question": None, "evidence": [], "decision": None,
              "objections": [], "verification": [], "cause": None}
    if result["run"] is None:
        if not conversation:
            return {**result, "outcome": "ASK", "question": FIRST_QUESTION, "report": FIRST_QUESTION}
        report = escalation_packet(full_ticket, [], None, [], [], "No run link, even after asking for one.")
        return {**result, "outcome": "ESCALATE", "report": report}

    evidence = result["evidence"] = collect_evidence(result["run"])
    try:
        decision = decide(full_ticket, evidence, model=model)
        if decision["outcome"] == "ASK" and not conversation:
            return {**result, "decision": decision, "outcome": "ASK", "question": decision["question"],
                    "report": decision["question"]}
        problems = check_decision(decision, evidence)
        if problems:  # one more decision, with the reasons
            result["objections"] = problems
            decision = decide(full_ticket, evidence, previous=decision, objections=problems, model=model)
            problems = check_decision(decision, evidence)
    except Exception as error:  # the model could not be reached or answered out of schema: a person decides
        note = f"The model could not decide: {type(error).__name__}: {str(error)[:300]}"
        report = escalation_packet(full_ticket, evidence, None, result["objections"], [], note)
        return {**result, "outcome": "ESCALATE", "report": report}

    result.update(decision=decision, verification=problems)
    # Every escalation is written by Python. ASK here means we already asked once.
    if problems or decision["outcome"] in ("ASK", "ESCALATE"):
        report = escalation_packet(full_ticket, evidence, decision, result["objections"], problems)
        return {**result, "outcome": "ESCALATE", "report": report}
    cause = decision["cause"] if decision["outcome"] == "DIAGNOSE" else None
    return {**result, "outcome": decision["outcome"], "cause": cause, "report": decision["reply"]}


def show(result: dict) -> None:
    print(f"\nOutcome: {result['outcome']}" + (f" ({result['cause']})" if result["cause"] else ""))
    if result["decision"] and not result["verification"] and result["outcome"] != "ESCALATE":
        print(f"Cited: {', '.join(result['decision']['evidence']) or 'nothing'}")
    print(f"\n{result['report']}")


if __name__ == "__main__":
    import sys

    ticket = sys.argv[1] if len(sys.argv) > 1 else input("Ticket: ")
    weave.init(WEAVE_PROJECT)
    result = triage(ticket)
    if result["outcome"] == "ASK":
        reply = input(f"\nTriage asks: {result['question']}\nYour reply: ")
        result = triage(ticket, [{"question": result["question"], "reply": reply}])
    show(result)
