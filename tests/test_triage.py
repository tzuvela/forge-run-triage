"""Tests for the deterministic parts of triage: finding the run, evidence and verification.

No network and no model calls: runs are built by hand, and the model is replaced by scripted decisions.
Run with:  .venv/bin/python -m pytest -q
"""

from datetime import datetime, timezone

import pytest

import triage
from triage import RunData, build_evidence, check_decision, find_run

PATH = "tino/faulty-training/abc123de"
DROPPED = ("wandb: WARNING Tried to log to step 0 that is less than the current step 40. Steps must be "
           "monotonically increasing, so this data will be ignored. See https://wandb.me/define-metric to log data out of order.")
TRACEBACK = """epoch 2: train loss 0.31, val loss 0.30, val accuracy 0.880
Traceback (most recent call last):
  File "/home/me/train.py", line 145, in <module>
    train(args.fault, args.id)
  File "/home/me/train.py", line 122, in train
    metrics["acc"]
    ~~~~~~~^^^^^^^
KeyError: 'acc'"""


def history(steps=200, loss=lambda step: 1 / (step + 1), seconds=lambda step: 0.01):
    rows, clock = [], 1_000_000.0
    for step in range(steps):
        clock += seconds(step)
        rows.append({"_step": step, "_timestamp": clock, "_runtime": clock - 1_000_000.0, "train/loss": loss(step)})
    return rows


def run(state="finished", rows=None, log="epoch 0: train loss 0.5\nepoch 1: train loss 0.4", config=None):
    return RunData(path=PATH, state=state, config=config or {"learning_rate": 0.2}, history=history() if rows is None else rows,
                   console_log=log, heartbeat_at="2026-12-16T21:00:00Z")


def kinds(evidence):
    return [e["kind"] for e in evidence]


def ids(evidence, *wanted):
    return [e["id"] for e in evidence if e["kind"] in wanted]


REPLY = "Your run's loss became NaN at step 64, so the chart stops there. Lower the learning rate and try again."


def decision(outcome="DIAGNOSE", cause=None, cited=(), question=None, reply=REPLY):
    return {"outcome": outcome, "cause": cause, "evidence": list(cited), "question": question, "reply": reply}


# --- Finding the run ---------------------------------------------------------

@pytest.mark.parametrize("ticket", [
    "Charts stopped: https://forge.coreweave.com/wandb/tino/faulty-training/runs/abc123de",
    "See https://forge.coreweave.com/wandb/tino/faulty-training/runs/abc123de/overview?nw=nwusertino",
    "Old link: https://wandb.ai/tino/faulty-training/runs/abc123de",
    "Run path tino/faulty-training/abc123de, from the Overview tab.",
])
def test_the_run_is_found_in_links_and_paths(ticket):
    assert find_run(ticket) == PATH


@pytest.mark.parametrize("ticket", [
    "My run is broken, please help.",
    "Our code is at https://github.com/tino/faulty/abc123de",
    "The project page: https://forge.coreweave.com/wandb/tino/faulty-training/workspace",
])
def test_no_run_is_found_without_a_run_link(ticket):
    assert find_run(ticket) is None


# --- Evidence ----------------------------------------------------------------

def test_a_healthy_run_shows_no_problem():
    evidence = build_evidence(run())
    assert kinds(evidence) == ["run_summary", "config", "metric_logged", "log_without_errors"]
    assert "state 'finished'" in evidence[0]["text"] and "200 steps" in evidence[0]["text"]


def test_a_loss_that_turns_nan_is_found_with_its_step():
    nan = float("nan")
    evidence = build_evidence(run(rows=history(loss=lambda step: 2.5 if step < 64 else nan)))
    [item] = [e for e in evidence if e["kind"] == "metric_nonfinite"]
    assert "became nan at step 64" in item["text"]
    assert "last finite value 2.5 at step 63" in item["text"]
    assert "136 of its 200 values" in item["text"]
    assert item["subject"] == "train/loss"


def test_non_finite_values_returned_as_strings_count_too():
    evidence = build_evidence(run(rows=history(loss=lambda step: 0.5 if step < 10 else "NaN")))
    assert "metric_nonfinite" in kinds(evidence)


def test_dropped_steps_are_found_in_the_console_log():
    evidence = build_evidence(run(log=f"epoch 0: train loss 0.5\n{DROPPED}"))
    [item] = [e for e in evidence if e["kind"] == "steps_dropped"]
    assert "line 2" in item["text"] and "less than the current step 40" in item["text"]
    assert "log_without_errors" not in kinds(evidence)


def test_a_traceback_gives_the_exception_and_where_it_was_raised():
    evidence = build_evidence(run(state="failed", log=TRACEBACK))
    assert "run_failed" in kinds(evidence)
    [item] = [e for e in evidence if e["kind"] == "traceback"]
    assert "KeyError: 'acc'" in item["text"]
    assert 'line 122, in train' in item["text"]


def test_a_run_that_stopped_without_a_traceback_is_crashed_with_a_clean_log():
    evidence = build_evidence(run(state="crashed", rows=history(steps=120)))
    assert "run_crashed" in kinds(evidence)
    assert "log_without_errors" in kinds(evidence)
    assert "traceback" not in kinds(evidence)


def test_a_stall_shows_as_slow_steps():
    evidence = build_evidence(run(rows=history(seconds=lambda step: 3.0 if 90 <= step < 95 else 0.01)))
    [item] = [e for e in evidence if e["kind"] == "step_time_gap"]
    assert "5 steps took 3.0 to 3.0s" in item["text"] and "steps 90 to 94" in item["text"]


def test_normal_jitter_is_not_a_stall():
    evidence = build_evidence(run(rows=history(seconds=lambda step: 0.01 + (step % 7) * 0.002)))
    assert "step_time_gap" not in kinds(evidence)


def test_a_running_run_says_how_long_ago_it_last_reported():
    now = datetime(2026, 12, 16, 21, 9, tzinfo=timezone.utc)
    evidence = build_evidence(run(state="running", rows=history(steps=120)), now=now)
    [item] = [e for e in evidence if e["kind"] == "run_still_running"]
    assert "last heartbeat 2026-12-16T21:00:00Z, 9 minutes ago" in item["text"]


def test_a_missing_console_log_is_said_not_guessed():
    evidence = build_evidence(run(log=None))
    assert "log_missing" in kinds(evidence)
    assert "log_without_errors" not in kinds(evidence)


def test_a_python_warning_is_quoted():
    log = "/home/me/train.py:65: RuntimeWarning: overflow encountered in exp\n  exp = np.exp(logits)"
    evidence = build_evidence(run(log=log))
    [item] = [e for e in evidence if e["kind"] == "code_warning"]
    assert "RuntimeWarning: overflow encountered in exp" in item["text"]


# --- Verification ------------------------------------------------------------

def test_a_complete_diagnosis_is_accepted():
    evidence = build_evidence(run(state="failed", log=TRACEBACK))
    cited = ids(evidence, "run_failed", "traceback")
    assert check_decision(decision(cause="exception_in_training_code", cited=cited), evidence) == []


def test_a_diagnosis_missing_an_evidence_kind_is_rejected():
    evidence = build_evidence(run(state="failed", log=TRACEBACK))
    problems = check_decision(decision(cause="exception_in_training_code", cited=ids(evidence, "traceback")), evidence)
    assert problems == ["'exception_in_training_code' needs cited evidence of kind ['run_failed']"]


def test_a_cause_without_its_evidence_in_the_run_is_rejected():
    # The ticket says validation metrics are missing, but this run's loss went NaN: nothing was dropped.
    evidence = build_evidence(run(rows=history(loss=lambda step: 0.5 if step < 64 else float("nan"))))
    problems = check_decision(decision(cause="step_out_of_order", cited=ids(evidence, "metric_logged")), evidence)
    assert any("steps_dropped" in p for p in problems)


def test_a_cause_outside_the_playbook_is_rejected():
    evidence = build_evidence(run())
    assert check_decision(decision(cause="gpu_failure", cited=["E1"]), evidence) == ["'gpu_failure' is not a playbook cause"]


def test_citing_evidence_that_does_not_exist_is_rejected():
    evidence = build_evidence(run())
    problems = check_decision(decision("NO_ISSUE_FOUND", cited=["E1", "E99"]), evidence)
    assert problems == ["E99 is not in the evidence"]


def test_no_issue_is_rejected_when_the_run_shows_a_problem():
    evidence = build_evidence(run(state="failed", log=TRACEBACK))
    problems = check_decision(decision("NO_ISSUE_FOUND", cited=ids(evidence, "run_summary")), evidence)
    assert any("contradicts the run" in p for p in problems)


def test_a_reply_too_short_to_send_is_rejected():
    # gpt-oss-120b under a JSON schema sometimes answers with a valid cause and IDs, and a reply of "Hi ..."
    evidence = build_evidence(run(state="failed", log=TRACEBACK))
    cited = ids(evidence, "run_failed", "traceback")
    problems = check_decision(decision(cause="exception_in_training_code", cited=cited, reply="Hi …"), evidence)
    assert problems == ["the reply is too short to send (2 words)"]


def test_evidence_ids_in_text_for_the_customer_are_rejected():
    evidence = build_evidence(run(state="failed", log=TRACEBACK))
    cited = ids(evidence, "run_failed", "traceback")
    reply = "The traceback (E9) shows a KeyError in your evaluation code, so the run failed (E3). Fix that line."
    problems = check_decision(decision(cause="exception_in_training_code", cited=cited, reply=reply), evidence)
    assert problems == ["the text for the customer quotes evidence IDs (E3, E9). Keep citing them in the "
                        "evidence field, and say in words what they show"]
    question = decision("ASK", question="Is E2 the config you meant to use?", reply="")
    assert len(check_decision(question, evidence)) == 1
    # An escalation goes to an engineer, who needs the IDs.
    assert check_decision(decision("ESCALATE", reply="Crashed (E3), no traceback."), evidence) == []


def test_no_issue_must_cite_what_worked():
    evidence = build_evidence(run())
    problems = check_decision(decision("NO_ISSUE_FOUND", cited=ids(evidence, "config")), evidence)
    assert problems == ["'no issue' must cite the run's state, a logged metric or its clean console log"]


# --- The whole triage, with the model and Forge replaced ---------------------

@pytest.fixture
def scripted(monkeypatch):
    """Replace Forge with a canned run and the model with a list of decisions, returned in order."""
    def install(rundata, *decisions):
        evidence = build_evidence(rundata)
        queue = list(decisions)
        calls = []
        monkeypatch.setattr(triage, "collect_evidence", lambda path: evidence)

        def decide(ticket, evidence, previous=None, objections=None, model=None):
            calls.append({"ticket": ticket, "objections": objections})
            answer = queue.pop(0)
            if isinstance(answer, Exception):
                raise answer
            return answer(evidence) if callable(answer) else answer
        monkeypatch.setattr(triage, "decide", decide)
        return evidence, calls
    return install


LINK = f"https://forge.coreweave.com/wandb/{PATH.replace('/abc', '/runs/abc')}"


def test_a_ticket_without_a_link_asks_for_one_without_calling_the_model(scripted):
    _, calls = scripted(run())
    result = triage.triage("My validation metrics disappeared.")
    assert result["outcome"] == "ASK" and result["question"] == triage.FIRST_QUESTION
    assert calls == []


def test_the_customer_reply_with_a_link_is_triaged(scripted):
    evidence, calls = scripted(run(state="failed", log=TRACEBACK),
                               lambda ev: decision(cause="exception_in_training_code",
                                                   cited=ids(ev, "run_failed", "traceback"), reply=REPLY + " (KeyError)"))
    result = triage.triage("My run failed.", [{"question": triage.FIRST_QUESTION, "reply": f"Here: {LINK}"}])
    assert (result["outcome"], result["cause"]) == ("DIAGNOSE", "exception_in_training_code")
    assert result["report"] == REPLY + " (KeyError)"
    assert "Customer replied: Here:" in calls[0]["ticket"]


def test_no_link_after_asking_is_escalated(scripted):
    _, calls = scripted(run())
    result = triage.triage("My run failed.", [{"question": triage.FIRST_QUESTION, "reply": "I don't have one."}])
    assert result["outcome"] == "ESCALATE" and "No run link" in result["report"]
    assert calls == []


def test_a_rejected_decision_goes_back_once_and_a_corrected_one_is_accepted(scripted):
    evidence, calls = scripted(run(state="failed", log=TRACEBACK),
                               lambda ev: decision(cause="exception_in_training_code", cited=ids(ev, "traceback")),
                               lambda ev: decision(cause="exception_in_training_code",
                                                   cited=ids(ev, "run_failed", "traceback"), reply=REPLY + " Fixed."))
    result = triage.triage(f"My run failed: {LINK}")
    assert result["outcome"] == "DIAGNOSE" and result["report"] == REPLY + " Fixed."
    assert calls[1]["objections"] == ["'exception_in_training_code' needs cited evidence of kind ['run_failed']"]
    assert result["objections"] and result["verification"] == []


def test_two_rejections_escalate_and_the_rejected_reply_never_reaches_the_report(scripted):
    wrong = decision(cause="step_out_of_order", cited=["E1"], reply="W&B dropped your metrics.")
    scripted(run(), wrong, wrong)
    result = triage.triage(f"My validation metrics are missing: {LINK}")
    assert result["outcome"] == "ESCALATE" and result["cause"] is None
    assert "W&B dropped your metrics" not in result["report"]
    assert "failed these checks" in result["report"]


def test_the_model_asking_returns_its_question(scripted):
    scripted(run(), decision("ASK", question="Which metric is missing?"))
    result = triage.triage(f"Something is missing: {LINK}")
    assert result["outcome"] == "ASK" and result["question"] == "Which metric is missing?"


def test_asking_a_second_time_is_escalated(scripted):
    scripted(run(), decision("ASK", question="Which chart?"))
    result = triage.triage(f"Something is missing: {LINK}", [{"question": "Which metric?", "reply": "The val one."}])
    assert result["outcome"] == "ESCALATE" and "Still missing after one question: Which chart?" in result["report"]


def test_an_escalation_carries_the_models_notes_labelled_unverified(scripted):
    scripted(run(state="crashed"), decision("ESCALATE", reply="Possibly the OOM killer."))
    result = triage.triage(f"My run crashed: {LINK}")
    assert result["report"].startswith("Escalated")
    assert "not verified" in result["report"] and "Possibly the OOM killer." in result["report"]


def test_a_model_failure_is_escalated_with_the_reason(scripted):
    scripted(run(), ConnectionError("inference unreachable"))
    result = triage.triage(f"Is this run fine? {LINK}")
    assert result["outcome"] == "ESCALATE" and "inference unreachable" in result["report"]
