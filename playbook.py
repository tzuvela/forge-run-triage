"""The support playbook: the causes triage is allowed to diagnose.

Each cause says what it looks like, which kinds of evidence must ALL be cited
for it, and the fix to suggest. A support engineer extends this file, not the prompt.

Evidence kinds come from `build_evidence` in triage.py:
run_summary, config, run_failed, run_crashed, run_still_running, metric_logged,
metric_nonfinite, step_time_gap, steps_dropped, code_warning, traceback,
log_without_errors, log_missing;
and from `collect_evidence`, when Forge can't return the run: run_unreadable
"""

# A step counts as stalled when it takes this many times the median step, and at least this long.
STALL_FACTOR = 50
STALL_MIN_SECONDS = 1.0

# Evidence kinds that mean something went wrong. "No issue found" can't be
# claimed while the run shows any of them.
PROBLEM_KINDS = {"metric_nonfinite", "steps_dropped", "traceback", "run_failed", "run_crashed",
                 "run_still_running", "step_time_gap", "run_unreadable"}

PLAYBOOK = {
    "loss_diverged": {
        "looks_like": "A metric became NaN or infinite during training and stayed that way. "
        "W&B recorded what the code logged; charts stop drawing a line where the values stop being finite.",
        "evidence": ["metric_nonfinite"],
        "fix": "Lower the learning rate or clip gradients, and check the loss for overflow (for example "
        "a softmax that doesn't subtract the maximum). Not a W&B issue.",
    },
    "step_out_of_order": {
        "looks_like": "The code logged data with an explicit step lower than the run's current step. "
        "W&B ignores such data and prints a warning in the run's console log.",
        "evidence": ["steps_dropped"],
        "fix": "Don't pass step= for metrics on another x-axis. Log them with their own counter and "
        "run.define_metric('val/*', step_metric='epoch'). Data already dropped can't be recovered.",
    },
    "exception_in_training_code": {
        "looks_like": "The run failed because the training script raised an exception; "
        "the traceback is in the run's console log.",
        "evidence": ["run_failed", "traceback"],
        "fix": "Fix the line the traceback points to. W&B marked the run failed because the script "
        "exited with an error.",
    },
    "input_pipeline_stall": {
        "looks_like": "A few training steps took far longer than the rest: the loop was waiting, "
        "typically on data loading or storage, not on computation.",
        "evidence": ["step_time_gap"],
        "fix": "Profile the data loader around the slow steps: more loader workers, prefetching, "
        "or a local copy of the data.",
    },
}


def as_text() -> str:
    """The playbook as the model reads it."""
    return "\n".join(
        f"- {name}: {cause['looks_like']} Cite evidence of every kind: {', '.join(cause['evidence'])}. "
        f"Fix: {cause['fix']}"
        for name, cause in PLAYBOOK.items()
    )
