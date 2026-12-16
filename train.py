"""A small training job that logs to CoreWeave Forge (W&B Models), with faults customers report.

    python train.py [fault] [--id RUN_ID]

    none         a healthy run
    diverge      the learning rate is too high: the loss overflows to NaN partway through
    step_rewind  validation metrics are logged with step=epoch, behind the training step,
                 so W&B drops them
    crash        a bug in the evaluation code raises KeyError in epoch 3
    stall        the data loader stalls for a few batches in epoch 2
    killed       the process is killed from outside in epoch 3, as the OOM killer would:
                 no traceback, no exit code

The model is a two-layer network in NumPy, so it runs anywhere without a GPU.
"""

import argparse
import os
import signal
import time

import numpy as np
import wandb
from dotenv import load_dotenv

load_dotenv()

PROJECT = os.getenv("TRAINING_PROJECT", "faulty-training")
FAULTS = ["none", "diverge", "step_rewind", "crash", "stall", "killed"]
EPOCHS = 5
BATCHES = 40  # per epoch
BATCH_SIZE = 32
LEARNING_RATE = 0.2
DIVERGING_LEARNING_RATE = 12.0  # 60 times the normal rate
STALL_SECONDS = 3.0
KILLED_STEP_SECONDS = 0.25


def make_data(rng: np.random.Generator, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Two interleaved half-moons with noise: a small problem a linear model can't solve."""
    labels = rng.integers(0, 2, n)
    angle = rng.uniform(0, np.pi, n)
    x = np.where(labels == 0, np.cos(angle), 1 - np.cos(angle))
    y = np.where(labels == 0, np.sin(angle), 0.5 - np.sin(angle))
    points = np.stack([x, y], axis=1) + rng.normal(0, 0.15, (n, 2))
    return points, labels


class Network:
    """Two layers: 2 -> 32 (ReLU) -> 2, trained with plain gradient descent."""

    def __init__(self, rng: np.random.Generator, hidden: int = 32):
        self.w1 = rng.normal(0, 1 / np.sqrt(2), (2, hidden))
        self.b1 = np.zeros(hidden)
        self.w2 = rng.normal(0, 1 / np.sqrt(hidden), (hidden, 2))
        self.b2 = np.zeros(2)

    def forward(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        hidden = np.maximum(0, x @ self.w1 + self.b1)
        return hidden, hidden @ self.w2 + self.b2

    def loss_and_step(self, x: np.ndarray, labels: np.ndarray, lr: float) -> float:
        hidden, logits = self.forward(x)
        # Softmax without subtracting the max, as a hand-written loss often is:
        # once the logits are large, exp() overflows and the loss becomes NaN.
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        loss = -np.mean(np.log(probs[np.arange(len(labels)), labels] + 1e-12))
        grad_logits = probs.copy()
        grad_logits[np.arange(len(labels)), labels] -= 1
        grad_logits /= len(labels)
        grad_hidden = (grad_logits @ self.w2.T) * (hidden > 0)
        self.w2 -= lr * hidden.T @ grad_logits
        self.b2 -= lr * grad_logits.sum(axis=0)
        self.w1 -= lr * x.T @ grad_hidden
        self.b1 -= lr * grad_hidden.sum(axis=0)
        return float(loss)

    def evaluate(self, x: np.ndarray, labels: np.ndarray) -> dict:
        _, logits = self.forward(x)
        exp = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs = exp / exp.sum(axis=1, keepdims=True)
        loss = -np.mean(np.log(probs[np.arange(len(labels)), labels] + 1e-12))
        return {"loss": float(loss), "accuracy": float(np.mean(logits.argmax(axis=1) == labels))}


def train(fault: str = "none", run_id: str | None = None) -> None:
    rng = np.random.default_rng(0)
    train_x, train_y = make_data(rng, BATCHES * BATCH_SIZE)
    val_x, val_y = make_data(rng, 500)
    model = Network(rng)
    lr = DIVERGING_LEARNING_RATE if fault == "diverge" else LEARNING_RATE
    # The fault goes in the run's tags, not its config: triage reads the config, and a
    # customer's config doesn't name the bug.
    config = {"learning_rate": lr, "epochs": EPOCHS, "batch_size": BATCH_SIZE, "hidden_units": 32, "optimizer": "sgd"}

    with wandb.init(project=PROJECT, id=run_id, name=f"{fault}-{run_id}" if run_id else None,
                    config=config, tags=[fault], job_type="train") as run:
        print(f"Run: {run.entity}/{run.project}/{run.id}", flush=True)
        if fault != "step_rewind":
            # The pattern W&B recommends for metrics on their own x-axis: plot val/* against epoch.
            run.define_metric("epoch")
            run.define_metric("val/*", step_metric="epoch")
        for epoch in range(EPOCHS):
            order = rng.permutation(len(train_y))
            losses = []
            for batch in range(BATCHES):
                if fault == "killed":
                    time.sleep(KILLED_STEP_SECONDS)  # a longer job, so W&B streams data to Forge before the kill
                    if epoch == 3:
                        os.kill(os.getpid(), signal.SIGKILL)  # what the OOM killer does: no warning, no traceback
                if fault == "stall" and epoch == 2 and 10 <= batch < 15:
                    time.sleep(STALL_SECONDS)  # waiting on a slow network filesystem, say
                rows = order[batch * BATCH_SIZE:(batch + 1) * BATCH_SIZE]
                losses.append(model.loss_and_step(train_x[rows], train_y[rows], lr))
                run.log({"train/loss": losses[-1], "train/learning_rate": lr})

            metrics = model.evaluate(val_x, val_y)
            if fault == "crash" and epoch == 3:
                # A renamed key. (A comment on the failing line would show in the traceback.)
                metrics["acc"]
            if fault == "step_rewind":
                # The mistake: the training loop's step is already at (epoch + 1) * BATCHES,
                # so W&B ignores data logged at an earlier step.
                run.log({"val/loss": metrics["loss"], "val/accuracy": metrics["accuracy"]}, step=epoch)
            else:
                run.log({"val/loss": metrics["loss"], "val/accuracy": metrics["accuracy"], "epoch": epoch})
            print(f"epoch {epoch}: train loss {np.mean(losses):.4f}, val loss {metrics['loss']:.4f}, "
                  f"val accuracy {metrics['accuracy']:.3f}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("fault", nargs="?", default="none", choices=FAULTS)
    parser.add_argument("--id", help="run ID to use, so a ticket can point at the run")
    args = parser.parse_args()
    train(args.fault, args.id)
