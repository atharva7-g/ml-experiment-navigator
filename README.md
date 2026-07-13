# ML Experiment Navigator

An autonomous agent that runs ML experiments, diagnoses *why* a model underperformed straight from its loss curve, and decides what to try next — without a human in the loop between runs.

## What it does

Point it at a dataset and a run budget, and it will:

1. **Run a baseline** (logistic regression), then iterate on MLP variants.
2. **Diagnose the failure mode** after every run by reading the validation loss/score curve:
   - val loss rising while train loss falls → **overfitting** → suggests dropout, fewer layers, or smaller hidden sizes
   - both losses plateau high → **underfitting** → suggests more depth/width
   - loss oscillating or spiking → **learning rate too high** → suggests dropping it
   - good loss but weak F1 → flags likely **class imbalance**
3. **Form a hypothesis** for the next experiment based on that diagnosis.
4. **Store everything** (experiment configs, metrics, loss curves, reasoning, hypotheses) in MongoDB, then automatically launch the next run — repeating until the run budget is spent.

At the end it reports the best F1 achieved, which run produced it, and how many hypotheses the agent generated along the way.

## How it works

The agent (`agent/navigator.py`) is built on Gemini 2.5 Flash with native function calling, given four tools:

| Tool | Purpose |
|---|---|
| `run_experiment` | Train a `logistic_regression` or `mlp` model on the target dataset |
| `store_experiment` | Persist metrics + loss curve + reasoning to MongoDB |
| `get_experiments` | Pull prior runs for a problem so the agent has memory across the session |
| `store_hypothesis` | Log the agent's next-step reasoning before it acts on it |

The agent isn't just calling an LLM once — it runs a full tool-use loop (`run_agent`), reading each function result and deciding the next call itself, up to `run_budget × 8` iterations, until it stops requesting tools or exhausts its budget.

### Failure detection

`runner/experiment_runner.py` trains the actual models (scikit-learn) and computes an `overfit_detected_at_epoch` signal by tracking the validation score curve: if it peaks and then degrades for `patience` consecutive epochs, that peak epoch is flagged and handed to the agent as part of its reasoning context.

## Project structure

```
agent/     — the LLM agent loop, system prompt, and tool definitions
runner/    — model training (LogisticRegression, MLPClassifier) + overfit detection
mongo/     — MongoDB client: experiments, hypotheses, and architecture-pattern storage
main.py    — entry point
```

## Setup

```bash
uv sync                      # or: pip install -e .
cp .env.example .env         # add GEMINI_API_KEY and MONGODB_URI
```

## Usage

Run the full autonomous loop:

```bash
python -m runner.run --dataset breast_cancer --budget 4
```

Run just the baseline (no agent, no LLM calls) to sanity-check the pipeline:

```bash
python -m runner.experiment_runner --dataset breast_cancer
```

Supported datasets: `breast_cancer`, `iris`.

## Requirements

- Python ≥ 3.14
- A Gemini API key
- A MongoDB (Atlas or self-hosted) connection string

## Status

Early-stage / active development. Currently supports logistic regression and MLP classifiers on two toy datasets — built as a proof of concept for closed-loop, self-correcting experimentation before extending to larger model families and datasets.
