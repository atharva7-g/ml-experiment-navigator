# ML Experiment Navigator

An AI-agent-driven ML experiment optimization system. Uses **Google Gemini** as a research agent that autonomously runs classification experiments, stores results in **MongoDB**, forms hypotheses, and iteratively improves F1 score.

---

## How It Works

1. **Agent loop** — Gemini 3.5 Flash selects model architectures, runs experiments, and diagnoses failure modes from loss curves
2. **Experiment runner** — Supports sklearn baselines (LogisticRegression, MLP) and agent-generated PyTorch models
3. **MongoDB storage** — Every experiment, hypothesis, and architecture pattern is persisted in Atlas with full metadata
4. **Hypothesis tracking** — The agent stores its reasoning and links follow-up experiments to prior hypotheses

---

## Stack

The experiment runner trains `scikit-learn`'s `MLPClassifier`, not a deep learning framework. This is deliberate: sklearn gives fast, deterministic loss/validation curves per epoch, which is exactly what the agent needs to diagnose overfitting/underfitting reliably — no GPU, no framework overhead, no run-to-run noise from a training loop. A PyTorch backend (`runner/train_scaffold.py` + `runner/executor.py`) already exists as a natural extension path for agent-generated architectures beyond MLP.

---

## What's Implemented

- Project skeleton, sklearn experiment runner, cloud service setup (MongoDB Atlas, Gemini API)
- Agent loop with 4 tools (run/store experiment, get experiments, store hypothesis), MongoDB CRUD operations
- PyTorch code generation: `train_scaffold.py` (training harness) + `executor.py` (safe subprocess wrapper)
- Pydantic schemas, dependency-injected Mongo client, async run API, tests, and CI

## What's Left

- Vector search: query past architecture patterns via Voyage AI embeddings + MongoDB Atlas Vector Search
- Agent-generated `actions/` tools, experiment comparison UI, hyperparameter optimization, model persistence, structured logging

GitHub: https://github.com/atharva7-g/ml-experiment-navigator