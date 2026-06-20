# ML Experiment Navigator

An AI-agent-driven ML experiment optimization system. Uses **Google Gemini** as a research agent that autonomously runs classification experiments, stores results in **MongoDB**, forms hypotheses, and iteratively improves F1 score.

---

## How It Works

1. **Agent loop** — Gemini 2.5 Flash selects model architectures, runs experiments, and diagnoses failure modes from loss curves
2. **Experiment runner** — Supports sklearn baselines (LogisticRegression, MLP) and agent-generated PyTorch models
3. **MongoDB storage** — Every experiment, hypothesis, and architecture pattern is persisted in Atlas with full metadata
4. **Hypothesis tracking** — The agent stores its reasoning and links follow-up experiments to prior hypotheses

---

## What's Implemented

- **Day 1** — Project skeleton, sklearn experiment runner, cloud service setup (MongoDB Atlas, Gemini API)
- **Day 2** — Agent loop with 4 tools (run/store experiment, get experiments, store hypothesis), MongoDB CRUD operations
- **Day 3** — PyTorch code generation: `train_scaffold.py` (training harness) + `executor.py` (safe subprocess wrapper)

## What's Left

- **Day 4** — Vector search: query past architecture patterns via Voyage AI embeddings + MongoDB Atlas Vector Search
- **Day 5+** — Agent-generated `actions/` tools, experiment comparison UI, API server, hyperparameter optimization, model persistence, structured logging, tests, CI/CD

GitHub: https://github.com/atharva7-g/ml-experiment-navigator