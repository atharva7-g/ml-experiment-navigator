from __future__ import annotations

import json
import os
from collections.abc import Callable

from dotenv import load_dotenv
from google import genai
from google.genai import types

from mongo.client import MongoNavigatorClient
from runner.experiment_runner import (
    build_experiment_doc,
    load_dataset,
    run_logistic_regression,
    run_mlp_classifier,
)
from schemas import Hypothesis

load_dotenv()

_data: dict = {}
_mongo: MongoNavigatorClient | None = None


def _get_data(dataset: str):
    if dataset not in _data:
        _data[dataset] = load_dataset(dataset)
    return _data[dataset]


def _get_mongo() -> MongoNavigatorClient:
    """Tool functions only run inside run_agent's try block, where _mongo is
    always set — this just turns a silent None-attribute crash into a clear
    error if that invariant is ever broken."""
    if _mongo is None:
        raise RuntimeError("Mongo client not initialised — call run_agent() first.")
    return _mongo


def run_experiment(
    model_type: str,
    dataset: str = "breast_cancer",
    hidden_layer_sizes: list[int] = None,
    learning_rate: float = 0.001,
    max_iter: int = 200,
) -> dict:
    X_train, X_test, y_train, y_test, _ = _get_data(dataset)

    if model_type == "logistic_regression":
        return run_logistic_regression(X_train, X_test, y_train, y_test)

    if model_type == "mlp":
        config: dict = {}
        if hidden_layer_sizes:
            config["hidden_layer_sizes"] = tuple(int(x) for x in hidden_layer_sizes)
        if learning_rate != 0.001:
            config["learning_rate_init"] = float(learning_rate)
        if max_iter != 200:
            config["max_iter"] = int(max_iter)
        return run_mlp_classifier(X_train, X_test, y_train, y_test, config)

    return {"error": f"Unknown model_type '{model_type}'. Use 'logistic_regression' or 'mlp'."}


def store_experiment(
    metrics: dict,
    problem_id: str,
    dataset: str = "breast_cancer",
    agent_reasoning: str = "",
    hypothesis_id: str = None,
) -> dict:
    _, _, _, _, meta = _get_data(dataset)
    doc = build_experiment_doc(
        metrics=dict(metrics),
        problem_id=problem_id,
        dataset_meta=meta,
        agent_reasoning=agent_reasoning,
        hypothesis_id=hypothesis_id,
    )
    _get_mongo().insert_experiment(doc)
    return {"run_id": doc["run_id"], "f1_score": metrics.get("f1_score"), "stored": True}


def get_experiments(problem_id: str, limit: int = 5) -> list:
    experiments = _get_mongo().get_experiments(problem_id, limit)

    return [
        {
            "run_id":        e.get("run_id"),
            "model_type":    (e.get("config") or {}).get("model_type", "mlp"),
            "hidden_layers": (e.get("config") or {}).get("hidden_layer_sizes"),
            "f1_score":      (e.get("metrics") or {}).get("f1_score"),
            "overfit_epoch": (e.get("metrics") or {}).get("overfit_detected_at_epoch"),
            "epochs":        (e.get("metrics") or {}).get("actual_epochs"),
            "loss_last_5":   ((e.get("metrics") or {}).get("val_loss_curve") or [])[-5:],
            "reasoning":     e.get("agent_reasoning", ""),
        }
        for e in experiments
    ]


def compare_experiments(run_ids: list[str]) -> dict:
    """Fetch several past experiments by run_id and diff their configs/metrics.

    Lets the agent reason about *why* one run beat another instead of only
    seeing the most recent N runs in isolation.
    """
    experiments = _get_mongo().get_experiments_by_ids(run_ids)
    if not experiments:
        return {"error": "No experiments found for the given run_ids."}

    rows = [
        {
            "run_id":            e.get("run_id"),
            "model_type":        (e.get("config") or {}).get("model_type", "mlp"),
            "hidden_layers":     (e.get("config") or {}).get("hidden_layer_sizes"),
            "learning_rate":     (e.get("config") or {}).get("learning_rate"),
            "f1_score":          (e.get("metrics") or {}).get("f1_score"),
            "overfit_epoch":     (e.get("metrics") or {}).get("overfit_detected_at_epoch"),
        }
        for e in experiments
    ]
    best = max(rows, key=lambda r: r["f1_score"] or -1)

    return {
        "runs":            rows,
        "best_run_id":     best["run_id"],
        "best_f1":         best["f1_score"],
        "missing_run_ids": [rid for rid in run_ids if rid not in {r["run_id"] for r in rows}],
    }


def store_hypothesis(
    problem_id: str,
    context: str,
    hypothesis: str,
    spawned_from_run_id: str = None,
) -> dict:
    doc = Hypothesis(
        problem_id=problem_id,
        context=context,
        hypothesis=hypothesis,
        spawned_from_run=spawned_from_run_id,
    )
    _get_mongo().insert_hypothesis(doc.model_dump())
    return {"hypothesis_id": doc.hypothesis_id, "stored": True}


_SYSTEM_PROMPT = """You are Navigator, an expert ML research agent.
Your mission: maximise F1 score on a dataset within the run budget.

After every experiment:
1. Store it immediately (store_experiment) with a clear reasoning string.
2. Diagnose the failure mode from the loss curve:
   - val loss rises while train loss falls → overfitting → add dropout,
     reduce depth, or shrink hidden sizes
   - both losses plateau high → underfitting → increase depth or width
   - loss oscillates or spikes → lr too high → try 0.0001
   - good loss but mediocre F1 → possible class imbalance, note it
3. Store a hypothesis (store_hypothesis) for the next experiment.
4. Run the next experiment based on that hypothesis.

If two or more past runs look close in F1, call compare_experiments with
their run_ids before deciding what to try next — don't guess from memory.

Be concise: one sentence diagnosis, one sentence hypothesis per step.
Always call store_experiment immediately after run_experiment."""


_TOOLS = [
    run_experiment,
    store_experiment,
    get_experiments,
    compare_experiments,
    store_hypothesis,
]
_TOOL_MAP: dict[str, Callable[..., dict]] = {fn.__name__: fn for fn in _TOOLS}  # type: ignore[misc]


def run_agent(
    dataset: str = "hard_synthetic",
    run_budget: int = 4,
    verbose: bool = True,
) -> dict:
    global _mongo

    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise OSError("GEMINI_API_KEY not set in .env")

    problem_id = f"{dataset}_v1"
    client = genai.Client(api_key=api_key)
    _mongo = MongoNavigatorClient()

    config = types.GenerateContentConfig(
        system_instruction=_SYSTEM_PROMPT,
        tools=_TOOLS,  # type: ignore[arg-type]  # genai stubs are invariant on list[Callable]
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
    )
    chat = client.chats.create(model="gemini-2.5-flash", config=config)

    initial_message = (
        f"Optimise F1 on '{dataset}'. "
        f"Problem ID: '{problem_id}'. "
        f"Run budget: {run_budget} experiments. "
        f"Start with logistic_regression as a baseline, then try mlp variants. "
        f"Store every experiment. Form and store a hypothesis after each one."
    )

    if verbose:
        print(f"\n{'═' * 60}")
        print(f"  Navigator  ·  dataset={dataset}  ·  budget={run_budget}")
        print(f"{'═' * 60}")

    try:
        response = chat.send_message(initial_message)
        iteration = 0

        while iteration < run_budget * 8:
            iteration += 1

            if verbose and response.text:
                print(f"\n[Agent] {response.text.strip()}")

            fn_calls = response.function_calls or []

            if not fn_calls:
                break

            fn_response_parts = []
            for fn_call in fn_calls:
                name = fn_call.name
                args = dict(fn_call.args) if fn_call.args else {}

                if verbose:
                    args_preview = ", ".join(f"{k}={repr(v)[:50]}" for k, v in args.items())
                    print(f"\n  ➜  {name}({args_preview})")

                if name not in _TOOL_MAP:
                    result = {"error": f"Unknown tool: {name}"}
                else:
                    try:
                        result = _TOOL_MAP[name](**args)
                    except Exception as exc:
                        result = {"error": str(exc)}

                if verbose:
                    print(f"  ←  {json.dumps(result, default=str)[:140]}")

                fn_response_parts.append(
                    types.Part(
                        function_response=types.FunctionResponse(
                            id=fn_call.id,
                            name=name,
                            response={"result": result},
                        )
                    )
                )

            response = chat.send_message(fn_response_parts)

        best       = _mongo.get_best_experiment(problem_id)
        count      = _mongo.get_experiment_count(problem_id)
        hypotheses = _mongo.get_hypotheses(problem_id)
    finally:
        _mongo.close()
        _mongo = None

    summary = {
        "problem_id":           problem_id,
        "total_experiments":    count,
        "best_f1":              best["metrics"]["f1_score"] if best else None,
        "best_run_id":          best["run_id"] if best else None,
        "best_reasoning":       best.get("agent_reasoning") if best else None,
        "hypotheses_generated": len(hypotheses),
    }

    if verbose:
        print(f"\n{'─' * 60}")
        print("  Session complete")
        print(f"  Experiments in MongoDB : {count}")
        print(f"  Best F1                : {summary['best_f1']}")
        print(f"  Hypotheses stored      : {len(hypotheses)}")
        print(f"{'─' * 60}\n")

    return summary