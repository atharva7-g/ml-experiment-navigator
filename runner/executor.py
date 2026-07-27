"""
Safety wrapper that runs agent-generated PyTorch code in a subprocess.

Exposes one public function:
    execute_model_code(model_code, dataset, config) -> dict
"""
import json
import os
import subprocess
import tempfile

import numpy as np

from runner.experiment_runner import load_dataset


def _save_data_to_temp(dataset: str) -> str:
    """
    Load dataset via load_dataset(dataset), save X_train, X_test,
    y_train, y_test to a temp .npz file. Return the .npz path.
    """
    X_train, X_test, y_train, y_test, _ = load_dataset(dataset)
    f = tempfile.NamedTemporaryFile(suffix=".npz", delete=False)
    path = f.name
    np.savez_compressed(path, X_train=X_train, X_test=X_test,
                        y_train=y_train, y_test=y_test)
    return path


def _write_model_code(code: str) -> str:
    """
    Write model code string to a temp .py file. Return the path.
    """
    f = tempfile.NamedTemporaryFile(suffix=".py", mode="w", delete=False)
    f.write(code)
    f.close()
    return f.name


def execute_model_code(
    model_code: str,
    dataset: str = "breast_cancer",
    config: dict | None = None,
) -> dict:
    """
    High-level entry point.

    1. Write model_code to temp file
    2. Save dataset arrays to temp .npz
    3. Spawn train_scaffold.py as subprocess (180s timeout)
    4. Capture stdout JSON
    5. Clean up temp files
    6. Return parsed result (or {"error": ...} on failure)
    """
    code_path = _write_model_code(model_code)
    data_path = _save_data_to_temp(dataset)
    config_json = json.dumps(config or {})

    cmd = [
        "uv", "run", "python", "-m",
        "runner.train_scaffold",
        "--model-code", code_path,
        "--data", data_path,
        "--config", config_json,
    ]

    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=180,
        )
    except subprocess.TimeoutExpired:
        return {"error": "Training timed out after 180s"}
    finally:
        _cleanup(code_path, data_path)

    if result.stderr:
        print(result.stderr, end="")

    if result.returncode != 0:
        return {"error": result.stderr or f"Process exited with code {result.returncode}"}

    try:
        return json.loads(result.stdout)
    except json.JSONDecodeError:
        return {"error": f"Failed to parse scaffold output: {result.stderr}"}


def _cleanup(*paths: str):
    """Remove temp files, ignoring errors."""
    for p in paths:
        try:
            os.unlink(p)
        except FileNotFoundError:
            pass
