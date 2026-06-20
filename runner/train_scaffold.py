"""
Standalone subprocess target for training agent-generated PyTorch models.

Usage (called by executor.py, not directly):
    uv run python runner/train_scaffold.py --model-code <path> --data <path> [--config <json>]
"""
import argparse
import json
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from sklearn.metrics import accuracy_score, f1_score

from runner.experiment_runner import _detect_overfit


def load_data(path: str):
    """Load X_train, X_test, y_train, y_test from a .npz file."""
    with np.load(path) as data:
        X_train = data["X_train"]
        X_test  = data["X_test"]
        y_train = data["y_train"]
        y_test  = data["y_test"]
    return X_train, X_test, y_train, y_test


def exec_model_code(path: str):
    """Read and exec the model code from path, returning the GeneratedModel class."""
    with open(path) as f:
        code = f.read()
    namespace = {"torch": torch, "nn": nn}
    exec(code, namespace)
    return namespace["GeneratedModel"]


def count_params(model) -> int:
    """Return total number of trainable parameters in the model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def train_epoch(model, loader, optimizer, criterion, device):
    """Run one training epoch. Return average loss."""
    model.train()
    total_loss = 0.0
    for X_batch, y_batch in loader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)
        optimizer.zero_grad()
        logits = model(X_batch)
        loss = criterion(logits, y_batch)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(loader)


def evaluate(model, X_test, y_test, device):
    """Compute accuracy and weighted F1 on test set."""
    model.eval()
    with torch.no_grad():
        X_test_t = torch.tensor(X_test, dtype=torch.float32).to(device)
        logits = model(X_test_t)
        y_pred = logits.argmax(dim=1).cpu().numpy()

    return {
        "f1_score": round(float(f1_score(y_test, y_pred, average="weighted")), 4),
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
    }


def train(model_code_path: str, data_path: str, config: dict) -> dict:
    """
    Full training pipeline:
      1. exec model code
      2. load data
      3. train loop (print per-epoch loss to stderr)
      4. evaluate
      5. return metrics dict
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    GeneratedModel = exec_model_code(model_code_path)
    X_train, X_test, y_train, y_test = load_data(data_path)

    n_features = X_train.shape[1]
    n_classes = len(np.unique(y_train))
    model = GeneratedModel(n_features=n_features, n_classes=n_classes).to(device)

    total_params = count_params(model)

    lr         = config.get("learning_rate", 0.001)
    epochs     = config.get("max_iter", 200)
    batch_size = config.get("batch_size", 32)

    train_tensors = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.long),
    )
    loader = DataLoader(train_tensors, batch_size=batch_size, shuffle=True)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    loss_curve = []
    t0 = time.perf_counter()
    for epoch in range(1, epochs + 1):
        avg_loss = train_epoch(model, loader, optimizer, criterion, device)
        loss_curve.append(round(avg_loss, 5))
        print(f"  epoch {epoch:3d}  loss={avg_loss:.5f}", file=sys.stderr)

    elapsed = round(time.perf_counter() - t0, 4)
    actual_epochs = epoch

    eval_results = evaluate(model, X_test, y_test, device)
    overfit_epoch = _detect_overfit(loss_curve)

    return {
        "model_type":                "pytorch_custom",
        "config": {
            "learning_rate":         lr,
            "max_iter":              epochs,
            "batch_size":            batch_size,
        },
        "f1_score":                  eval_results["f1_score"],
        "accuracy":                  eval_results["accuracy"],
        "training_time_s":           elapsed,
        "loss_curve":                loss_curve,
        "val_score_curve":           loss_curve,
        "actual_epochs":             actual_epochs,
        "overfit_detected_at_epoch": overfit_epoch,
        "total_params":              total_params,
    }


def main():
    """Parse CLI args, call train(), print JSON result to stdout."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-code", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--config", default="{}")
    args = parser.parse_args()

    config = json.loads(args.config)
    result = train(args.model_code, args.data, config)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
