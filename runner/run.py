import argparse
import json

from agent.navigator import run_agent


def main():
    parser = argparse.ArgumentParser(description="ML Experiment Navigator")
    parser.add_argument(
        "--dataset", default="breast_cancer",
        choices=["breast_cancer", "iris", "hard_synthetic"],
        help="Dataset to optimise on (default: breast_cancer)",
    )
    parser.add_argument(
        "--budget", type=int, default=4,
        help="Max number of experiments to run (default: 4)",
    )
    parser.add_argument(
        "--quiet", action="store_true",
        help="Suppress agent commentary, only show final summary",
    )
    args = parser.parse_args()

    summary = run_agent(
        dataset=args.dataset,
        run_budget=args.budget,
        verbose=not args.quiet,
    )

    print("\nSummary JSON:")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()