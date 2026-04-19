"""Automated experiment sweep for MNIST MLP hyperparameter tuning.

This script varies ONE hyperparameter at a time from the baseline config,
trains a model for each variation, and collects results for comparison.

Strategy: "One-factor-at-a-time" (OFAT)
    We start with a strong baseline and change a single variable per
    experiment. This lets us isolate the effect of each hyperparameter,
    which is clearer for educational purposes than a full grid search.

Experiments:
    1. Optimizers:       SGD(momentum=0.9), Adam, AdamW
    2. Learning rates:   1e-2, 1e-3, 1e-4
    3. Batch sizes:      32, 64, 128, 256
    4. Activations:      relu, leaky_relu, elu, tanh
    5. Dropout:          0.0, 0.2, 0.3, 0.5
    6. Architectures:    [256], [512, 256], [512, 256, 128], [1024, 512, 256]
    7. Loss functions:   cross_entropy, nll
    8. Weight decay:     0, 1e-4, 1e-3

Usage:
    python scripts/run_experiments.py

    Or run a specific group:
    python scripts/run_experiments.py --group optimizers
    python scripts/run_experiments.py --group lr

All results saved to outputs/results/ as JSON files.
Comparison chart saved to outputs/figures/.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from dataclasses import replace

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import ExperimentConfig
from scripts.train import train
from src.utils import plot_experiment_comparison


def get_experiment_groups() -> dict[str, list[ExperimentConfig]]:
    """Define all experiment groups.

    Each group tests one hyperparameter dimension while keeping all
    others at baseline values. The baseline itself (Adam, lr=1e-3,
    batch=64, relu, dropout=0.2, [512,256], cross_entropy, wd=0)
    is included in its relevant groups for comparison.

    Returns:
        Dictionary mapping group names to lists of ExperimentConfigs.
    """
    baseline = ExperimentConfig()
    groups = {}

    # --- Group 1: Optimizers ---
    groups["optimizers"] = [
        replace(baseline, optimizer_name="sgd", experiment_name="opt_sgd"),
        replace(baseline, optimizer_name="adam", experiment_name="opt_adam"),
        replace(baseline, optimizer_name="adamw", experiment_name="opt_adamw"),
    ]

    # --- Group 2: Learning Rates ---
    groups["lr"] = [
        replace(baseline, lr=1e-2, experiment_name="lr_1e-2"),
        replace(baseline, lr=1e-3, experiment_name="lr_1e-3"),
        replace(baseline, lr=1e-4, experiment_name="lr_1e-4"),
    ]

    # --- Group 3: Batch Sizes ---
    groups["batch_size"] = [
        replace(baseline, batch_size=32, experiment_name="bs_32"),
        replace(baseline, batch_size=64, experiment_name="bs_64"),
        replace(baseline, batch_size=128, experiment_name="bs_128"),
        replace(baseline, batch_size=256, experiment_name="bs_256"),
    ]

    # --- Group 4: Activation Functions ---
    groups["activations"] = [
        replace(baseline, activation="relu", experiment_name="act_relu"),
        replace(baseline, activation="leaky_relu", experiment_name="act_leaky_relu"),
        replace(baseline, activation="elu", experiment_name="act_elu"),
        replace(baseline, activation="tanh", experiment_name="act_tanh"),
    ]

    # --- Group 5: Dropout Rates ---
    groups["dropout"] = [
        replace(baseline, dropout=0.0, experiment_name="drop_0.0"),
        replace(baseline, dropout=0.2, experiment_name="drop_0.2"),
        replace(baseline, dropout=0.3, experiment_name="drop_0.3"),
        replace(baseline, dropout=0.5, experiment_name="drop_0.5"),
    ]

    # --- Group 6: Network Architectures ---
    groups["architectures"] = [
        replace(baseline, hidden_layers=[256], experiment_name="arch_256"),
        replace(baseline, hidden_layers=[512, 256], experiment_name="arch_512_256"),
        replace(baseline, hidden_layers=[512, 256, 128], experiment_name="arch_512_256_128"),
        replace(baseline, hidden_layers=[1024, 512, 256], experiment_name="arch_1024_512_256"),
    ]

    # --- Group 7: Loss Functions ---
    groups["loss"] = [
        replace(baseline, loss_fn="cross_entropy", experiment_name="loss_ce"),
        replace(baseline, loss_fn="nll", experiment_name="loss_nll"),
    ]

    # --- Group 8: Weight Decay (L2 Regularization) ---
    groups["weight_decay"] = [
        replace(baseline, weight_decay=0.0, experiment_name="wd_0"),
        replace(baseline, weight_decay=1e-4, experiment_name="wd_1e-4"),
        replace(baseline, weight_decay=1e-3, experiment_name="wd_1e-3"),
    ]

    return groups


def run_sweep(groups_to_run: list[str] | None = None) -> list[dict]:
    """Execute the experiment sweep.

    Args:
        groups_to_run: Optional list of group names to run. If None,
            runs all groups.

    Returns:
        List of result dictionaries from each experiment.
    """
    all_groups = get_experiment_groups()

    if groups_to_run:
        # Filter to requested groups
        groups = {k: v for k, v in all_groups.items() if k in groups_to_run}
        if not groups:
            available = list(all_groups.keys())
            print(f"No matching groups. Available: {available}")
            return []
    else:
        groups = all_groups

    # Count total experiments
    total = sum(len(configs) for configs in groups.values())
    print("\n" + "=" * 60)
    print("MNIST MLP — Experiment Sweep")
    print("=" * 60)
    print(f"  Groups:      {list(groups.keys())}")
    print(f"  Experiments: {total}")
    print()

    all_results = []
    experiment_num = 0
    sweep_start = time.time()

    for group_name, configs in groups.items():
        print(f"\n{'─' * 60}")
        print(f"Group: {group_name} ({len(configs)} experiments)")
        print(f"{'─' * 60}")

        for config in configs:
            experiment_num += 1
            print(f"\n[{experiment_num}/{total}] {config.experiment_name}")

            try:
                result = train(config)
                all_results.append(result)
            except Exception as e:
                print(f"  ❌ FAILED: {e}")
                all_results.append({
                    "experiment_name": config.experiment_name,
                    "test_acc": -1,
                    "test_loss": -1,
                    "error": str(e),
                })

    sweep_time = time.time() - sweep_start

    # --- Summary ---
    print("\n" + "=" * 60)
    print("Sweep Complete!")
    print("=" * 60)
    print(f"  Total experiments: {len(all_results)}")
    print(f"  Total time:        {sweep_time/60:.1f} minutes")
    print()

    # Print results table sorted by test accuracy
    successful = [r for r in all_results if r.get("test_acc", -1) > 0]
    successful.sort(key=lambda r: r["test_acc"], reverse=True)

    print(f"  {'Experiment':<30} {'Test Acc':>10} {'Test Loss':>10} {'Epochs':>8} {'Time':>8}")
    print(f"  {'─' * 30} {'─' * 10} {'─' * 10} {'─' * 8} {'─' * 8}")
    for r in successful:
        print(
            f"  {r['experiment_name']:<30} "
            f"{r['test_acc']:>10.4f} "
            f"{r['test_loss']:>10.4f} "
            f"{r.get('epochs_trained', '?'):>8} "
            f"{r.get('training_time_sec', '?'):>7}s"
        )

    # Generate comparison chart
    print("\nGenerating comparison chart...")
    plot_experiment_comparison(metric="test_acc")

    return all_results


def main():
    parser = argparse.ArgumentParser(
        description="Run MNIST MLP experiment sweep.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--group",
        type=str,
        nargs="+",
        default=None,
        help="Specific experiment groups to run. "
             "Options: optimizers, lr, batch_size, activations, dropout, "
             "architectures, loss, weight_decay. "
             "If not specified, runs all groups.",
    )
    args = parser.parse_args()
    run_sweep(args.group)


if __name__ == "__main__":
    main()
