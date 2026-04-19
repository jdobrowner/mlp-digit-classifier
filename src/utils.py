"""Visualization and evaluation utilities for MNIST MLP experiments.

This module provides helper functions for:
- Plotting training curves (loss and accuracy over epochs)
- Generating confusion matrices
- Creating experiment comparison charts
- Saving figures in a consistent format

These utilities are used by scripts/evaluate.py and scripts/run_experiments.py
to produce the figures required for the course submission.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from sklearn.metrics import confusion_matrix


# Consistent figure styling
plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 150,
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
})


def plot_training_curves(
    log_dir: str,
    experiment_name: str,
    save_dir: str = "outputs/figures",
) -> str:
    """Plot loss and accuracy curves from TensorBoard event files.

    Reads the metrics logged during training and creates a two-panel
    figure showing loss and accuracy over epochs for both training and
    validation sets.

    Args:
        log_dir: Path to the TensorBoard log directory
            (e.g., "outputs/lightning_logs/baseline/version_0").
        experiment_name: Name for the figure title and filename.
        save_dir: Directory to save the figure.

    Returns:
        Path to the saved figure.
    """
    # Try to read from the event files using tensorboard
    try:
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
        ea = EventAccumulator(log_dir)
        ea.Reload()

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

        # Plot loss curves
        for tag, label, color in [
            ("train_loss_epoch", "Train Loss", "#2196F3"),
            ("val_loss", "Val Loss", "#F44336"),
        ]:
            if tag in ea.Tags().get("scalars", []):
                events = ea.Scalars(tag)
                steps = [e.step for e in events]
                values = [e.value for e in events]
                ax1.plot(steps, values, label=label, color=color, linewidth=2)

        ax1.set_xlabel("Epoch")
        ax1.set_ylabel("Loss")
        ax1.set_title("Loss Over Training")
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # Plot accuracy curves
        for tag, label, color in [
            ("train_acc_epoch", "Train Acc", "#2196F3"),
            ("val_acc", "Val Acc", "#F44336"),
        ]:
            if tag in ea.Tags().get("scalars", []):
                events = ea.Scalars(tag)
                steps = [e.step for e in events]
                values = [e.value for e in events]
                ax2.plot(steps, values, label=label, color=color, linewidth=2)

        ax2.set_xlabel("Epoch")
        ax2.set_ylabel("Accuracy")
        ax2.set_title("Accuracy Over Training")
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        ax2.set_ylim(0, 1.05)

        fig.suptitle(f"Training Curves — {experiment_name}", fontsize=14, y=1.02)
        plt.tight_layout()

        os.makedirs(save_dir, exist_ok=True)
        filepath = os.path.join(save_dir, f"training_curves_{experiment_name}.png")
        fig.savefig(filepath, bbox_inches="tight")
        plt.close(fig)
        print(f"  Saved training curves: {filepath}")
        return filepath

    except ImportError:
        print("  Warning: tensorboard not available for curve plotting")
        return ""


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    experiment_name: str,
    save_dir: str = "outputs/figures",
) -> str:
    """Plot a confusion matrix heatmap.

    The confusion matrix shows which digits the model confuses with each
    other. Diagonal = correct predictions, off-diagonal = errors.
    Commonly confused pairs (like 4↔9, 3↔8) appear as bright spots
    off the diagonal.

    Args:
        y_true: Ground truth labels, shape (N,).
        y_pred: Predicted labels, shape (N,).
        experiment_name: Name for the figure title and filename.
        save_dir: Directory to save the figure.

    Returns:
        Path to the saved figure.
    """
    cm = confusion_matrix(y_true, y_pred, labels=range(10))

    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=range(10),
        yticklabels=range(10),
        ax=ax,
        square=True,
        linewidths=0.5,
    )
    ax.set_xlabel("Predicted Label", fontsize=12)
    ax.set_ylabel("True Label", fontsize=12)
    ax.set_title(f"Confusion Matrix — {experiment_name}", fontsize=14)

    plt.tight_layout()
    os.makedirs(save_dir, exist_ok=True)
    filepath = os.path.join(save_dir, f"confusion_matrix_{experiment_name}.png")
    fig.savefig(filepath, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved confusion matrix: {filepath}")
    return filepath


def plot_experiment_comparison(
    results_dir: str = "outputs/results",
    save_dir: str = "outputs/figures",
    metric: str = "test_acc",
) -> str:
    """Create a bar chart comparing test accuracy across experiments.

    Reads all JSON result files from the results directory and creates
    a comparison chart, sorted by the chosen metric.

    Args:
        results_dir: Directory containing experiment JSON files.
        save_dir: Directory to save the figure.
        metric: Which metric to compare ("test_acc", "test_loss", etc.).

    Returns:
        Path to the saved figure.
    """
    # Read all result files
    results = []
    for f in sorted(Path(results_dir).glob("*.json")):
        with open(f) as fp:
            results.append(json.load(fp))

    if not results:
        print("  No experiment results found to compare.")
        return ""

    # Sort by metric (descending for accuracy, ascending for loss)
    reverse = "loss" not in metric
    results.sort(key=lambda r: r.get(metric, 0), reverse=reverse)

    names = [r["experiment_name"] for r in results]
    values = [r.get(metric, 0) for r in results]

    fig, ax = plt.subplots(figsize=(max(10, len(names) * 0.8), 6))
    colors = sns.color_palette("viridis", n_colors=len(names))

    bars = ax.barh(range(len(names)), values, color=colors, edgecolor="black", linewidth=0.5)

    # Add value labels on bars
    for bar, val in zip(bars, values):
        ax.text(
            bar.get_width() + 0.002,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.4f}",
            va="center",
            fontsize=9,
            fontweight="bold",
        )

    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names)
    ax.set_xlabel(metric.replace("_", " ").title())
    ax.set_title(f"Experiment Comparison — {metric.replace('_', ' ').title()}", fontsize=14)
    ax.invert_yaxis()  # Best at top

    plt.tight_layout()
    os.makedirs(save_dir, exist_ok=True)
    filepath = os.path.join(save_dir, f"experiment_comparison_{metric}.png")
    fig.savefig(filepath, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved experiment comparison: {filepath}")
    return filepath


def get_predictions(
    model: torch.nn.Module,
    dataloader: torch.utils.data.DataLoader,
    device: str = "cpu",
) -> tuple[np.ndarray, np.ndarray]:
    """Run inference on a dataloader and return predictions + labels.

    Args:
        model: Trained model (will be put in eval mode).
        dataloader: DataLoader to run inference on.
        device: Device to run on ("cpu", "mps", "cuda").

    Returns:
        Tuple of (y_true, y_pred) as numpy arrays.
    """
    model.eval()
    model.to(device)

    all_preds = []
    all_labels = []

    with torch.no_grad():
        for x, y in dataloader:
            x = x.to(device)
            logits = model(x)
            preds = torch.argmax(logits, dim=1)
            all_preds.append(preds.cpu().numpy())
            all_labels.append(y.numpy())

    return np.concatenate(all_labels), np.concatenate(all_preds)


def plot_misclassifications(
    X: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    experiment_name: str,
    n: int = 25,
    save_dir: str = "outputs/figures",
) -> str:
    """Plot a gallery of misclassified images with predicted vs actual labels.

    Shows the images the model got wrong, helping identify patterns in
    failures (e.g., does it confuse 4↔9 or 3↔8?).

    Args:
        X: Feature matrix, shape (N, 784) — flattened pixel values in [0, 1].
        y_true: Ground truth labels, shape (N,).
        y_pred: Predicted labels, shape (N,).
        experiment_name: Name for the figure title and filename.
        n: Maximum number of misclassified images to show.
        save_dir: Directory to save the figure.

    Returns:
        Path to the saved figure.
    """
    # Find misclassified indices
    wrong = np.where(y_true != y_pred)[0]
    if len(wrong) == 0:
        print("  No misclassifications found!")
        return ""

    # Sample up to n misclassifications
    n_show = min(n, len(wrong))
    indices = wrong[:n_show]

    # Grid layout
    cols = 5
    rows = (n_show + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.2, rows * 2.5))
    if rows == 1:
        axes = axes.reshape(1, -1)

    for i, ax in enumerate(axes.flat):
        if i < n_show:
            idx = indices[i]
            img = X[idx].reshape(28, 28)
            ax.imshow(img, cmap="gray")
            ax.set_title(
                f"True: {y_true[idx]}  Pred: {y_pred[idx]}",
                fontsize=9,
                color="red",
                fontweight="bold",
            )
        ax.axis("off")

    fig.suptitle(
        f"Misclassified Images — {experiment_name}\n"
        f"({len(wrong)} total errors, showing {n_show})",
        fontsize=13,
        y=1.02,
    )
    plt.tight_layout()

    os.makedirs(save_dir, exist_ok=True)
    filepath = os.path.join(save_dir, f"misclassifications_{experiment_name}.png")
    fig.savefig(filepath, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved misclassification gallery: {filepath}")
    return filepath
