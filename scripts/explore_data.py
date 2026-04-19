"""Exploratory Data Analysis for the MNIST Digit Recognizer dataset.

Run this script to produce data quality reports and visualizations:
    python scripts/explore_data.py

Outputs saved to outputs/figures/:
    - class_distribution.png  — bar chart of digit counts
    - sample_images.png       — grid of example images per class
    - pixel_intensity.png     — average pixel intensity per digit
    - data_quality_report.txt — text summary of cleaning results

This script uses the MNISTDataModule to load and clean the data,
then produces visualizations for the EDA section of our analysis.
"""

import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# Add project root to path so we can import from src/
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data_module import MNISTDataModule


def ensure_output_dirs() -> str:
    """Create output directories if they don't exist."""
    figures_dir = os.path.join("outputs", "figures")
    os.makedirs(figures_dir, exist_ok=True)
    return figures_dir


def plot_class_distribution(labels: np.ndarray, figures_dir: str) -> None:
    """Plot bar chart showing the count of each digit class.

    This checks for class imbalance — if one digit has significantly
    fewer samples, the model might struggle with it. In classification
    problems, imbalanced datasets can bias the model toward the majority
    class (a review question for your course).

    Args:
        labels: Array of integer labels (0-9).
        figures_dir: Directory to save the figure.
    """
    fig, ax = plt.subplots(figsize=(10, 6))

    # Count occurrences of each digit
    unique, counts = np.unique(labels, return_counts=True)

    # Color bars by count to highlight any imbalance
    colors = sns.color_palette("viridis", n_colors=len(unique))
    bars = ax.bar(unique, counts, color=colors, edgecolor="black", linewidth=0.5)

    # Add count labels on top of each bar
    for bar, count in zip(bars, counts):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 50,
            f"{count:,}",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )

    ax.set_xlabel("Digit Class", fontsize=12)
    ax.set_ylabel("Sample Count", fontsize=12)
    ax.set_title("Class Distribution — MNIST Digit Recognizer", fontsize=14)
    ax.set_xticks(unique)

    # Add a horizontal line for the mean to visualize balance
    mean_count = counts.mean()
    ax.axhline(y=mean_count, color="red", linestyle="--", alpha=0.7, label=f"Mean: {mean_count:,.0f}")
    ax.legend(fontsize=10)

    plt.tight_layout()
    filepath = os.path.join(figures_dir, "class_distribution.png")
    fig.savefig(filepath, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {filepath}")


def plot_sample_images(features: np.ndarray, labels: np.ndarray, figures_dir: str) -> None:
    """Plot a grid of sample images — 5 examples per digit class.

    This lets us visually verify that:
    1. The data loaded correctly (images look like digits)
    2. Labels match the images
    3. There's visual variety within each class

    Args:
        features: Normalized pixel array, shape (N, 784).
        labels: Array of integer labels (0-9).
        figures_dir: Directory to save the figure.
    """
    n_per_class = 5
    n_classes = 10
    fig, axes = plt.subplots(n_classes, n_per_class, figsize=(10, 20))

    for digit in range(n_classes):
        # Find indices of this digit
        digit_indices = np.where(labels == digit)[0]
        # Pick the first n_per_class examples
        sample_indices = digit_indices[:n_per_class]

        for col, idx in enumerate(sample_indices):
            ax = axes[digit, col]
            # Reshape 784 → 28×28 for display
            image = features[idx].reshape(28, 28)
            ax.imshow(image, cmap="gray_r")  # gray_r: black digit on white bg
            ax.axis("off")

            # Label the first column with the digit class
            if col == 0:
                ax.set_ylabel(f"Digit {digit}", fontsize=12, rotation=0, labelpad=50)
                ax.yaxis.set_label_position("left")
                ax.axis("on")
                ax.set_xticks([])
                ax.set_yticks([])

    fig.suptitle("Sample Images — 5 Examples Per Digit", fontsize=16, y=1.01)
    plt.tight_layout()
    filepath = os.path.join(figures_dir, "sample_images.png")
    fig.savefig(filepath, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {filepath}")


def plot_pixel_intensity(features: np.ndarray, labels: np.ndarray, figures_dir: str) -> None:
    """Plot the average pixel intensity for each digit class.

    This reveals the "average shape" of each digit — a useful sanity check
    and an interesting visualization showing how digits differ spatially.

    Args:
        features: Normalized pixel array, shape (N, 784).
        labels: Array of integer labels (0-9).
        figures_dir: Directory to save the figure.
    """
    fig, axes = plt.subplots(2, 5, figsize=(12, 5))

    for digit in range(10):
        ax = axes[digit // 5, digit % 5]
        digit_images = features[labels == digit]
        mean_image = digit_images.mean(axis=0).reshape(28, 28)
        ax.imshow(mean_image, cmap="hot")
        ax.set_title(f"Digit {digit}", fontsize=11)
        ax.axis("off")

    fig.suptitle("Average Pixel Intensity Per Digit", fontsize=14)
    plt.tight_layout()
    filepath = os.path.join(figures_dir, "pixel_intensity.png")
    fig.savefig(filepath, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {filepath}")


def plot_split_distributions(dm: MNISTDataModule, figures_dir: str) -> None:
    """Plot class distribution across train/val/test splits.

    Verifies that stratification worked — all three splits should have
    nearly identical class proportions. If they don't, something went
    wrong with the splitting.

    Args:
        dm: A setup MNISTDataModule with train/val/test datasets.
        figures_dir: Directory to save the figure.
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
    split_names = ["Train", "Validation", "Test"]
    datasets = [dm.train_dataset, dm.val_dataset, dm.test_dataset]
    colors = sns.color_palette("viridis", n_colors=10)

    for ax, name, dataset in zip(axes, split_names, datasets):
        # Extract labels from TensorDataset (second element)
        labels = dataset.tensors[1].numpy()
        unique, counts = np.unique(labels, return_counts=True)
        proportions = counts / counts.sum() * 100

        ax.bar(unique, proportions, color=colors, edgecolor="black", linewidth=0.5)
        ax.set_title(f"{name} ({len(labels):,} samples)", fontsize=12)
        ax.set_xlabel("Digit", fontsize=10)
        ax.set_xticks(range(10))
        if ax == axes[0]:
            ax.set_ylabel("Percentage (%)", fontsize=10)

    fig.suptitle("Class Proportions Across Splits (Stratification Check)", fontsize=14)
    plt.tight_layout()
    filepath = os.path.join(figures_dir, "split_distributions.png")
    fig.savefig(filepath, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {filepath}")


def write_quality_report(dm: MNISTDataModule, figures_dir: str) -> None:
    """Write a text summary of data quality findings.

    Args:
        dm: A prepared MNISTDataModule with cleaning report.
        figures_dir: Directory to save the report.
    """
    report = dm.cleaning_report
    report_path = os.path.join(figures_dir, "data_quality_report.txt")

    lines = [
        "=" * 60,
        "MNIST Digit Recognizer — Data Quality Report",
        "=" * 60,
        "",
        f"Duplicates found:     {report['duplicates_found']}",
        f"Out-of-range rows:    {report['out_of_range_rows']}",
        f"Blank images:         {report['blank_images']}",
        f"Final sample count:   {report['final_sample_count']:,}",
        "",
        "Split sizes:",
        f"  Train:      {len(dm.train_dataset):,} samples",
        f"  Validation: {len(dm.val_dataset):,} samples",
        f"  Test:       {len(dm.test_dataset):,} samples",
        "",
        "Pixel value range after normalization: [0.0, 1.0]",
        "Feature dimensionality: 784 (28×28 pixels, flattened)",
        "Number of classes: 10 (digits 0–9)",
        "",
    ]

    # Add per-class counts
    lines.append("Per-class distribution (training set):")
    train_labels = dm.train_dataset.tensors[1].numpy()
    for digit in range(10):
        count = (train_labels == digit).sum()
        pct = count / len(train_labels) * 100
        lines.append(f"  Digit {digit}: {count:,} ({pct:.1f}%)")

    lines.append("")
    lines.append("=" * 60)

    with open(report_path, "w") as f:
        f.write("\n".join(lines))

    print(f"  Saved: {report_path}")

    # Also print to console
    for line in lines:
        print(f"  {line}")


def main():
    """Run the complete EDA pipeline."""
    print("\n" + "=" * 60)
    print("MNIST Digit Recognizer — Exploratory Data Analysis")
    print("=" * 60 + "\n")

    # Create output directories
    figures_dir = ensure_output_dirs()

    # Initialize and prepare the DataModule
    dm = MNISTDataModule(data_dir="data", batch_size=64)

    print("Step 1: Loading and cleaning data...")
    dm.prepare_data()

    print("\nStep 2: Creating train/val/test splits...")
    dm.setup()

    print("\nStep 3: Generating visualizations...")
    plot_class_distribution(dm._labels, figures_dir)
    plot_sample_images(dm._features, dm._labels, figures_dir)
    plot_pixel_intensity(dm._features, dm._labels, figures_dir)
    plot_split_distributions(dm, figures_dir)

    print("\nStep 4: Writing data quality report...")
    write_quality_report(dm, figures_dir)

    print("\n✅ EDA complete! Figures saved to outputs/figures/")
    print("   Review the visualizations to verify data quality.\n")


if __name__ == "__main__":
    main()
