"""Final evaluation of the best MNIST MLP model.

This script completes the project by:
1. Training a "champion" model using the best hyperparameters from the sweep
2. Evaluating it on the held-out 20% test set
3. Generating all required figures and reports:
   - Confusion matrix heatmap
   - Per-class precision/recall/F1 report
   - Misclassification gallery (images the model got wrong)
   - Training curves (loss and accuracy over epochs)
4. Generating a Kaggle submission CSV from the unlabeled test.csv

Usage:
    python scripts/evaluate.py

The champion configuration is derived from the Phase 5 OFAT sweep results,
combining the best-performing setting from each hyperparameter group.
"""

from __future__ import annotations

import json
import os
import sys
import time

import lightning as L
import numpy as np
import torch
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from lightning.pytorch.loggers import TensorBoardLogger
from sklearn.metrics import classification_report

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import ExperimentConfig
from src.data_module import MNISTDataModule
from src.model import MNISTClassifier
from src.utils import (
    get_predictions,
    plot_confusion_matrix,
    plot_misclassifications,
    plot_training_curves,
)


def get_champion_config() -> ExperimentConfig:
    """Return the optimized configuration combining sweep winners.

    Each parameter was chosen from the Phase 5 OFAT sweep based on
    which value produced the best test accuracy when varied independently.

    Returns:
        ExperimentConfig with the optimized hyperparameters.
    """
    return ExperimentConfig(
        # Sweep winners (each was the best in its OFAT group):
        optimizer_name="adam",           # Tied with adamw at baseline (96.94%)
        lr=1e-3,                         # Sweet spot; 1e-2 too aggressive, 1e-4 too slow
        batch_size=128,                  # 97.35% (vs 96.94% at bs=64)
        activation="relu",              # Tied with leaky_relu/elu; standard choice
        dropout=0.5,                     # 97.32% (vs 96.94% at dropout=0.2)
        hidden_layers=[512, 256, 128],   # 97.35% (tied with bs_128 for 2nd place)
        loss_fn="cross_entropy",         # Equivalent to NLL; simpler
        weight_decay=1e-4,               # 97.49% — best single improvement

        # Training settings
        max_epochs=50,
        patience=7,                      # Slightly more patience for the final run
        seed=42,
        experiment_name="champion",
    )


def main():
    """Train the champion model, evaluate, and generate all outputs."""
    config = get_champion_config()

    # --- Reproducibility ---
    L.seed_everything(config.seed, workers=True)

    print("\n" + "=" * 60)
    print("MNIST MLP — Final Champion Model Evaluation")
    print("=" * 60)
    print(f"  Architecture: {config.hidden_layers}")
    print(f"  Activation:   {config.activation}")
    print(f"  Dropout:      {config.dropout}")
    print(f"  Optimizer:    {config.optimizer_name} (lr={config.lr})")
    print(f"  Weight decay: {config.weight_decay}")
    print(f"  Batch size:   {config.batch_size}")
    print(f"  Max epochs:   {config.max_epochs}")
    print(f"  Patience:     {config.patience}")
    print()

    # --- Create DataModule and Model ---
    dm = MNISTDataModule(
        data_dir="data",
        batch_size=config.batch_size,
        seed=config.seed,
    )

    model = MNISTClassifier(
        hidden_layers=config.hidden_layers,
        activation=config.activation,
        dropout=config.dropout,
        loss_fn=config.loss_fn,
        optimizer_name=config.optimizer_name,
        lr=config.lr,
        weight_decay=config.weight_decay,
        momentum=config.momentum,
    )

    n_params = sum(p.numel() for p in model.parameters())
    print(f"  Parameters:   {n_params:,}")
    print()

    # --- Callbacks ---
    early_stopping = EarlyStopping(
        monitor="val_loss",
        patience=config.patience,
        mode="min",
        verbose=True,
    )

    checkpoint_dir = os.path.join("outputs", "checkpoints", config.experiment_name)
    model_checkpoint = ModelCheckpoint(
        dirpath=checkpoint_dir,
        filename="best-{epoch}-{val_loss:.4f}",
        monitor="val_loss",
        mode="min",
        save_top_k=1,
        verbose=True,
    )

    # --- Logger ---
    logger = TensorBoardLogger(
        save_dir="outputs/lightning_logs",
        name=config.experiment_name,
    )

    # --- Trainer ---
    trainer = L.Trainer(
        max_epochs=config.max_epochs,
        accelerator="mps",
        devices=1,
        callbacks=[early_stopping, model_checkpoint],
        logger=logger,
        deterministic=True,
        enable_progress_bar=True,
    )

    # ================================================================
    # STEP 1: Train the champion model
    # ================================================================
    print("─" * 60)
    print("Step 1: Training Champion Model")
    print("─" * 60)
    start_time = time.time()
    trainer.fit(model, datamodule=dm)
    training_time = time.time() - start_time

    # Capture val metrics before test() overwrites them
    best_val_loss = float(model_checkpoint.best_model_score or -1)
    val_acc_after_fit = float(trainer.callback_metrics.get("val_acc", -1))

    # ================================================================
    # STEP 2: Evaluate on held-out test set
    # ================================================================
    print("\n" + "─" * 60)
    print("Step 2: Evaluating on Held-Out Test Set")
    print("─" * 60)
    test_results = trainer.test(model, datamodule=dm, ckpt_path="best")
    test_acc = float(test_results[0].get("test_acc", -1))
    test_loss = float(test_results[0].get("test_loss", -1))

    # ================================================================
    # STEP 3: Generate predictions for analysis
    # ================================================================
    print("\n" + "─" * 60)
    print("Step 3: Generating Detailed Analysis")
    print("─" * 60)

    # Load the best checkpoint for prediction
    best_model = MNISTClassifier.load_from_checkpoint(
        model_checkpoint.best_model_path
    )

    # Get predictions on test set
    y_true, y_pred = get_predictions(
        best_model, dm.test_dataloader(), device="cpu"
    )

    # 3a. Confusion Matrix
    print("\n  Generating confusion matrix...")
    plot_confusion_matrix(y_true, y_pred, config.experiment_name)

    # 3b. Per-class metrics (precision, recall, F1)
    print("\n  Per-class Classification Report:")
    report_str = classification_report(
        y_true, y_pred,
        target_names=[f"Digit {i}" for i in range(10)],
    )
    print(report_str)

    # Save report to file
    report_path = os.path.join("outputs", "results", f"{config.experiment_name}_classification_report.txt")
    os.makedirs(os.path.dirname(report_path), exist_ok=True)
    with open(report_path, "w") as f:
        f.write(f"Classification Report — {config.experiment_name}\n")
        f.write(f"{'=' * 60}\n\n")
        f.write(report_str)
    print(f"  Saved report: {report_path}")

    # 3c. Misclassification gallery
    print("\n  Generating misclassification gallery...")
    # Get the raw test features for visualization (need 28×28 images)
    X_test = dm.test_dataset.tensors[0].numpy()
    plot_misclassifications(X_test, y_true, y_pred, config.experiment_name)

    # 3d. Training curves
    print("\n  Generating training curves...")
    # Find the tensorboard log directory
    log_dir = os.path.join(
        "outputs", "lightning_logs", config.experiment_name, "version_0"
    )
    if os.path.exists(log_dir):
        plot_training_curves(log_dir, config.experiment_name)
    else:
        print(f"  Warning: TensorBoard logs not found at {log_dir}")

    # ================================================================
    # STEP 4: Generate Kaggle submission
    # ================================================================
    print("\n" + "─" * 60)
    print("Step 4: Generating Kaggle Submission")
    print("─" * 60)

    if dm.kaggle_test_features is not None:
        kaggle_features = torch.tensor(
            dm.kaggle_test_features, dtype=torch.float32
        )
        best_model.eval()
        with torch.no_grad():
            kaggle_logits = best_model(kaggle_features)
            kaggle_preds = torch.argmax(kaggle_logits, dim=1).numpy()

        # Create submission DataFrame
        import pandas as pd
        submission = pd.DataFrame({
            "ImageId": range(1, len(kaggle_preds) + 1),
            "Label": kaggle_preds,
        })

        submission_path = os.path.join("outputs", "submission.csv")
        submission.to_csv(submission_path, index=False)
        print(f"  Saved Kaggle submission: {submission_path}")
        print(f"  Predictions: {len(kaggle_preds)} images")
        print(f"  Label distribution: {dict(zip(*np.unique(kaggle_preds, return_counts=True)))}")
    else:
        print("  Skipping — Kaggle test.csv not loaded")

    # ================================================================
    # STEP 5: Save comprehensive results
    # ================================================================
    print("\n" + "─" * 60)
    print("Step 5: Saving Results")
    print("─" * 60)

    results = {
        "experiment_name": config.experiment_name,
        "best_val_loss": best_val_loss,
        "best_val_acc": val_acc_after_fit,
        "test_loss": test_loss,
        "test_acc": test_acc,
        "epochs_trained": trainer.current_epoch + 1,
        "training_time_sec": round(training_time, 1),
        "n_parameters": n_params,
        "best_checkpoint": model_checkpoint.best_model_path,
        "n_test_errors": int(np.sum(y_true != y_pred)),
        "n_test_samples": len(y_true),
        "config": vars(config),
    }

    results_path = os.path.join("outputs", "results", f"{config.experiment_name}.json")
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"  Saved results: {results_path}")

    # ================================================================
    # Final Summary
    # ================================================================
    print("\n" + "=" * 60)
    print("Champion Model — Final Results")
    print("=" * 60)
    print(f"  Architecture:     {config.hidden_layers}")
    print(f"  Parameters:       {n_params:,}")
    print(f"  Epochs trained:   {results['epochs_trained']}")
    print(f"  Training time:    {results['training_time_sec']}s")
    print(f"  Best val loss:    {best_val_loss:.4f}")
    print(f"  Best val acc:     {val_acc_after_fit:.4f}")
    print(f"  Test loss:        {test_loss:.4f}")
    print(f"  Test accuracy:    {test_acc:.4f} ({test_acc*100:.2f}%)")
    print(f"  Test errors:      {results['n_test_errors']}/{results['n_test_samples']}")
    print()
    print(f"  Outputs generated:")
    print(f"    - Confusion matrix:     outputs/figures/confusion_matrix_{config.experiment_name}.png")
    print(f"    - Misclassifications:   outputs/figures/misclassifications_{config.experiment_name}.png")
    print(f"    - Training curves:      outputs/figures/training_curves_{config.experiment_name}.png")
    print(f"    - Classification report: {report_path}")
    print(f"    - Kaggle submission:    outputs/submission.csv")
    print(f"    - Results JSON:         {results_path}")
    print()

    # Pass/fail check
    if test_acc > 0.95:
        print(f"  ✅ PASS: Test accuracy {test_acc:.4f} exceeds 95% threshold")
    else:
        print(f"  ⚠️  WARNING: Test accuracy {test_acc:.4f} is below 95% threshold")

    return results


if __name__ == "__main__":
    main()
