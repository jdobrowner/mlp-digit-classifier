"""Single training run for the MNIST MLP classifier.

This script connects all three pillars of the Lightning pattern:
    DataModule (data)  +  Module (model)  +  Trainer (execution)

Usage:
    # Train with default config (baseline)
    python scripts/train.py

    # Override specific parameters
    python scripts/train.py --lr 0.01 --activation leaky_relu --experiment_name lr_test

How it works:
    1. Parse command-line arguments → ExperimentConfig
    2. Set global seed for reproducibility
    3. Create the DataModule and Model from config
    4. Configure the Trainer with callbacks (EarlyStopping, ModelCheckpoint)
    5. Run trainer.fit() → training loop with validation
    6. Run trainer.test() → evaluate on held-out test set
    7. Print and return summary metrics

All training logs go to outputs/lightning_logs/{experiment_name}/
Best model checkpoint goes to outputs/checkpoints/{experiment_name}/
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import lightning as L
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from lightning.pytorch.loggers import TensorBoardLogger

# Add project root to path so we can import from src/
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import ExperimentConfig
from src.data_module import MNISTDataModule
from src.model import MNISTClassifier


def parse_args() -> ExperimentConfig:
    """Parse command-line arguments into an ExperimentConfig.

    Any argument not provided on the command line uses the default from
    ExperimentConfig. This lets you override just the parameters you want:

        python scripts/train.py --lr 0.01 --dropout 0.3

    Returns:
        An ExperimentConfig populated from CLI args + defaults.
    """
    parser = argparse.ArgumentParser(
        description="Train the MNIST MLP classifier.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Pull defaults from the dataclass so they stay in sync
    defaults = ExperimentConfig()

    parser.add_argument("--hidden_layers", type=int, nargs="+", default=defaults.hidden_layers,
                        help="Hidden layer widths. Example: --hidden_layers 512 256")
    parser.add_argument("--activation", type=str, default=defaults.activation,
                        choices=["relu", "leaky_relu", "elu", "tanh"])
    parser.add_argument("--dropout", type=float, default=defaults.dropout)
    parser.add_argument("--loss_fn", type=str, default=defaults.loss_fn,
                        choices=["cross_entropy", "nll"])
    parser.add_argument("--optimizer_name", type=str, default=defaults.optimizer_name,
                        choices=["sgd", "adam", "adamw"])
    parser.add_argument("--lr", type=float, default=defaults.lr)
    parser.add_argument("--weight_decay", type=float, default=defaults.weight_decay)
    parser.add_argument("--momentum", type=float, default=defaults.momentum)
    parser.add_argument("--batch_size", type=int, default=defaults.batch_size)
    parser.add_argument("--max_epochs", type=int, default=defaults.max_epochs)
    parser.add_argument("--patience", type=int, default=defaults.patience)
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument("--experiment_name", type=str, default=defaults.experiment_name)

    args = parser.parse_args()
    return ExperimentConfig(**vars(args))


def train(config: ExperimentConfig) -> dict:
    """Execute a single training run with the given configuration.

    This function orchestrates the full training pipeline:
    1. Seed everything for reproducibility
    2. Create DataModule and Model from config
    3. Set up callbacks (EarlyStopping, ModelCheckpoint)
    4. Set up TensorBoard logging
    5. Run training with validation
    6. Evaluate on test set
    7. Return summary metrics

    Args:
        config: Complete experiment configuration.

    Returns:
        Dictionary with keys: experiment_name, best_val_loss, best_val_acc,
        test_loss, test_acc, epochs_trained, training_time_sec, and the
        full config for reproducibility.
    """
    # --- Step 1: Reproducibility ---
    # seed_everything sets seeds for: Python random, NumPy, PyTorch (CPU + GPU)
    # This ensures the same config always produces the same results.
    L.seed_everything(config.seed, workers=True)

    print("\n" + "=" * 60)
    print(f"Training: {config.experiment_name}")
    print("=" * 60)
    print(f"  Architecture: {config.hidden_layers}")
    print(f"  Activation:   {config.activation}")
    print(f"  Dropout:      {config.dropout}")
    print(f"  Optimizer:    {config.optimizer_name} (lr={config.lr})")
    print(f"  Batch size:   {config.batch_size}")
    print(f"  Max epochs:   {config.max_epochs}")
    print(f"  Patience:     {config.patience}")
    print(f"  Seed:         {config.seed}")
    print()

    # --- Step 2: Create DataModule and Model ---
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

    print(f"  Parameters:   {sum(p.numel() for p in model.parameters()):,}")
    print()

    # --- Step 3: Callbacks ---

    # EarlyStopping: "Stop if val_loss hasn't improved in {patience} epochs."
    # This prevents wasting time on a model that's overfitting or converged.
    early_stopping = EarlyStopping(
        monitor="val_loss",
        patience=config.patience,
        mode="min",
        verbose=True,
    )

    # ModelCheckpoint: "Save the model with the best val_loss."
    # Even if the model gets worse later (overfitting), we keep the best version.
    checkpoint_dir = os.path.join("outputs", "checkpoints", config.experiment_name)
    model_checkpoint = ModelCheckpoint(
        dirpath=checkpoint_dir,
        filename="best-{epoch}-{val_loss:.4f}",
        monitor="val_loss",
        mode="min",
        save_top_k=1,
        verbose=True,
    )

    # --- Step 4: Logger ---
    # TensorBoard logs training curves that can be visualized with:
    #   tensorboard --logdir outputs/lightning_logs
    logger = TensorBoardLogger(
        save_dir="outputs/lightning_logs",
        name=config.experiment_name,
    )

    # --- Step 5: Trainer ---
    # The Trainer is the execution engine — it handles:
    # - The training loop (forward, backward, optimizer step)
    # - Validation after each epoch
    # - Calling callbacks (early stopping, checkpointing)
    # - GPU placement (accelerator="mps" for M1)
    # - Logging to TensorBoard
    trainer = L.Trainer(
        max_epochs=config.max_epochs,
        accelerator="mps",
        devices=1,
        callbacks=[early_stopping, model_checkpoint],
        logger=logger,
        deterministic=True,  # Ensures reproducible results (may be slightly slower)
        enable_progress_bar=True,
    )

    # --- Step 6: Train ---
    start_time = time.time()
    trainer.fit(model, datamodule=dm)
    training_time = time.time() - start_time

    # Capture validation metrics BEFORE test() overwrites callback_metrics
    best_val_loss = float(model_checkpoint.best_model_score or -1)
    val_acc_after_fit = float(trainer.callback_metrics.get("val_acc", -1))

    # --- Step 7: Test on held-out data ---
    # Uses the best checkpoint (not the last epoch's weights)
    test_results = trainer.test(model, datamodule=dm, ckpt_path="best")

    # --- Step 8: Collect results ---
    results = {
        "experiment_name": config.experiment_name,
        "best_val_loss": best_val_loss,
        "best_val_acc": val_acc_after_fit,
        "test_loss": float(test_results[0].get("test_loss", -1)),
        "test_acc": float(test_results[0].get("test_acc", -1)),
        "epochs_trained": trainer.current_epoch + 1,
        "training_time_sec": round(training_time, 1),
        "best_checkpoint": model_checkpoint.best_model_path,
        "config": vars(config) if hasattr(config, "__dict__") else str(config),
    }

    # Save results as JSON for later comparison
    results_dir = os.path.join("outputs", "results")
    os.makedirs(results_dir, exist_ok=True)
    results_path = os.path.join(results_dir, f"{config.experiment_name}.json")
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2, default=str)

    # Print summary
    print("\n" + "=" * 60)
    print(f"Training Complete: {config.experiment_name}")
    print("=" * 60)
    print(f"  Epochs trained:   {results['epochs_trained']}")
    print(f"  Training time:    {results['training_time_sec']}s")
    print(f"  Best val loss:    {results['best_val_loss']:.4f}")
    print(f"  Best val acc:     {results['best_val_acc']:.4f}")
    print(f"  Test loss:        {results['test_loss']:.4f}")
    print(f"  Test accuracy:    {results['test_acc']:.4f}")
    print(f"  Best checkpoint:  {results['best_checkpoint']}")
    print(f"  Results saved:    {results_path}")
    print()

    return results


def main():
    """Entry point: parse args → train → report."""
    config = parse_args()
    train(config)


if __name__ == "__main__":
    main()
