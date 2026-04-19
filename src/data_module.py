"""PyTorch Lightning DataModule for MNIST digit classification.

This module encapsulates the entire data pipeline — from raw CSV to
training-ready DataLoaders — following the DataModule pattern taught
in the course (deep_learning_pt_3 through pt_6).

The DataModule pattern separates data concerns from model logic:
- prepare_data() handles one-time operations (loading, cleaning)
- setup() handles per-run operations (splitting, tensor creation)
- *_dataloader() methods return ready-to-iterate DataLoaders

Why LightningDataModule instead of raw DataLoaders?
    Encapsulation. By packaging all data logic here, we can swap datasets
    without touching model code. The Trainer automatically calls prepare_data()
    and setup() at the right times, and handles distributed training concerns
    (prepare_data runs once, setup runs on each GPU).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import lightning as L
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset


class MNISTDataModule(L.LightningDataModule):
    """Encapsulated data pipeline for the Kaggle Digit Recognizer dataset.

    Handles loading from CSV, data cleaning, normalization, stratified
    splitting (60/20/20), and DataLoader creation.

    Args:
        data_dir: Path to directory containing train.csv and test.csv.
        batch_size: Number of samples per training batch.
        val_split: Fraction of data reserved for validation (default 0.2).
        test_split: Fraction of data reserved for testing (default 0.2).
        seed: Random seed for reproducible splitting.
        num_workers: Number of parallel data loading workers.

    Example:
        >>> dm = MNISTDataModule(data_dir="data/", batch_size=64)
        >>> dm.prepare_data()   # Load and clean CSV
        >>> dm.setup()          # Split into train/val/test
        >>> for batch in dm.train_dataloader():
        ...     x, y = batch   # x: [64, 784], y: [64]
    """

    def __init__(
        self,
        data_dir: str = "data",
        batch_size: int = 64,
        val_split: float = 0.2,
        test_split: float = 0.2,
        seed: int = 42,
        num_workers: int = 0,
    ):
        super().__init__()
        # save_hyperparameters() stores all __init__ args so they persist
        # in checkpoints. This is the same pattern used in LightningModule.
        self.save_hyperparameters()

        # These will be populated in prepare_data() and setup()
        self._features: Optional[np.ndarray] = None
        self._labels: Optional[np.ndarray] = None
        self._kaggle_test_features: Optional[np.ndarray] = None
        self._cleaning_report: Optional[dict] = None

        # Dataset splits (populated in setup())
        self.train_dataset: Optional[TensorDataset] = None
        self.val_dataset: Optional[TensorDataset] = None
        self.test_dataset: Optional[TensorDataset] = None

    def prepare_data(self) -> None:
        """Load CSV, detect issues, clean data, and normalize.

        This method runs ONCE and on a SINGLE process. It should NOT assign
        state to self that other methods depend on for distributed training.
        However, for our single-GPU setup, we store the cleaned data on self
        for simplicity.

        Operations performed:
        1. Load train.csv and separate labels from pixels
        2. Detect and report duplicate rows
        3. Detect and report corrupted images (blank or out-of-range)
        4. Remove any problematic rows
        5. Normalize pixel values from [0, 255] to [0.0, 1.0]
        6. Load test.csv for optional Kaggle submission
        """
        data_dir = Path(self.hparams.data_dir)
        train_path = data_dir / "train.csv"
        test_path = data_dir / "test.csv"

        if not train_path.exists():
            raise FileNotFoundError(
                f"train.csv not found at {train_path}. "
                "Download from https://www.kaggle.com/competitions/digit-recognizer/data"
            )

        # --- Load labeled training data ---
        print(f"Loading training data from {train_path}...")
        df = pd.read_csv(train_path)
        print(f"  Raw shape: {df.shape[0]} samples, {df.shape[1]} columns")

        labels = df["label"].values
        features = df.drop(columns=["label"]).values

        # --- Data Cleaning ---
        report = {}

        # 1. Duplicate detection
        n_duplicates = df.duplicated().sum()
        report["duplicates_found"] = int(n_duplicates)
        if n_duplicates > 0:
            print(f"  ⚠ Found {n_duplicates} duplicate rows — removing...")
            mask = ~df.duplicated()
            labels = labels[mask]
            features = features[mask]
            print(f"  After dedup: {len(labels)} samples")

        # 2. Out-of-range pixel values
        out_of_range_mask = (features < 0) | (features > 255)
        n_out_of_range = out_of_range_mask.any(axis=1).sum()
        report["out_of_range_rows"] = int(n_out_of_range)
        if n_out_of_range > 0:
            print(f"  ⚠ Found {n_out_of_range} rows with pixels outside [0, 255] — removing...")
            valid_mask = ~out_of_range_mask.any(axis=1)
            labels = labels[valid_mask]
            features = features[valid_mask]

        # 3. Blank images (all pixels are 0)
        blank_mask = features.sum(axis=1) == 0
        n_blank = blank_mask.sum()
        report["blank_images"] = int(n_blank)
        if n_blank > 0:
            print(f"  ⚠ Found {n_blank} blank images (all pixels=0) — removing...")
            labels = labels[~blank_mask]
            features = features[~blank_mask]

        report["final_sample_count"] = len(labels)
        print(f"  Final clean dataset: {len(labels)} samples")

        # 4. Normalize pixels: [0, 255] → [0.0, 1.0]
        #    Why? Neural networks train faster and more stably when inputs
        #    are in a small range. Raw 0-255 values would produce very large
        #    initial activations and gradients.
        features = features.astype(np.float32) / 255.0

        self._features = features
        self._labels = labels
        self._cleaning_report = report

        # --- Load unlabeled Kaggle test data (for submission) ---
        if test_path.exists():
            print(f"Loading Kaggle test data from {test_path}...")
            kaggle_test_df = pd.read_csv(test_path)
            self._kaggle_test_features = kaggle_test_df.values.astype(np.float32) / 255.0
            print(f"  Kaggle test shape: {self._kaggle_test_features.shape[0]} samples")

    def setup(self, stage: Optional[str] = None) -> None:
        """Create train/val/test splits and wrap in TensorDatasets.

        Uses a two-step stratified split to achieve the required 60/20/20:
        1. Split off test set (20%) from the full data
        2. Split remaining 80% into train (75% of 80% = 60%) and val (25% of 80% = 20%)

        Stratification ensures each split maintains the same class proportions
        as the full dataset. This is important because if one split accidentally
        had very few "9"s, the model might not learn that digit well.

        Args:
            stage: Lightning passes "fit", "validate", "test", or "predict".
                   We create all splits regardless, for simplicity.
        """
        if self._features is None:
            self.prepare_data()

        X = self._features
        y = self._labels
        seed = self.hparams.seed
        test_split = self.hparams.test_split
        val_split = self.hparams.val_split

        # Step 1: Split off the test set (20%)
        X_temp, X_test, y_temp, y_test = train_test_split(
            X, y,
            test_size=test_split,
            random_state=seed,
            stratify=y,
        )

        # Step 2: Split remaining data into train and validation
        # val_split=0.2 means 20% of the TOTAL data, but we've already removed
        # 20% for test. So validation is 0.2/0.8 = 0.25 of the remaining data.
        val_fraction_of_remaining = val_split / (1.0 - test_split)
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp,
            test_size=val_fraction_of_remaining,
            random_state=seed,
            stratify=y_temp,
        )

        print(f"\nData splits (seed={seed}):")
        print(f"  Train:      {len(y_train):,} samples ({len(y_train)/len(y)*100:.1f}%)")
        print(f"  Validation: {len(y_val):,} samples ({len(y_val)/len(y)*100:.1f}%)")
        print(f"  Test:       {len(y_test):,} samples ({len(y_test)/len(y)*100:.1f}%)")

        # Convert to PyTorch tensors and wrap in TensorDatasets
        # TensorDataset pairs features (X) with labels (y) so DataLoader
        # can serve them together as (batch_x, batch_y) tuples.
        self.train_dataset = TensorDataset(
            torch.tensor(X_train, dtype=torch.float32),
            torch.tensor(y_train, dtype=torch.long),
        )
        self.val_dataset = TensorDataset(
            torch.tensor(X_val, dtype=torch.float32),
            torch.tensor(y_val, dtype=torch.long),
        )
        self.test_dataset = TensorDataset(
            torch.tensor(X_test, dtype=torch.float32),
            torch.tensor(y_test, dtype=torch.long),
        )

    def train_dataloader(self) -> DataLoader:
        """Return DataLoader for the training set.

        shuffle=True is critical: without it, the model sees data in the same
        order every epoch, which can cause it to learn sequence patterns instead
        of digit patterns. Shuffling is a form of regularization.
        """
        return DataLoader(
            self.train_dataset,
            batch_size=self.hparams.batch_size,
            shuffle=True,
            num_workers=self.hparams.num_workers,
            persistent_workers=self.hparams.num_workers > 0,
        )

    def val_dataloader(self) -> DataLoader:
        """Return DataLoader for the validation set.

        shuffle=False because we want deterministic validation metrics.
        The order doesn't matter — we're just computing loss and accuracy.
        """
        return DataLoader(
            self.val_dataset,
            batch_size=self.hparams.batch_size,
            shuffle=False,
            num_workers=self.hparams.num_workers,
            persistent_workers=self.hparams.num_workers > 0,
        )

    def test_dataloader(self) -> DataLoader:
        """Return DataLoader for the test set.

        This is the held-out 20% that we ONLY use for final evaluation.
        Never use test data for model selection or hyperparameter tuning —
        that's what validation data is for (see course material on
        "Test Set Integrity" and "Adaptive Overfitting").
        """
        return DataLoader(
            self.test_dataset,
            batch_size=self.hparams.batch_size,
            shuffle=False,
            num_workers=self.hparams.num_workers,
            persistent_workers=self.hparams.num_workers > 0,
        )

    @property
    def cleaning_report(self) -> Optional[dict]:
        """Return the data cleaning report from prepare_data()."""
        return self._cleaning_report

    @property
    def kaggle_test_features(self) -> Optional[np.ndarray]:
        """Return the unlabeled Kaggle test features for submission."""
        return self._kaggle_test_features
