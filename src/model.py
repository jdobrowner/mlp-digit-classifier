"""PyTorch Lightning Module for MNIST MLP classifier.

This module defines the MNISTClassifier — a configurable multi-layer
perceptron that follows the Module pattern taught in the course
(deep_learning_pt_3 through pt_6).

The architecture is fully dynamic: the number of hidden layers, their
widths, activation function, dropout rate, optimizer, and loss function
are all configurable via constructor arguments (sourced from ExperimentConfig).

Design Decisions:
    - nn.Sequential built dynamically from a list of layer sizes, so
      changing architecture is just changing a list — no code edits needed.
    - CrossEntropyLoss takes raw logits (no manual Softmax), which is
      numerically stable because it fuses LogSoftmax + NLLLoss internally.
    - self.save_hyperparameters() persists the full config into every
      checkpoint, enabling exact model reconstruction.
"""

from __future__ import annotations

import lightning as L
import torch
import torch.nn as nn
from torchmetrics.functional import accuracy


def get_activation(name: str) -> nn.Module:
    """Map an activation function name string to a PyTorch module.

    We store activations as strings (not objects) because strings are
    serializable — they can be saved to checkpoints and config files.
    This function converts strings back to PyTorch modules at model
    construction time.

    Args:
        name: One of "relu", "leaky_relu", "elu", "tanh".

    Returns:
        A PyTorch activation module instance.

    Raises:
        ValueError: If the name is not recognized.
    """
    activations = {
        "relu": nn.ReLU,
        "leaky_relu": nn.LeakyReLU,
        "elu": nn.ELU,
        "tanh": nn.Tanh,
    }
    if name not in activations:
        raise ValueError(
            f"Unknown activation '{name}'. "
            f"Supported: {list(activations.keys())}"
        )
    return activations[name]()


class MNISTClassifier(L.LightningModule):
    """Configurable Multi-Layer Perceptron for MNIST digit classification.

    This module dynamically constructs an MLP from a list of hidden layer
    sizes, with configurable activation, dropout, loss function, and
    optimizer. It follows the course's Module pattern:

        __init__     → Define the network layers
        forward()    → Pure prediction logic (flatten + forward pass)
        training_step()   → Compute loss, log metrics
        validation_step() → Same, but no gradient updates
        test_step()       → Final evaluation metrics
        configure_optimizers() → Return the chosen optimizer

    Architecture diagram (for hidden_layers=[512, 256]):

        Input (batch_size, 784)
            ↓
        Linear(784, 512) → Activation → Dropout
            ↓
        Linear(512, 256) → Activation → Dropout
            ↓
        Linear(256, 10)
            ↓
        Output logits (batch_size, 10)

    Args:
        hidden_layers: List of hidden layer widths. Example: [512, 256]
            creates two hidden layers with 512 and 256 neurons.
        activation: Name of activation function ("relu", "leaky_relu",
            "elu", "tanh").
        dropout: Dropout probability after each hidden layer (0.0 = none).
        loss_fn: Loss function name ("cross_entropy" or "nll").
        optimizer_name: Optimizer name ("sgd", "adam", "adamw").
        lr: Learning rate.
        weight_decay: L2 regularization strength.
        momentum: Momentum factor (only used by SGD).

    Example:
        >>> model = MNISTClassifier(hidden_layers=[512, 256], lr=1e-3)
        >>> x = torch.randn(64, 784)  # Batch of 64 images
        >>> logits = model(x)          # Shape: [64, 10]
    """

    # Constants for MNIST
    INPUT_DIM = 784   # 28 × 28 pixels, flattened
    NUM_CLASSES = 10  # Digits 0–9

    def __init__(
        self,
        hidden_layers: list[int] | None = None,
        activation: str = "relu",
        dropout: float = 0.2,
        loss_fn: str = "cross_entropy",
        optimizer_name: str = "adam",
        lr: float = 1e-3,
        weight_decay: float = 0.0,
        momentum: float = 0.9,
    ):
        super().__init__()

        # Save all constructor args to self.hparams AND to checkpoints.
        # This is the course pattern: every experiment is fully described
        # by its hyperparameters, and can be restored from a checkpoint.
        self.save_hyperparameters()

        # Default hidden layers (can't use mutable default in signature)
        if hidden_layers is None:
            hidden_layers = [512, 256]

        # --- Build the network dynamically ---
        # We construct the layer stack from the hidden_layers list.
        # This makes architecture changes trivial: [512, 256] → [1024, 512, 256]
        # is just changing a list, with no code modifications.
        layers = []
        in_features = self.INPUT_DIM

        for out_features in hidden_layers:
            # Each hidden block: Linear → Activation → Dropout
            layers.append(nn.Linear(in_features, out_features))
            layers.append(get_activation(activation))
            if dropout > 0:
                layers.append(nn.Dropout(p=dropout))
            in_features = out_features

        # Output layer: maps from the last hidden layer to 10 class logits.
        # NOTE: No activation after the output layer!
        # - CrossEntropyLoss expects raw logits (it applies LogSoftmax internally)
        # - For NLLLoss, we add LogSoftmax below
        layers.append(nn.Linear(in_features, self.NUM_CLASSES))

        # If using NLLLoss, add LogSoftmax as the final layer
        if loss_fn == "nll":
            layers.append(nn.LogSoftmax(dim=1))

        # nn.Sequential chains all layers into a single callable module.
        # When we call self.network(x), it passes x through each layer in order.
        self.network = nn.Sequential(*layers)

        # --- Loss function ---
        if loss_fn == "cross_entropy":
            self.loss_fn = nn.CrossEntropyLoss()
        elif loss_fn == "nll":
            self.loss_fn = nn.NLLLoss()
        else:
            raise ValueError(
                f"Unknown loss function '{loss_fn}'. "
                "Supported: 'cross_entropy', 'nll'"
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass: flatten input and pass through the network.

        This method defines the pure prediction logic. Lightning calls
        it during training_step(), validation_step(), and test_step().
        You can also call it directly: model(x).

        Args:
            x: Input tensor of shape (batch_size, 784) — flattened images.

        Returns:
            Logits of shape (batch_size, 10) — one score per digit class.
        """
        return self.network(x)

    def training_step(
        self, batch: tuple[torch.Tensor, torch.Tensor], batch_idx: int
    ) -> torch.Tensor:
        """Process one training batch: forward pass + loss + logging.

        Lightning calls this for every batch in the training DataLoader.
        It handles gradient zeroing, backward pass, and optimizer step
        automatically — we just return the loss.

        Args:
            batch: Tuple of (features, labels) from the DataLoader.
            batch_idx: Index of this batch within the epoch.

        Returns:
            The computed loss (Lightning uses this for backpropagation).
        """
        x, y = batch
        logits = self(x)
        loss = self.loss_fn(logits, y)

        # Compute accuracy for monitoring
        preds = torch.argmax(logits, dim=1)
        acc = accuracy(preds, y, task="multiclass", num_classes=self.NUM_CLASSES)

        # Log metrics for TensorBoard.
        # on_step=True  → log every batch (for detailed curves)
        # on_epoch=True → log epoch average (for summary)
        # prog_bar=True → display in the progress bar during training
        self.log("train_loss", loss, on_step=False, on_epoch=True, prog_bar=True)
        self.log("train_acc", acc, on_step=False, on_epoch=True, prog_bar=True)

        return loss

    def validation_step(
        self, batch: tuple[torch.Tensor, torch.Tensor], batch_idx: int
    ) -> None:
        """Process one validation batch: forward pass + metrics.

        This is identical to training_step() except:
        - Lightning wraps it in torch.no_grad() (no gradient computation)
        - Lightning sets model.eval() (disables dropout, batchnorm in eval mode)
        - We don't return loss (Lightning doesn't backpropagate)

        The val_loss metric is what EarlyStopping and ModelCheckpoint monitor.

        Args:
            batch: Tuple of (features, labels) from the DataLoader.
            batch_idx: Index of this batch within the epoch.
        """
        x, y = batch
        logits = self(x)
        loss = self.loss_fn(logits, y)

        preds = torch.argmax(logits, dim=1)
        acc = accuracy(preds, y, task="multiclass", num_classes=self.NUM_CLASSES)

        # sync_dist=True ensures correct metric aggregation in distributed
        # training. Not strictly needed for single-GPU, but good practice.
        self.log("val_loss", loss, on_epoch=True, prog_bar=True, sync_dist=True)
        self.log("val_acc", acc, on_epoch=True, prog_bar=True, sync_dist=True)

    def test_step(
        self, batch: tuple[torch.Tensor, torch.Tensor], batch_idx: int
    ) -> None:
        """Process one test batch: forward pass + metrics.

        Called only during trainer.test() — the final evaluation on the
        held-out 20% test set that we never used during training or
        model selection.

        Args:
            batch: Tuple of (features, labels) from the DataLoader.
            batch_idx: Index of this batch within the epoch.
        """
        x, y = batch
        logits = self(x)
        loss = self.loss_fn(logits, y)

        preds = torch.argmax(logits, dim=1)
        acc = accuracy(preds, y, task="multiclass", num_classes=self.NUM_CLASSES)

        self.log("test_loss", loss, on_epoch=True, sync_dist=True)
        self.log("test_acc", acc, on_epoch=True, sync_dist=True)

    def configure_optimizers(self) -> torch.optim.Optimizer:
        """Create and return the optimizer specified in hyperparameters.

        This is called once by Lightning before training starts. The
        optimizer choice is a key hyperparameter we'll vary in experiments:
        - SGD: Simple, requires momentum tuning, can find better minima
        - Adam: Adaptive learning rates, works well out of the box
        - AdamW: Adam with proper weight decay decoupling

        Returns:
            A configured PyTorch optimizer instance.
        """
        if self.hparams.optimizer_name == "sgd":
            return torch.optim.SGD(
                self.parameters(),
                lr=self.hparams.lr,
                momentum=self.hparams.momentum,
                weight_decay=self.hparams.weight_decay,
            )
        elif self.hparams.optimizer_name == "adam":
            return torch.optim.Adam(
                self.parameters(),
                lr=self.hparams.lr,
                weight_decay=self.hparams.weight_decay,
            )
        elif self.hparams.optimizer_name == "adamw":
            return torch.optim.AdamW(
                self.parameters(),
                lr=self.hparams.lr,
                weight_decay=self.hparams.weight_decay,
            )
        else:
            raise ValueError(
                f"Unknown optimizer '{self.hparams.optimizer_name}'. "
                "Supported: 'sgd', 'adam', 'adamw'"
            )
