"""Experiment configuration for MNIST MLP training.

# NOTE: `from __future__ import annotations` (below) makes all type hints
# strings that are evaluated lazily. This allows us to use modern syntax like
# `list[int]` on Python 3.9, which otherwise only supports `List[int]` from
# the typing module. This is a common compatibility pattern.

This module defines the ExperimentConfig dataclass, which serves as the single
source of truth for all hyperparameters in a training run. By centralizing
configuration here, we achieve two course objectives:

1. **Customizability** — Every hyperparameter the course requires us to test
   (optimizer, learning rate, batch size, activation, dropout, architecture,
   loss function) is a field that can be overridden per experiment.

2. **Reproducibility** — Each experiment is fully described by its config,
   and PyTorch Lightning's `save_hyperparameters()` persists these values
   into every checkpoint automatically.

Design Decision: Why dataclasses instead of YAML/JSON config files?
    For a project of this scope, Python dataclasses give us type hints,
    default values, and IDE autocompletion without adding a config-file
    parsing dependency. For larger projects, you'd reach for Hydra or
    LightningCLI.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class ExperimentConfig:
    """Complete specification for a single training experiment.

    Attributes:
        hidden_layers: List of integers defining the width of each hidden layer.
            Example: [512, 256] creates a network with two hidden layers of
            512 and 256 neurons respectively. The input (784) and output (10)
            dimensions are handled automatically by the model.

        activation: Name of the activation function applied after each hidden
            layer. Supported: "relu", "leaky_relu", "elu", "tanh".

        dropout: Dropout probability applied after each hidden layer's
            activation. 0.0 means no dropout. This is a regularization
            technique to prevent overfitting (see course material on
            "the purpose of dropout layers").

        loss_fn: Loss function to use. "cross_entropy" applies
            nn.CrossEntropyLoss (which internally applies LogSoftmax + NLLLoss
            in a numerically stable way). "nll" applies nn.NLLLoss and requires
            a LogSoftmax output layer.

        optimizer_name: Optimization algorithm. "sgd" uses Stochastic Gradient
            Descent with momentum, "adam" uses the Adam optimizer, "adamw" uses
            Adam with decoupled weight decay.

        lr: Learning rate — the step size for each parameter update. Too high
            causes divergence, too low causes slow convergence.

        weight_decay: L2 regularization strength. Penalizes large weights to
            prevent overfitting. This is the "weight decay" referenced in the
            course review questions.

        momentum: Momentum factor for SGD. Ignored by Adam/AdamW. Helps
            accelerate SGD in the relevant direction and dampens oscillations.

        batch_size: Number of samples per gradient update. Affects both
            training speed and generalization (larger batches = smoother
            gradients but potentially worse generalization).

        max_epochs: Maximum number of complete passes through the training data.
            Early stopping will typically halt training before this limit.

        patience: Number of validation checks without improvement before
            early stopping triggers. Prevents wasting compute on a model
            that has stopped learning.

        seed: Random seed for reproducibility. Controls weight initialization,
            data shuffling, and dropout masks.

        experiment_name: Human-readable identifier for TensorBoard logs and
            checkpoint directories.
    """

    # Model architecture
    hidden_layers: list[int] = field(default_factory=lambda: [512, 256])
    activation: str = "relu"
    dropout: float = 0.2
    loss_fn: str = "cross_entropy"

    # Optimizer
    optimizer_name: str = "adam"
    lr: float = 1e-3
    weight_decay: float = 0.0
    momentum: float = 0.9  # Only used by SGD

    # Training
    batch_size: int = 64
    max_epochs: int = 50
    patience: int = 5

    # Reproducibility
    seed: int = 42

    # Metadata
    experiment_name: str = "baseline"
