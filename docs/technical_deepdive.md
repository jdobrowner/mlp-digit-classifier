# Technical Deep Dive: MNIST MLP Classification

This document is a living educational reference that explains **what** we built, **why** we made each decision, and **how** it connects to the deep learning theory from the course. It is updated after each phase of development.

---

## Table of Contents

- [Phase 1: Environment & Project Scaffolding](#phase-1-environment--project-scaffolding)
- [Phase 2: Data Loading & Cleaning](#phase-2-data-loading--cleaning)
- [Phase 3: Model Architecture](#phase-3-model-architecture)
- [Phase 4: Training Infrastructure](#phase-4-training-infrastructure)
- [Phase 5: Experiment Sweep](#phase-5-experiment-sweep)
- [Phase 6: Evaluation & Submission](#phase-6-evaluation--submission)
- [Phase 7: Analysis & Improvement Suggestions](#phase-7-analysis--improvement-suggestions)

---

## Phase 1: Environment & Project Scaffolding

### Why a Multi-File Python Project?

The course materials (deep_learning_pt_3 through pt_6) emphasize **separation of concerns** through three core classes: **Module**, **DataModule**, and **Trainer**. Each class has a single, well-defined responsibility. We mirror this philosophy at the project level:

| File | Course Concept | Responsibility |
|---|---|---|
| `src/model.py` | **Module** | Neural network architecture, loss, optimizer config |
| `src/data_module.py` | **DataModule** | Data loading, cleaning, splitting, DataLoaders |
| `scripts/train.py` | **Trainer** | Orchestrates training, hardware, callbacks |
| `src/config.py` | **HyperParameters** | Centralized experiment configuration |

A Jupyter notebook would combine all these concerns into one file. By using `.py` modules, we get:
- **Testability** — each module can be imported and tested independently
- **Version control** — git diffs are clean and reviewable (notebooks produce noisy JSON diffs)
- **Reusability** — `MNISTClassifier` and `MNISTDataModule` can be imported into any script
- **Code quality** — easier to enforce PEP8 (a grading criterion)

### Why These Dependencies?

#### `torch` — The Foundation
PyTorch is the course's primary framework. It provides:
- `torch.Tensor` — the fundamental data structure (GPU-accelerated multi-dimensional arrays)
- `torch.nn` — neural network building blocks (`Linear`, `ReLU`, `Dropout`, `CrossEntropyLoss`)
- `torch.optim` — optimization algorithms (`SGD`, `Adam`, `AdamW`)
- Autograd — automatic differentiation for backpropagation

#### `lightning` — Structured Training
PyTorch Lightning (imported as `lightning` or `L`) wraps PyTorch to eliminate boilerplate. The course teaches three classes that Lightning implements:

- **`L.LightningModule`** — replaces raw `nn.Module` + manual training loop. You define `training_step()`, `validation_step()`, and `configure_optimizers()`, and Lightning handles the rest (device placement, gradient zeroing, logging).
- **`L.LightningDataModule`** — encapsulates `prepare_data()` → `setup()` → `train_dataloader()` flow.
- **`L.Trainer`** — the execution engine. Handles GPU selection, early stopping, checkpointing, logging — all via constructor arguments.

**Key benefit:** Lightning automatically manages `.to(device)` calls. On our M1 Mac, we simply set `accelerator="mps"` and Lightning routes all tensors to the Apple GPU.

#### `scikit-learn` — Splitting & Metrics
We use `train_test_split` for the required 60/20/20 data split with stratification, and `classification_report` / `confusion_matrix` for evaluation. These are well-tested, standard implementations.

#### `tensorboard` — Visual Monitoring
Lightning's `TensorBoardLogger` writes training/validation metrics to log files that TensorBoard renders as interactive charts. This gives us real-time feedback during training — directly analogous to the `ProgressBoard` utility described in the course.

### The Configuration System

The `ExperimentConfig` dataclass in `src/config.py` is the single source of truth for all hyperparameters. This design was chosen because:

1. **The course requires testing many hyperparameters.** Having them all in one place with sensible defaults makes it easy to create experiment variants by overriding just one field:

```python
# Baseline
baseline = ExperimentConfig()

# Test different learning rate — override just one field
lr_experiment = ExperimentConfig(lr=1e-2, experiment_name="lr_1e-2")
```

2. **`save_hyperparameters()` integration.** When the `LightningModule` calls `self.save_hyperparameters()`, all config values are automatically saved into every checkpoint. This means you can always trace exactly which settings produced a given model.

3. **Type safety.** Python dataclasses provide type hints, default values, and IDE autocompletion — catching errors before runtime.

### Hardware: M1 Mac and MPS

The course states: *"Training should be done on GPU."* Our M1 MacBook Pro has an integrated GPU accessible via PyTorch's **MPS (Metal Performance Shaders)** backend.

**How it works:**
- PyTorch detects the M1 GPU via `torch.backends.mps.is_available()`
- Lightning's `Trainer(accelerator="mps")` routes all computation to this GPU
- For MNIST (small images, small MLP), MPS provides a noticeable speedup over CPU, though the dataset is small enough that even CPU training is fast

**Why not Colab/Kaggle?** Training locally gives us a faster iteration cycle (no upload/download), full filesystem access, and the ability to use our IDE. The M1 GPU satisfies the course's requirement.

### Project Layout Rationale

```
src/     → Importable modules (the "library")
scripts/ → Entry points (the "commands" you run)
docs/    → Documentation and course materials
data/    → Raw data (gitignored — too large for version control)
outputs/ → Generated artifacts (gitignored — reproducible from code + data)
```

This follows the standard Python project convention where:
- `src/` contains code that is **imported** (`from src.model import MNISTClassifier`)
- `scripts/` contains code that is **executed** (`python scripts/train.py`)

This separation prevents circular imports and makes the dependency graph clear: scripts depend on src, never the reverse.

---

## Phase 2: Data Loading & Cleaning

*To be completed after Phase 2 implementation.*

---

## Phase 3: Model Architecture

*To be completed after Phase 3 implementation.*

---

## Phase 4: Training Infrastructure

*To be completed after Phase 4 implementation.*

---

## Phase 5: Experiment Sweep

*To be completed after Phase 5 implementation.*

---

## Phase 6: Evaluation & Submission

*To be completed after Phase 6 implementation.*

---

## Phase 7: Analysis & Improvement Suggestions

*To be completed after Phase 7 implementation.*
