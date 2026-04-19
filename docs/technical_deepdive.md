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

### The DataModule Pattern

The course teaches that data concerns should be encapsulated in a `DataModule` class, separate from the model. Our `MNISTDataModule` in `src/data_module.py` follows this pattern exactly:

```
prepare_data()  →  Load CSV, clean, normalize  (runs ONCE)
setup()         →  Split into train/val/test    (runs on each device)
*_dataloader()  →  Return ready-to-iterate      (called by Trainer)
```

**Why `prepare_data()` and `setup()` are separate:** In distributed training (multiple GPUs), you only want to download/clean data once (`prepare_data`), but each GPU needs its own copy of the splits (`setup`). Even though we're training on a single M1 GPU, we follow this convention for correctness.

### Data Cleaning: What We Check

Our cleaning pipeline checks three things:

| Check | Why It Matters | Finding |
|---|---|---|
| **Duplicate rows** | Duplicates inflate training metrics and waste compute | 0 found |
| **Out-of-range pixels** | Values outside [0, 255] indicate data corruption | 0 found |
| **Blank images** | All-zero images provide no learning signal | 0 found |

The MNIST dataset is famously clean — no issues found. But the cleaning code matters for the grading criteria ("Was the data properly cleaned: duplicates identified, corruptions omitted?") and demonstrates good practice.

### Normalization: Why Divide by 255?

Raw pixel values range from 0 to 255. We normalize to [0.0, 1.0] by dividing by 255:

```python
features = features.astype(np.float32) / 255.0
```

**Why this matters for training:**
- Large input values (0–255) produce large activations, which produce large gradients, which can cause numerical instability
- Normalized inputs [0, 1] keep activations in a reasonable range from the start
- Most weight initialization schemes (like Xavier/Glorot) assume inputs near zero
- Without normalization, the model may still learn, but it will take much longer and be less stable

### The Two-Step Stratified Split

The course requires a **60/20/20** split. We achieve this with two calls to `train_test_split`:

```
Step 1: Split off 20% test  →  80% remaining + 20% test
Step 2: Split remaining 80% →  60% train + 20% val

Key calculation: We want val = 20% of TOTAL
                 After step 1, we have 80% remaining
                 So val = 20/80 = 25% of the remaining data
```

**Why stratified?** The `stratify=y` parameter ensures each split maintains the same class proportions. Without it, random chance could give one split very few "5"s, making evaluation unreliable.

### EDA Findings

Our exploratory data analysis produced 4 visualizations:

1. **Class Distribution** — Digit "1" has the most samples (4,684), digit "5" the fewest (3,795). The imbalance is mild (~10% difference from mean) and unlikely to cause issues, but worth noting.

2. **Sample Images** — Visual inspection confirms data loaded correctly: images look like handwritten digits, labels match the images, and there's good variety in handwriting styles.

3. **Average Pixel Intensity** — Shows the "canonical" shape of each digit. Notice how "1" has a very narrow pattern while "0" and "8" are wider. This hints at why the model might confuse similar-looking digits (4↔9, 3↔8).

4. **Split Distributions** — All three splits (train/val/test) show nearly identical class proportions, confirming stratification worked correctly.

### Python 3.9 Compatibility

We encountered a runtime error with `str | None` type hint syntax (a Python 3.10+ feature). The fix: `from __future__ import annotations` at the top of each module. This makes all annotations "lazy strings" — they're not evaluated at import time, so modern syntax works on older Python versions. This is a common pattern in real-world codebases that need to support multiple Python versions.

---

## Phase 3: Model Architecture

### The Dynamic MLP

Our `MNISTClassifier` in `src/model.py` builds the network dynamically from a `hidden_layers` list. This is a key design decision — instead of hardcoding layers, we construct them in a loop:

```python
layers = []
in_features = 784  # MNIST input

for out_features in hidden_layers:  # e.g., [512, 256]
    layers.append(nn.Linear(in_features, out_features))
    layers.append(get_activation(activation))
    layers.append(nn.Dropout(p=dropout))
    in_features = out_features

layers.append(nn.Linear(in_features, 10))  # Output layer
self.network = nn.Sequential(*layers)
```

**Why this matters:** Changing the architecture from `[512, 256]` to `[1024, 512, 256, 128]` is just changing a list — no code modifications. This makes Phase 5's architecture experiments trivial.

### Why `nn.Sequential`?

`nn.Sequential` chains layers into a single callable. When you call `self.network(x)`, it passes `x` through each layer in order. The alternative — storing each layer separately and calling them manually in `forward()` — works but is more error-prone (you might forget a layer or call them in the wrong order).

### Loss Functions: CrossEntropyLoss vs NLLLoss

The course teaches both, so we support both:

| Loss | What it expects | How it works |
|---|---|---|
| `CrossEntropyLoss` | Raw logits (no Softmax) | Internally applies LogSoftmax + NLLLoss in a numerically stable way |
| `NLLLoss` | Log-probabilities (needs LogSoftmax) | Just the negative log-likelihood part |

We default to `CrossEntropyLoss` because it's simpler (no extra layer needed) and numerically stabler. The `NLLLoss` option adds `nn.LogSoftmax(dim=1)` as the final network layer, producing log-probabilities that NLLLoss expects.

**Why not add Softmax + CrossEntropyLoss?** That would apply Softmax *twice* (once explicitly, once inside CrossEntropyLoss). The math still works but causes numerical issues — log(softmax(softmax(x))) loses precision.

### The Training/Validation/Test Step Pattern

All three steps follow the same structure — forward pass, loss, accuracy — but differ in what Lightning does behind the scenes:

| Step | Gradients | Dropout | Purpose |
|---|---|---|---|
| `training_step` | ✅ Computed | ✅ Active (random neurons disabled) | Learn from data |
| `validation_step` | ❌ No gradients (`torch.no_grad`) | ❌ Off (all neurons active) | Monitor overfitting, guide early stopping |
| `test_step` | ❌ No gradients | ❌ Off | Final evaluation on held-out data |

Lightning handles `model.train()` / `model.eval()` switching automatically — you never call these manually.

### Accuracy via torchmetrics

We use `torchmetrics.functional.accuracy` instead of computing accuracy manually. This is preferred because:
1. It handles edge cases (empty batches, distributed aggregation)
2. The `task="multiclass"` parameter ensures correct computation for multi-class problems
3. It's the Lightning ecosystem's standard metrics library

### Parameter Counting

Our default model `[512, 256]` has **535,818 trainable parameters**:

```
Linear(784 → 512):  784 × 512 + 512 = 401,920  (weights + biases)
Linear(512 → 256):  512 × 256 + 256 = 131,328
Linear(256 → 10):   256 × 10  + 10  =   2,570
                                        ───────
                                Total: 535,818
```

For context, this is a tiny model by modern standards. GPT-3 has 175 billion parameters. But for MNIST (28×28 grayscale images), half a million parameters is more than enough — the dataset is small and the patterns are simple.

---

## Phase 4: Training Infrastructure

### The Training Orchestration

`scripts/train.py` is where all three Lightning pillars come together:

```
ExperimentConfig      →  parse_args() reads CLI or uses defaults
       ↓
MNISTDataModule       →  Created from config (batch_size, seed)
MNISTClassifier       →  Created from config (architecture, optimizer, etc.)
       ↓
L.Trainer             →  Configured with callbacks + logger
       ↓
trainer.fit(model, dm) →  Training loop runs automatically
trainer.test(model, dm) → Final evaluation on held-out test set
       ↓
results.json          →  Saved for later comparison
```

### CLI Argument Design

The training script accepts any hyperparameter as a CLI argument:

```bash
python scripts/train.py --lr 0.01 --activation leaky_relu --experiment_name lr_test
```

Defaults are pulled from `ExperimentConfig()` so they stay in sync. This design means:
- Running without arguments uses the baseline config
- Running with `--lr 0.01` only overrides the learning rate
- The experiment sweep script (Phase 5) can call `train()` programmatically with different configs

### Trainer Configuration

```python
trainer = L.Trainer(
    max_epochs=config.max_epochs,
    accelerator="mps",         # M1 GPU
    devices=1,                 # Single GPU
    callbacks=[early_stopping, model_checkpoint],
    logger=logger,
    deterministic=True,        # Reproducible at slight speed cost
)
```

Key decisions:
- **`deterministic=True`** — Forces PyTorch to use deterministic algorithms. This ensures the same seed always produces the same results, at the cost of ~5% slower training. Essential for reproducibility.
- **`accelerator="mps"`** — Uses the M1's Metal GPU. Lightning handles all tensor placement automatically.
- **`devices=1`** — Single-GPU training (the M1 has one integrated GPU).

### The Callback Strategy

**EarlyStopping** monitors `val_loss` and stops training when improvement stalls:
- `patience=5` means we accept up to 5 epochs of no improvement before stopping
- `mode="min"` means lower val_loss is better
- Without early stopping, the model would train for all 50 epochs even after converging

**ModelCheckpoint** saves the best model weights:
- `save_top_k=1` keeps only the single best checkpoint (saves disk space)
- `monitor="val_loss"`/`mode="min"` saves the model with the lowest validation loss
- The filename includes the epoch and val_loss for easy identification
- After training, `trainer.test(ckpt_path="best")` loads this checkpoint for evaluation

### Bug Found: Val Metrics Lost After Test

During verification, we discovered that `trainer.callback_metrics` gets overwritten when `trainer.test()` runs. The fix: capture validation metrics *between* `fit()` and `test()`:

```python
# Capture BEFORE test() overwrites them
best_val_loss = float(model_checkpoint.best_model_score or -1)
val_acc_after_fit = float(trainer.callback_metrics.get("val_acc", -1))

# Now test() can safely overwrite callback_metrics
test_results = trainer.test(model, datamodule=dm, ckpt_path="best")
```

### Visualization Utilities

`src/utils.py` provides four reusable functions:
1. **`plot_training_curves()`** — Reads TensorBoard event files and plots loss/accuracy over epochs
2. **`plot_confusion_matrix()`** — Heatmap showing which digits the model confuses
3. **`plot_experiment_comparison()`** — Bar chart comparing test accuracy across experiments
4. **`get_predictions()`** — Runs inference on a DataLoader, returns (y_true, y_pred) arrays

### Baseline Results

Quick 3-epoch verification confirmed the pipeline works end-to-end on MPS:
- **Test accuracy: 96.26%** — already strong with just 3 epochs
- **Training time: ~14 seconds** — fast enough for the full experiment sweep
- Checkpoint saved, results JSON written, TensorBoard logs generated

---

## Phase 5: Experiment Sweep

*To be completed after Phase 5 implementation.*

---

## Phase 6: Evaluation & Submission

*To be completed after Phase 6 implementation.*

---

## Phase 7: Analysis & Improvement Suggestions

*To be completed after Phase 7 implementation.*
