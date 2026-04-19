# MNIST MLP Classification

**Deep Learning Fundamentals — Sprint 5 Project**

A multi-layer perceptron (MLP) for classifying handwritten digits (0–9) from the [Kaggle Digit Recognizer](https://www.kaggle.com/competitions/digit-recognizer) dataset, built with **PyTorch** and **PyTorch Lightning**.

## Setup

### 1. Create a virtual environment

```bash
python3 -m venv venv
source venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Download the data

1. Go to [kaggle.com/competitions/digit-recognizer/data](https://www.kaggle.com/competitions/digit-recognizer/data)
2. Download `train.csv` and `test.csv`
3. Place both files in the `data/` directory:

```
data/
├── train.csv    # ~73 MB — 42,000 labeled samples
└── test.csv     # ~49 MB — 28,000 unlabeled samples (for Kaggle submission)
```

## Project Structure

```
├── docs/                  # Course materials and documentation
│   ├── technical_deepdive.md   # Educational deep dive (why behind every decision)
│   └── private/           # Personal study notes (gitignored)
├── data/                  # Raw Kaggle CSVs (gitignored)
├── src/                   # Source modules
│   ├── config.py          # Hyperparameter configuration (dataclass)
│   ├── data_module.py     # LightningDataModule — data pipeline
│   ├── model.py           # LightningModule — MLP architecture
│   └── utils.py           # Visualization & evaluation helpers
├── scripts/               # Entry point scripts
│   ├── explore_data.py    # EDA: cleaning, distribution, visualization
│   ├── train.py           # Single training run
│   ├── run_experiments.py # Hyperparameter experiment sweep
│   └── evaluate.py        # Test evaluation + Kaggle submission
├── outputs/               # Training artifacts (gitignored)
│   ├── lightning_logs/    # TensorBoard logs
│   ├── checkpoints/       # Model weights
│   └── figures/           # Generated plots
├── requirements.txt
└── README.md
```

## Usage

```bash
# 1. Explore the data
python scripts/explore_data.py

# 2. Run a single training experiment
python scripts/train.py

# 3. Run all hyperparameter experiments
python scripts/run_experiments.py

# 4. Evaluate the best model
python scripts/evaluate.py

# 5. View training curves
tensorboard --logdir outputs/lightning_logs
```

## Hardware

Trained locally on **MacBook Pro M1** using PyTorch's MPS (Metal Performance Shaders) GPU backend.

## Improvement Suggestions

*To be completed after experimentation — see [docs/technical_deepdive.md](docs/technical_deepdive.md) for full analysis.*
