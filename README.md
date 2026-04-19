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

## Results

| Model | Test Accuracy | Test Loss | Epochs | Parameters |
|-------|:------------:|:---------:|:------:|:----------:|
| Baseline (Adam, [512,256], dropout=0.2) | 96.94% | 0.1058 | 12 | 535,818 |
| Best OFAT experiment (`wd_1e-4`) | **97.49%** | 0.0859 | 18 | 535,818 |
| Champion (combined best settings) | 97.10% | 0.1031 | 19 | 567,434 |

### Experiment Sweep (27 experiments, 36.6 minutes on MPS)

Tested 8 hyperparameter dimensions using a one-factor-at-a-time (OFAT) strategy:

- **Optimizers:** Adam/AdamW tied (96.94%), SGD lagged (96.06%) with baseline lr
- **Learning rates:** 1e-3 optimal; 1e-2 too aggressive, 1e-4 too slow
- **Batch sizes:** Larger batches (128, 256) improved accuracy + training speed
- **Activations:** ReLU, LeakyReLU, ELU nearly identical; Tanh worst
- **Dropout:** 0.5 best (97.32%) — baseline model slightly overfits
- **Architectures:** [512, 256, 128] matched best (97.35%)
- **Loss functions:** CrossEntropyLoss ≡ NLLLoss (identical results)
- **Weight decay:** 1e-4 produced the best single result (97.49%)

Full analysis: [docs/technical_deepdive.md](docs/technical_deepdive.md)

## Hardware

Trained locally on **MacBook Pro M1** using PyTorch's MPS (Metal Performance Shaders) GPU backend.

## Improvement Suggestions

| Suggestion | Rationale |
|-----------|-----------|
| **CNN (Convolutional Neural Network)** | Our MLP flattens 28×28 images into 784 vectors, destroying spatial structure. CNNs preserve local pixel relationships via learned filters, reaching ~99.2% on MNIST (LeNet-5). The 4↔9 confusion in our model is a direct consequence of lost spatial info. |
| **Data augmentation** | Random rotations (±10°), translations, and elastic deformations expand the effective training set. Would specifically help with the 4↔9 and 3↔5 confusion patterns visible in our confusion matrix. |
| **Learning rate scheduling** | `ReduceLROnPlateau` or cosine annealing starts with faster learning, then fine-tunes. Our sweep showed lr is the most sensitive hyperparameter — scheduling adapts it automatically. |
| **Batch normalization** | Normalizes activations between layers, stabilizing training and enabling higher learning rates. Often improves both training speed and final accuracy. |
| **Ensemble methods** | Average predictions from 3–5 models trained with different seeds. Reduces variance and typically adds 0.3–0.5% accuracy at the cost of multiplied inference time. |
| **Transfer learning** | Use a pretrained feature extractor (e.g., ResNet on ImageNet) and fine-tune on MNIST. Connects to the course topic of feature extraction vs. fine-tuning. |

