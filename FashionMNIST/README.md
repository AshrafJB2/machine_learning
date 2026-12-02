# FashionMNIST

This example trains a small convolutional neural network to classify images
from the FashionMNIST dataset using PyTorch and Torchvision. The training
script applies image augmentation and normalization, then trains for three
epochs.

## Requirements

The repository root manages Python dependencies with `uv`. From the
repository root, install the project dependencies with:

```powershell
uv sync
```

## Run

Run the script from the repository root so its relative dataset path resolves
there:

```powershell
uv run python FashionMNIST\FashionMNIST.py
```

Torchvision downloads the dataset to `.data/` the first time the script runs.
