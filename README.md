# Machine Learning Practice

A personal workspace for learning and experimenting with NumPy, scikit-learn,
XGBoost, and PyTorch. Each area contains small, runnable examples that grow
with the topics being studied.

## Repository Layout

```text
data/
  circles.csv
  titanic/
    train.csv
    test.csv
kaggle/
  titanic.py       # Titanic classification with preprocessing and XGBoost
numpy/
  Linear_Regression_Gradient_Descent.py
pytorch/
  LinearRegression_pytorch.py
  BinaryClassification.py
FashionMNIST/
  FashionMNIST.py  # CNN training example using torchvision's FashionMNIST dataset
  FashionMNIST.ipynb
src/
  machine_learning/
```

## Tools and Topics

- **NumPy:** linear algebra, arrays, and gradient-descent implementations
- **scikit-learn:** preprocessing, model selection, and evaluation
- **XGBoost:** gradient-boosted classification
- **PyTorch:** tensors, automatic differentiation, and neural-network training
- **Torchvision:** FashionMNIST dataset loading and image transforms
- **Pandas/Matplotlib:** data loading, analysis, and visualization

## Getting Started

This project uses Python 3.14 and [uv](https://docs.astral.sh/uv/) for
environment and dependency management.

```powershell
# From the repository root
uv sync

# Activate the virtual environment
.venv\Scripts\Activate.ps1

# Verify the setup
python --version
python -c "import numpy, sklearn, torch, torchvision, pandas; print('Environment ready')"
```

If `uv` is not installed, install it first, then run `uv sync`.

## Running the Examples

Run scripts from the repository root so relative dataset paths resolve
correctly.

```powershell
# NumPy linear regression with gradient descent
python numpy\Linear_Regression_Gradient_Descent.py

# PyTorch linear regression
python pytorch\LinearRegression_pytorch.py

# FashionMNIST convolutional neural network
python FashionMNIST\FashionMNIST.py

# Kaggle Titanic classification
python kaggle\titanic.py
```

The FashionMNIST example downloads the dataset to `.data/` and trains a small
convolutional neural network for three epochs. Run it from the repository root
so the dataset is stored there.

The Titanic script trains an XGBoost classifier and writes a submission file to
`data/gender_submission.csv`.

## Development Notes

- Keep experiments in topic folders instead of the package source directory.
- Run scripts from the repository root.
- Do not commit virtual environments, Kaggle API credentials, datasets that
  are meant to remain private, or generated model checkpoints.
- Prefer `uv add <package>` when introducing a new dependency.

## License

No license has been selected yet.