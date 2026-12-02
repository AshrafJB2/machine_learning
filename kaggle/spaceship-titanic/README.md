# Spaceship Titanic

This project explores the Kaggle Spaceship Titanic classification task: predict
whether each passenger was transported to another dimension.

## Project files

- `spaceship-titanic.ipynb` and `spaceship-titanic-2.ipynb` contain the
  notebook experiments.
- `spaceship-titanic.py` contains a script version of the workflow.
- The dataset is expected under `data/spaceship-titanic/` in the repository
  root. It is not included here.

## Approach

The notebook workflow:

1. Separates `Transported` as the target.
2. Splits cabin information into deck, cabin number, and side.
3. Creates a total-spending feature from passenger spending categories.
4. Imputes missing numeric and categorical values and one-hot encodes
   categorical features.
5. Trains an XGBoost classifier.

The reported validation results use a stratified 80/20 train/validation split.

## Validation results

| Metric | Score |
| --- | ---: |
| Precision | 0.81068524970964 |
| Accuracy | 0.8039102932719954 |
| Recall | 0.7968036529680366 |

These are validation-set metrics, not a Kaggle leaderboard score.
