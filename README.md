# AI-Based Mobile Specification & Budget Optimizer
Group 10, IT-F, Vishwakarma Institute of Technology, Pune - Guide: Prof. Anuja Garande

Predicts a phone's price category (0-3) from hardware specs using a Decision
Tree (primary) and KNN (comparison), then recommends specifications from the
user's budget and usage priorities.

## Setup
    pip install -r requirements.txt
Download `train.csv` from Kaggle into `data/` (see data/README.md).

## Run
    python main.py train
    python main.py recommend --budget 25000 --usage gaming --priority performance
    python main.py predict

Outputs (metrics CSV, confusion matrices, feature importance, tree plot, saved
model) go to `outputs/`.

## Notes
- Dataset has price classes, not rupee prices; budget -> class thresholds are in
  `src/recommender.py` (`BUDGET_LIMITS_INR`) and are approximate.
- Without the Kaggle CSV the code uses synthetic data, so metrics are NOT real
  results. Re-run `train` with the real file before reporting accuracy.
