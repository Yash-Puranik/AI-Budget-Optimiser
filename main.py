"""AI-Based Mobile Specification & Budget Optimizer - CLI.

  python main.py train
  python main.py recommend --budget 25000 --usage gaming --priority performance
  python main.py predict           # price class for a sample spec
"""
import argparse
import os
import joblib
import pandas as pd
from src import train_evaluate, recommender

MODEL = "outputs/best_model.joblib"


def load_bundle():
    if not os.path.exists(MODEL):
        train_evaluate.main()
    return joblib.load(MODEL)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("train", help="train and evaluate DT and KNN")
    r = sub.add_parser("recommend", help="get specification recommendations")
    r.add_argument("--budget", type=float, help="budget in INR")
    r.add_argument("--usage", choices=list(recommender.PROFILES))
    r.add_argument("--priority", choices=list(recommender.PRIORITY_BOOST))
    sub.add_parser("predict", help="predict price class for an example phone")
    a = ap.parse_args()

    if a.cmd == "train":
        train_evaluate.main()
        return
    bundle = load_bundle()
    df = train_evaluate.load_data()
    if a.cmd == "predict":
        spec = df.drop(columns="price_range").iloc[0].to_dict()
        c = recommender.predict_class(bundle, spec)
        print("Example spec:", spec)
        print("Predicted price class:", c, "-", recommender.CLASS_NAMES[c])
        return
    budget = a.budget if a.budget is not None else float(input("Budget (INR): "))
    usage = a.usage or input(f"Usage {list(recommender.PROFILES)}: ").strip()
    priority = a.priority or (input(
        f"Priority {list(recommender.PRIORITY_BOOST)} (enter to skip): ").strip() or None)
    res = recommender.recommend(df, bundle, budget, usage, priority)
    print(f"\nBudget class : {res['budget_class']}")
    print(f"Tip          : {res['tip']}")
    print(f"Key features : {', '.join(res['priority_features'])}")
    print("\nSuggested configurations (from similar phones in dataset):")
    print(res["configs"].to_string())


if __name__ == "__main__":
    main()
