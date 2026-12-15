"""Load data, preprocess, train Decision Tree + KNN on the same split,
evaluate (accuracy, precision, recall, F1, confusion matrix) and save plots."""
import os
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
                             classification_report, confusion_matrix)

TARGET = "price_range"
CLASS_NAMES = ["Low", "Medium", "High", "Very High"]
OUT = "outputs"


def load_data(path="data/train.csv"):
    if os.path.exists(path):
        return pd.read_csv(path)

    from src.generate_sample_data import generate

    print("[!] Kaggle dataset not found - using SYNTHETIC data.")

    os.makedirs("data", exist_ok=True)

    synthetic_path = "data/synthetic_train.csv"

    if not os.path.exists(synthetic_path):
        generate().to_csv(synthetic_path, index=False)

    return pd.read_csv(synthetic_path)

def inspect(df):
    print("Shape:", df.shape)
    print("Missing values:", int(df.isna().sum().sum()))
    print("Duplicate rows:", int(df.duplicated().sum()))
    print("Class balance:\n", df[TARGET].value_counts().sort_index().to_string())


def main():
    os.makedirs(OUT, exist_ok=True)
    df = load_data()
    inspect(df)
    df = df.drop_duplicates().dropna()
    X, y = df.drop(columns=TARGET), df[TARGET]
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)

    # Decision tree (primary) - tuned depth
    dt = GridSearchCV(DecisionTreeClassifier(random_state=42),
                      {"max_depth": [3, 5, 7, 10, None],
                       "min_samples_leaf": [1, 5, 10]}, cv=5).fit(X_tr, y_tr)
    # KNN (comparison) - scaling is essential
    knn = GridSearchCV(
        Pipeline([("scale", StandardScaler()), ("knn", KNeighborsClassifier())]),
        {"knn__n_neighbors": [3, 5, 7, 9, 11, 15]}, cv=5).fit(X_tr, y_tr)

    models = {"Decision Tree": dt.best_estimator_, "KNN": knn.best_estimator_}
    print("\nBest DT params:", dt.best_params_)
    print("Best KNN params:", knn.best_params_)

    rows = []
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, (name, m) in zip(axes, models.items()):
        pred = m.predict(X_te)
        p, r, f, _ = precision_recall_fscore_support(
            y_te, pred, average="weighted", zero_division=0)
        rows.append({"Model": name, "Accuracy": accuracy_score(y_te, pred),
                     "Precision": p, "Recall": r, "F1": f})
        print(f"\n=== {name} ===")
        print(classification_report(y_te, pred, target_names=CLASS_NAMES,
                                    zero_division=0))
        sns.heatmap(confusion_matrix(y_te, pred), annot=True, fmt="d",
                    cmap="Blues", xticklabels=CLASS_NAMES,
                    yticklabels=CLASS_NAMES, ax=ax, cbar=False)
        ax.set_title(f"{name} - Confusion Matrix")
        ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    plt.tight_layout(); plt.savefig(f"{OUT}/confusion_matrices.png", dpi=150)
    plt.close()

    res = pd.DataFrame(rows).round(4)
    res.to_csv(f"{OUT}/model_comparison.csv", index=False)
    print("\n", res.to_string(index=False))
    res.set_index("Model").plot(kind="bar", ylim=(0, 1), rot=0, figsize=(7, 4))
    plt.title("Model comparison (same train/test split)")
    plt.tight_layout(); plt.savefig(f"{OUT}/model_comparison.png", dpi=150)
    plt.close()

    # Feature importance (Decision Tree)
    imp = pd.Series(models["Decision Tree"].feature_importances_,
                    index=X.columns).sort_values()
    imp.plot(kind="barh", figsize=(7, 6), title="Feature importance (Decision Tree)")
    plt.tight_layout(); plt.savefig(f"{OUT}/feature_importance.png", dpi=150)
    plt.close()
    imp.sort_values(ascending=False).to_csv(f"{OUT}/feature_importance.csv")

    # Tree diagram (top levels)
    plt.figure(figsize=(16, 8))
    plot_tree(models["Decision Tree"], max_depth=3, feature_names=X.columns,
              class_names=CLASS_NAMES, filled=True, fontsize=7)
    plt.savefig(f"{OUT}/decision_tree.png", dpi=150); plt.close()

    # Select the best model using cross-validation scores
    cv_scores = {
        "Decision Tree": dt.best_score_,
        "KNN": knn.best_score_
    }

    best = max(cv_scores, key=cv_scores.get)

    joblib.dump({
        "model": models[best],
        "features": list(X.columns),
        "name": best
    }, f"{OUT}/best_model.joblib")

    print(f"\nCV scores: {cv_scores}")
    print(f"Saved best model: {best} -> {OUT}/best_model.joblib")


    if __name__ == "__main__":
        main()
