"""Streamlit interface for the Mobile Budget Optimizer.

Run from the project root:
    streamlit run app.py
"""
from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

from src import recommender, train_evaluate

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "train.csv"
MODEL_PATH = ROOT / "outputs" / "best_model.joblib"
OUTPUTS = ROOT / "outputs"

st.set_page_config(page_title="Mobile Budget Optimizer", page_icon="📱", layout="wide")
st.title("📱 AI-Based Mobile Specification & Budget Optimizer")
st.caption("Decision Tree + KNN | Budget-aware hardware recommendations")

if DATA_PATH.exists():
    st.success("Dataset found: data/train.csv")
else:
    st.warning(
        "data/train.csv was not found. Training will create synthetic sample data. "
        "Synthetic-data metrics are for demonstration only, not real model results. "
        "Download the Kaggle dataset and place it at data/train.csv for actual evaluation."
    )


def load_bundle():
    if not MODEL_PATH.exists():
        return None
    return joblib.load(MODEL_PATH)


def load_dataset():
    if not DATA_PATH.exists():
        return None
    return pd.read_csv(DATA_PATH)


def show_model_artifacts():
    metrics_path = OUTPUTS / "model_comparison.csv"
    importance_path = OUTPUTS / "feature_importance.csv"
    if metrics_path.exists():
        st.subheader("Model comparison")
        metrics = pd.read_csv(metrics_path)
        st.dataframe(metrics, use_container_width=True, hide_index=True)
        if {"Model", "Accuracy"}.issubset(metrics.columns):
            st.bar_chart(metrics.set_index("Model")["Accuracy"])
    if importance_path.exists():
        st.subheader("Decision Tree feature importance")
        importance = pd.read_csv(importance_path)
        st.dataframe(importance, use_container_width=True, hide_index=True)
    for filename, heading in [
        ("confusion_matrices.png", "Confusion matrices"),
        ("model_comparison.png", "Model comparison chart"),
        ("feature_importance.png", "Feature importance chart"),
        ("decision_tree.png", "Decision Tree visualisation"),
    ]:
        image_path = OUTPUTS / filename
        if image_path.exists():
            st.subheader(heading)
            st.image(str(image_path), use_container_width=True)


with st.sidebar:
    st.header("Project controls")
    st.write("Train both ML models and generate evaluation outputs.")
    if st.button("Train / retrain models", type="primary", use_container_width=True):
        try:
            with st.spinner("Training Decision Tree and KNN. This may take a little while..."):
                train_evaluate.main()
            st.success("Training completed. Model and evaluation files were saved in outputs/.")
            st.rerun()
        except Exception as exc:
            st.error(f"Training failed: {exc}")
    st.divider()
    st.caption("The dataset contains price classes (0–3), not actual phone prices. Budget thresholds are approximate.")

bundle = load_bundle()
if bundle is None:
    st.info("No trained model was found. Use **Train / retrain models** in the sidebar first.")
    st.stop()

st.caption(f"Currently loaded model: **{bundle.get('name', 'Saved model')}**")
predict_tab, recommend_tab, analytics_tab = st.tabs(
    ["🔍 Price prediction", "🎯 Budget optimizer", "📊 Model analytics"]
)

# Kaggle Mobile Price Classification feature schema and sensible input defaults.
FEATURE_INPUTS = [
    ("battery_power", "Battery capacity (mAh)", 500, 2000, 1000, 50, "int"),
    ("blue", "Bluetooth", 0, 1, 1, 1, "binary"),
    ("clock_speed", "Clock speed (GHz)", 0.5, 3.0, 1.5, 0.1, "float"),
    ("dual_sim", "Dual SIM", 0, 1, 1, 1, "binary"),
    ("fc", "Front camera (MP)", 0, 20, 5, 1, "int"),
    ("four_g", "4G support", 0, 1, 1, 1, "binary"),
    ("int_memory", "Internal memory (GB)", 2, 64, 32, 2, "int"),
    ("m_dep", "Mobile depth (cm)", 0.1, 1.0, 0.5, 0.1, "float"),
    ("mobile_wt", "Mobile weight (g)", 80, 200, 150, 5, "int"),
    ("n_cores", "Number of processor cores", 1, 8, 4, 1, "int"),
    ("pc", "Primary camera (MP)", 0, 20, 12, 1, "int"),
    ("px_height", "Pixel resolution height", 0, 1960, 1280, 20, "int"),
    ("px_width", "Pixel resolution width", 500, 1998, 1080, 20, "int"),
    ("ram", "RAM (MB)", 256, 4000, 2000, 128, "int"),
    ("sc_h", "Screen height (cm)", 5, 19, 15, 1, "int"),
    ("sc_w", "Screen width (cm)", 0, 18, 8, 1, "int"),
    ("talk_time", "Talk time (hours)", 2, 20, 10, 1, "int"),
    ("three_g", "3G support", 0, 1, 1, 1, "binary"),
    ("touch_screen", "Touchscreen", 0, 1, 1, 1, "binary"),
    ("wifi", "Wi-Fi", 0, 1, 1, 1, "binary"),
]

with predict_tab:
    st.subheader("Predict a phone's price category")
    st.write("Enter hardware specifications. The saved best-performing model will predict a category.")
    with st.form("prediction_form"):
        values = {}
        left, right = st.columns(2)
        for index, (key, label, minimum, maximum, default, step, kind) in enumerate(FEATURE_INPUTS):
            with (left if index % 2 == 0 else right):
                if kind == "binary":
                    values[key] = st.selectbox(
                        label, [0, 1], index=default,
                        format_func=lambda value: "Yes" if value else "No", key=f"pred_{key}"
                    )
                elif kind == "float":
                    values[key] = st.number_input(
                        label, min_value=float(minimum), max_value=float(maximum),
                        value=float(default), step=float(step), key=f"pred_{key}"
                    )
                else:
                    values[key] = st.number_input(
                        label, min_value=int(minimum), max_value=int(maximum),
                        value=int(default), step=int(step), key=f"pred_{key}"
                    )
        submitted = st.form_submit_button("Predict price category", type="primary", use_container_width=True)
    if submitted:
        try:
            prediction = recommender.predict_class(bundle, values)
            st.success(f"Predicted price category: {prediction} — {recommender.CLASS_NAMES[prediction]}")
            st.caption("This is a dataset price category, not an exact rupee price.")
        except Exception as exc:
            st.error(f"Prediction failed: {exc}")

with recommend_tab:
    st.subheader("Find specifications for your budget and usage")
    df = load_dataset()
    if df is None:
        st.error("The dataset file is missing. Add Kaggle train.csv to data/ and train the models before using recommendations.")
    else:
        with st.form("recommendation_form"):
            budget = st.number_input("Your budget (₹)", min_value=1000, max_value=200000, value=25000, step=1000)
            usage = st.selectbox("Main usage", list(recommender.PROFILES.keys()))
            priority = st.selectbox("Additional priority", ["None"] + list(recommender.PRIORITY_BOOST.keys()))
            top_n = st.slider("Number of recommendations", min_value=1, max_value=5, value=3)
            recommend_submitted = st.form_submit_button("Generate recommendations", type="primary", use_container_width=True)
        if recommend_submitted:
            try:
                result = recommender.recommend(
                    df, bundle, float(budget), usage,
                    None if priority == "None" else priority, top_n=top_n
                )
                st.metric("Approximate budget category", result["budget_class"])
                st.info(result["tip"])
                st.write("**Prioritised hardware features:** " + ", ".join(result["priority_features"]))
                st.write("**Suggested configurations from the dataset**")
                st.dataframe(result["configs"], use_container_width=True, hide_index=True)
                st.caption("These are matching specification records from the dataset, not purchasable phone models or live market prices.")
            except Exception as exc:
                st.error(f"Recommendation failed: {exc}")

with analytics_tab:
    st.subheader("Training and evaluation results")
    show_model_artifacts()
    if not (OUTPUTS / "model_comparison.csv").exists():
        st.info("Evaluation reports are not available yet. Retrain the models using the sidebar.")
