"""Budget + preference based specification recommender.

The dataset gives price CLASSES (0-3), not rupee prices, so budget is mapped
to a class via editable thresholds. Recommended configs are built from real
phones in the dataset that the model places in the budget's class, ranked by
how well they match the user's priority features."""
import pandas as pd

CLASS_NAMES = ["Low", "Medium", "High", "Very High"]

# Edit to your market. (upper limit in INR for classes 0,1,2; above => 3)
BUDGET_LIMITS_INR = [10000, 20000, 35000]

# usage -> feature weights (slide 9 preference profile)
PROFILES = {
    "gaming":      {"ram": 0.4, "clock_speed": 0.2, "n_cores": 0.2, "battery_power": 0.2},
    "photography": {"pc": 0.4, "fc": 0.2, "int_memory": 0.3, "px_height": 0.1},
    "study":       {"battery_power": 0.4, "int_memory": 0.3, "ram": 0.3},
    "business":    {"battery_power": 0.4, "int_memory": 0.3, "ram": 0.2, "talk_time": 0.1},
    "media":       {"px_height": 0.25, "px_width": 0.25, "sc_h": 0.2, "battery_power": 0.3},
}
PRIORITY_BOOST = {
    "performance": {"ram": 0.2, "clock_speed": 0.1, "n_cores": 0.1},
    "battery": {"battery_power": 0.3},
    "storage": {"int_memory": 0.3},
    "display": {"px_height": 0.15, "px_width": 0.15},
}
TIPS = {
    "gaming": "Prioritise higher RAM capacity, clock speed, CPU cores and battery power.",
    "photography": "Prioritise primary/front camera megapixels and 32GB+ storage.",
    "study": "Prioritise battery life and enough storage for notes and apps.",
    "business": "Prioritise battery, storage and reliable connectivity (4G, Wi-Fi).",
    "media": "Prioritise screen resolution/size together with a large battery.",
}


def budget_to_class(budget_inr):
    for i, lim in enumerate(BUDGET_LIMITS_INR):
        if budget_inr <= lim:
            return i
    return 3


def _minmax(s):
    rng = s.max() - s.min()
    return (s - s.min()) / rng if rng else s * 0


def analyze_tradeoffs(config, weights, df):

    feature_scores = {}

    for feature in weights:
        min_value = df[feature].min()
        max_value = df[feature].max()

        if max_value == min_value:
            normalized = 0.0
        else:
            normalized = (
                (config[feature] - min_value)
                / (max_value - min_value)
            )

        feature_scores[feature] = float(normalized)

    strongest = max(feature_scores, key=feature_scores.get)
    weakest = min(feature_scores, key=feature_scores.get)

    return {
        "strongest_feature": strongest,
        "strongest_score": round(feature_scores[strongest] * 100, 1),
        "weakest_feature": weakest,
        "weakest_score": round(feature_scores[weakest] * 100, 1),
        "feature_scores": {
            feature: round(score * 100, 1)
            for feature, score in feature_scores.items()
        },
    }



def recommend(df, model_bundle, budget_inr, usage, priority=None, top_n=3):
    usage = usage.lower()
    if usage not in PROFILES:
        raise ValueError(f"usage must be one of {list(PROFILES)}")
    weights = dict(PROFILES[usage])
    if priority and priority.lower() in PRIORITY_BOOST:
        for k, v in PRIORITY_BOOST[priority.lower()].items():
            weights[k] = weights.get(k, 0) + v

    target_class = budget_to_class(budget_inr)
    feats = model_bundle["features"]
    data = df.copy()
    data["predicted_class"] = model_bundle["model"].predict(data[feats])
    pool = data[data["predicted_class"] <= target_class]
    in_class = pool[pool["predicted_class"] == target_class]
    if len(in_class) >= top_n:   # prefer exact class, fall back to cheaper
        pool = in_class

    tot = sum(weights.values())
    score = sum(_minmax(df[c]).reindex(pool.index) * w
                for c, w in weights.items()) / tot
    top = pool.assign(match_score=(score * 100).round(1)) \
              .sort_values("match_score", ascending=False).head(top_n)

    cols = ["match_score", "predicted_class"] + list(weights) 
    return {
        "budget_class": CLASS_NAMES[target_class],
        "tip": TIPS[usage],
        "priority_features": sorted(weights, key=weights.get, reverse=True),
        "configs": top[cols].reset_index(drop=True),
    }


def predict_class(model_bundle, spec: dict):
    row = pd.DataFrame([spec])[model_bundle["features"]]
    return int(model_bundle["model"].predict(row)[0])
