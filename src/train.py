"""Train and evaluate the shot-make model with season-by-season validation.

Model settings are chosen on 2023-24 and 2024-25. The 2025-26 season is then
scored once as the final test. Results are written to results/.

Usage: python -m src.train
"""

import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from src.features import (
    CATEGORICAL_FEATURES,
    CONTEXT_FEATURES,
    DEFENSE_FEATURES,
    PLAYER_FEATURES,
    SHOT_FEATURES,
    add_history_features,
    add_shot_features,
    load_shots,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SEED = 42
DATA_DIR = Path("data/raw")
RESULTS_DIR = Path("results")
CHARTS_DIR = RESULTS_DIR / "charts"
VALIDATION_SEASONS = ["2023-24", "2024-25"]
TEST_SEASON = "2025-26"
SETTINGS_TO_TRY = [
    {"max_leaf_nodes": 15, "min_samples_leaf": 200},
    {"max_leaf_nodes": 31, "min_samples_leaf": 200},
    {"max_leaf_nodes": 63, "min_samples_leaf": 500},
]
INK, MUTED, BLUE, GRID = "#1f2937", "#6b7280", "#2563eb", "#e5e7eb"


def make_gbm(features: list, settings: dict) -> object:
    """Gradient-boosted trees; shot type and zone are encoded as categories."""
    categories = [column for column in CATEGORICAL_FEATURES if column in features]
    numbers = [column for column in features if column not in categories]
    encoder = ColumnTransformer(
        [
            ("categories", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan), categories),
            ("numbers", "passthrough", numbers),
        ]
    )
    model = HistGradientBoostingClassifier(
        learning_rate=0.05,
        max_iter=400,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=20,
        l2_regularization=1.0,
        categorical_features=list(range(len(categories))),
        random_state=SEED,
        **settings,
    )
    return make_pipeline(encoder, model)


def make_logistic() -> object:
    numbers = ["distance_ft", "abs_x_ft", "is_three", "is_corner_three"]
    transformer = ColumnTransformer(
        [
            ("numbers", make_pipeline(SimpleImputer(), StandardScaler()), numbers),
            ("categories", OneHotEncoder(handle_unknown="ignore"), ["action_type"]),
        ]
    )
    return make_pipeline(transformer, LogisticRegression(max_iter=500))


def predict(model, frame) -> np.ndarray:
    return model.predict_proba(frame)[:, 1]


def run_split(df: pd.DataFrame, target_season: str, settings: dict) -> dict:
    """Train on seasons before the target, then predict the target season."""
    seasons = sorted(df["season"].unique())
    earlier = seasons[: seasons.index(target_season)]
    usable = df[df["season"].isin(earlier + [target_season])].reset_index(drop=True)
    train_mask = usable["season"].isin(earlier)
    target_mask = usable["season"] == target_season
    train, target = usable[train_mask], usable[target_mask]
    y_target = target["made"]

    predictions = {"Constant make rate": np.full(len(target), train["made"].mean())}
    predictions["Logistic regression"] = predict(
        make_logistic().fit(train, train["made"]), target
    )

    shot_model = make_gbm(SHOT_FEATURES, settings).fit(train[SHOT_FEATURES], train["made"])
    expected = pd.Series(predict(shot_model, usable[SHOT_FEATURES]))
    predictions["Shot details only"] = expected[target_mask].to_numpy()

    with_context = SHOT_FEATURES + CONTEXT_FEATURES
    context_model = make_gbm(with_context, settings).fit(train[with_context], train["made"])
    predictions["+ game situation"] = predict(context_model, target[with_context])

    # Only one prior season's worth of history is thin, so the first season just seeds the rates.
    history = add_history_features(usable, expected)
    all_features = with_context + PLAYER_FEATURES + DEFENSE_FEATURES
    fit_rows = history[train_mask & (usable["season"] != earlier[0])]
    final_model = make_gbm(all_features, settings).fit(fit_rows[all_features], fit_rows["made"])
    target_history = history[target_mask]
    predictions["+ player and defense history"] = predict(final_model, target_history[all_features])

    scores = {name: float(log_loss(y_target, values)) for name, values in predictions.items()}
    return {
        "scores": scores,
        "predictions": predictions,
        "target": target_history,
        "final_model": final_model,
        "features": all_features,
        "expected": predictions["Shot details only"],
    }


def game_bootstrap(frame: pd.DataFrame, baseline: np.ndarray, model: np.ndarray, rounds=500) -> list:
    """95% interval for the log-loss improvement, resampling whole games."""
    y = frame["made"].to_numpy()
    def losses(p):
        return -(y * np.log(p) + (1 - y) * np.log(1 - p))
    gain = pd.Series(losses(baseline) - losses(model))
    games = gain.groupby(frame["GAME_ID"].to_numpy()).agg(["sum", "size"])
    rng = np.random.default_rng(SEED)
    picks = rng.integers(0, len(games), (rounds, len(games)))
    totals = games["sum"].to_numpy()[picks].sum(axis=1) / games["size"].to_numpy()[picks].sum(axis=1)
    return [float(np.percentile(totals, 2.5)), float(np.percentile(totals, 97.5))]


def style(ax, title, subtitle) -> None:
    ax.set_title(f"{title}\n", loc="left", color=INK, fontsize=13, fontweight="bold")
    ax.text(0, 1.02, subtitle, transform=ax.transAxes, color=MUTED, fontsize=9.5)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=MUTED, length=0)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_importance(run: dict) -> pd.Series:
    """How much log loss worsens when each group of features is shuffled."""
    frame = run["target"].sample(40_000, random_state=SEED)
    features, model = run["features"], run["final_model"]
    base = log_loss(frame["made"], predict(model, frame[features]))
    groups = {
        "Shot type": ["action_type"],
        "Shot location": ["distance_ft", "loc_x_ft", "abs_x_ft", "loc_y_ft", "shot_angle_deg", "is_three", "is_corner_three", "zone"],
        "Shooter history": PLAYER_FEATURES,
        "Game situation": CONTEXT_FEATURES,
        "Opponent history": DEFENSE_FEATURES,
    }
    rng = np.random.default_rng(SEED)
    result = {}
    for name, columns in groups.items():
        shuffled = frame[features].copy()
        order = rng.permutation(len(frame))
        shuffled[columns] = shuffled[columns].to_numpy()[order]
        result[name] = log_loss(frame["made"], predict(model, shuffled)) - base
    result = pd.Series(result).sort_values()

    fig, ax = plt.subplots(figsize=(8, 3.4), dpi=200)
    ax.barh(result.index, result.values, color=BLUE, height=0.55)
    for y, value in enumerate(result.values):
        ax.text(value, y, f"  {value:.4f}", va="center", color=INK, fontsize=9)
    ax.set_xlim(0, result.max() * 1.15)
    ax.tick_params(axis="y", labelcolor=INK)
    style(ax, "Shot type and location drive the model", "Increase in 2025-26 log loss when a feature group is shuffled")
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "feature_importance.png", facecolor="white")
    plt.close(fig)
    return result


def plot_calibration(run: dict) -> None:
    probabilities = run["predictions"]["+ player and defense history"]
    frame = pd.DataFrame({"p": probabilities, "made": run["target"]["made"].to_numpy()})
    frame["bin"] = pd.qcut(frame["p"], 15, duplicates="drop")
    table = frame.groupby("bin", observed=True).agg(p=("p", "mean"), made=("made", "mean"))

    fig, ax = plt.subplots(figsize=(5.2, 5), dpi=200)
    ax.plot([0.2, 0.9], [0.2, 0.9], color=MUTED, linewidth=1, linestyle=(0, (4, 4)))
    ax.plot(table["p"], table["made"], color=BLUE, linewidth=2, marker="o", markersize=7)
    ax.text(0.71, 0.66, "Perfect calibration", color=MUTED, fontsize=9, rotation=42)
    ax.set_xlabel("Predicted make probability", color=MUTED)
    ax.set_ylabel("Actual make rate", color=MUTED)
    style(ax, "Predicted chances match real make rates", "2025-26 shots, grouped into 15 equal-sized bins")
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "calibration.png", facecolor="white")
    plt.close(fig)


def shot_making_table(run: dict, min_shots: int = 500) -> pd.DataFrame:
    """Points above what a typical shooter would score on the same shots."""
    frame = run["target"].copy()
    frame["expected"] = run["expected"]
    frame["value"] = np.where(frame["is_three"] == 1, 3, 2)
    frame["points"] = frame["made"] * frame["value"]
    frame["expected_points"] = frame["expected"] * frame["value"]
    table = frame.groupby("PLAYER_NAME").agg(
        shots=("made", "size"),
        fg_pct=("made", "mean"),
        expected_fg_pct=("expected", "mean"),
        points=("points", "sum"),
        expected_points=("expected_points", "sum"),
    )
    table = table[table["shots"] >= min_shots].copy()
    table["points_over_expected"] = table["points"] - table["expected_points"]
    table["per_100_shots"] = 100 * table["points_over_expected"] / table["shots"]
    return table.sort_values("points_over_expected", ascending=False).round(3)


def plot_shot_makers(table: pd.DataFrame) -> None:
    top = table.head(10).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=200)
    ax.barh(top.index, top["points_over_expected"], color=BLUE, height=0.6)
    for y, value in enumerate(top["points_over_expected"]):
        ax.text(value, y, f"  +{value:.0f}", va="center", color=INK, fontsize=9)
    ax.set_xlim(0, top["points_over_expected"].max() * 1.12)
    ax.tick_params(axis="y", labelcolor=INK)
    style(ax, "Best shot makers of 2025-26", "Field-goal points above expectation, given shot type and location (500+ shots)")
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "top_shot_makers.png", facecolor="white")
    plt.close(fig)


def main() -> None:
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    paths = sorted(DATA_DIR.glob("shotdetail_*.csv"))
    if not paths:
        raise SystemExit("No data found. Run: python -m src.download_data")
    df = add_shot_features(load_shots(paths))
    print(df.groupby("season")["made"].agg(["size", "mean"]).round(4))

    tuning = []
    for settings in SETTINGS_TO_TRY:
        losses = {
            season: run_split(df, season, settings)["scores"]["+ player and defense history"]
            for season in VALIDATION_SEASONS
        }
        tuning.append({**settings, **losses, "mean": float(np.mean(list(losses.values())))})
        print(tuning[-1])
    best = min(tuning, key=lambda row: row["mean"])
    settings = {key: best[key] for key in SETTINGS_TO_TRY[0]}
    validation = {season: run_split(df, season, settings)["scores"] for season in VALIDATION_SEASONS}

    run = run_split(df, TEST_SEASON, settings)
    y = run["target"]["made"]
    final = run["predictions"]["+ player and defense history"]
    constant = run["predictions"]["Constant make rate"]
    shot_only = run["predictions"]["Shot details only"]
    importance = plot_importance(run)
    plot_calibration(run)
    shot_makers = shot_making_table(run)
    plot_shot_makers(shot_makers)
    shot_makers.to_csv(RESULTS_DIR / "shot_makers_2025_26.csv")

    metrics = {
        "shots_by_season": df.groupby("season")["made"].size().to_dict(),
        "selected_settings": settings,
        "settings_tried": tuning,
        "validation_log_loss": validation,
        "test_season": TEST_SEASON,
        "test_log_loss": run["scores"],
        "test_auc": float(roc_auc_score(y, final)),
        "test_brier": float(brier_score_loss(y, final)),
        "test_mean_predicted": float(final.mean()),
        "test_actual_make_rate": float(y.mean()),
        "improvement_over_constant_95ci": game_bootstrap(run["target"], constant, final),
        "history_gain_over_shot_details_95ci": game_bootstrap(run["target"], shot_only, final),
        "shuffled_feature_importance": importance.sort_values(ascending=False).to_dict(),
    }
    (RESULTS_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: metrics[key] for key in list(metrics)[3:]}, indent=2))
    print(shot_makers.head(10))


if __name__ == "__main__":
    main()
