"""Group-aware Random Forest / XGBoost experiment.

Run preprocess.py first, then:
    python run_experiment.py

Group_ID is passed to all holdout/CV splits and never enters the model features.
All generated files go into ./outputs/.
"""
from pathlib import Path
from itertools import combinations
import json
import os

# Bound native numeric-library threads as well as estimator-level parallelism.
for _thread_var in (
    "OMP_NUM_THREADS", "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"
):
    os.environ[_thread_var] = "1"

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score,
    confusion_matrix, f1_score, matthews_corrcoef, precision_score,
    recall_score, roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV, GroupShuffleSplit, StratifiedGroupKFold,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler
from sklearn.utils.validation import check_is_fitted
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
CLEANED = OUT / "cleaned_diabetes.csv"
OUT.mkdir(parents=True, exist_ok=True)
DPI = 300
SEED = 191
N_JOBS = 1
GROUP_COL = "Group_ID"
TARGET_COL = "Outcome / Target"
BIOLOGICAL_ZERO_FEATURES = [
    "glucose_level (mg/dL)", "Blood Pressure", "SKIN_THICKNESS",
    "Insulin (mu U/ml)", "BMI",
]


def group_stratified_holdout(y, groups, test_size, seed=SEED):
    """Rank GroupShuffleSplit candidates by size fit, then class balance."""
    y = np.asarray(y, dtype=int)
    groups = np.asarray(groups)
    if np.unique(groups).size < 2:
        raise ValueError("At least two unique groups are needed for a holdout.")

    splitter = GroupShuffleSplit(
        n_splits=512, test_size=test_size, random_state=seed
    )
    indices = np.arange(y.size)
    full_positive_rate = float(y.mean())
    candidates = []
    for train_idx, test_idx in splitter.split(indices, y, groups):
        if (len(np.unique(y[train_idx])) < 2
                or len(np.unique(y[test_idx])) < 2):
            continue
        size_error = abs(len(test_idx) / y.size - test_size)
        class_error = (
            abs(float(y[test_idx].mean()) - full_positive_rate)
            + abs(float(y[train_idx].mean()) - full_positive_rate)
        )
        # Seeded candidate order provides deterministic tie-breaking.
        candidates.append(((size_error, class_error), train_idx, test_idx))
    if not candidates:
        raise ValueError("No candidate holdout retained both outcome classes.")
    _, train_idx, test_idx = min(candidates, key=lambda item: item[0])
    assert set(groups[train_idx]).isdisjoint(set(groups[test_idx]))
    return train_idx, test_idx


def make_pipeline(estimator, feature_columns):
    """Use sklearn MissingIndicator before imputation inside the pipeline."""
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import MissingIndicator, SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import FunctionTransformer, RobustScaler

    zero_columns = [c for c in BIOLOGICAL_ZERO_FEATURES if c in feature_columns]
    zero_to_missing = FunctionTransformer(
        _replace_biological_zeros,
        kw_args={"zero_columns": zero_columns},
        feature_names_out="one-to-one",
    )
    numeric_pipeline = Pipeline([
        ("zero_to_missing", clone(zero_to_missing)),
        ("median_imputer", SimpleImputer(
            strategy="median", keep_empty_features=True
        )),
        ("robust_scaler", RobustScaler()),
    ])
    indicator_pipeline = Pipeline([
        ("zero_to_missing", clone(zero_to_missing)),
        ("missing_indicator", MissingIndicator(features="all")),
    ])
    preprocessing = ColumnTransformer([
        ("numeric", numeric_pipeline, list(feature_columns)),
        ("biological_missing", indicator_pipeline, zero_columns),
    ], remainder="drop", verbose_feature_names_out=True)
    return Pipeline([("preprocess", preprocessing), ("model", estimator)])


def _replace_biological_zeros(X, zero_columns):
    """Replace only selected biological zeros and preserve DataFrame labels."""
    result = X.copy()
    for column in zero_columns:
        result.loc[result[column].eq(0), column] = np.nan
    return result


def calculate_metrics(y_true, y_pred, probability):
    return {
        "pr_auc_average_precision": float(
            average_precision_score(y_true, probability)
        ),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall_sensitivity": float(
            recall_score(y_true, y_pred, zero_division=0)
        ),
        "specificity": float(
            recall_score(y_true, y_pred, pos_label=0, zero_division=0)
        ),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, probability)),
        "matthews_corrcoef": float(matthews_corrcoef(y_true, y_pred)),
    }


def record_curve(model_name, count, subset, y_true, probability):
    prediction = (probability >= 0.5).astype(int)
    return {
        "model": model_name,
        "trees_or_rounds": int(count),
        "subset": subset,
        "pr_auc_average_precision": float(
            average_precision_score(y_true, probability)
        ),
        "balanced_accuracy": float(
            balanced_accuracy_score(y_true, prediction)
        ),
    }


def learning_curve_rows(pipeline, X_fit, y_fit, X_valid, y_valid, model_name):
    """Score train and validation data across fitted trees or boosting rounds."""
    fitted = clone(pipeline).fit(X_fit, y_fit)
    transformer = fitted.named_steps["preprocess"]
    estimator = fitted.named_steps["model"]

    fit_matrix = transformer.transform(X_fit)
    valid_matrix = transformer.transform(X_valid)
    y_fit = np.asarray(y_fit, dtype=int)
    y_valid = np.asarray(y_valid, dtype=int)

    if model_name == "Random Forest":
        # Use the number of fitted trees, not the requested parameter value.
        max_count = len(estimator.estimators_)
    else:
        # n_estimators may be None in the sklearn wrapper; the fitted booster
        # reports the actual number of rounds used.
        booster = estimator.get_booster()
        try:
            max_count = int(booster.num_boosted_rounds())
        except AttributeError:
            # Compatibility fallback for XGBoost versions without that method.
            max_count = len(booster.get_dump())

    if max_count < 1:
        raise ValueError(f"{model_name} fitted no trees or boosting rounds.")

    counts = sorted({
        count for count in [1, 5, 10, 25, 50, 75, 100]
        if count <= max_count
    })
    if max_count not in counts:
        counts.append(max_count)

    rows = []

    if model_name == "Random Forest":
        fit_sum = np.zeros(len(y_fit))
        valid_sum = np.zeros(len(y_valid))
        wanted = set(counts)

        for count, tree in enumerate(estimator.estimators_, start=1):
            one_idx = np.flatnonzero(tree.classes_ == 1)
            if len(one_idx):
                fit_sum += tree.predict_proba(fit_matrix)[:, one_idx[0]]
                valid_sum += tree.predict_proba(valid_matrix)[:, one_idx[0]]

            if count in wanted:
                rows.append(record_curve(
                    model_name, count, "train", y_fit, fit_sum / count
                ))
                rows.append(record_curve(
                    model_name, count, "validation", y_valid, valid_sum / count
                ))

    else:
        for count in counts:
            fit_probability = estimator.predict_proba(
                fit_matrix, iteration_range=(0, count)
            )[:, 1]
            valid_probability = estimator.predict_proba(
                valid_matrix, iteration_range=(0, count)
            )[:, 1]

            rows.append(record_curve(
                model_name, count, "train", y_fit, fit_probability
            ))
            rows.append(record_curve(
                model_name, count, "validation", y_valid, valid_probability
            ))

    return rows


def score_fit(score_rows, confusion_rows, error_frames, split_name,
              model_name, fit_name, fitted, X_test, y_test, group_test,
              cv_pr_auc=None, cv_balanced_accuracy=None):
    probability = fitted.predict_proba(X_test)[:, 1]
    prediction = (probability >= 0.5).astype(int)
    row = {
        "split": split_name,
        "model": model_name,
        "fit": fit_name,
        "cv_mean_pr_auc": cv_pr_auc,
        "cv_mean_balanced_accuracy": cv_balanced_accuracy,
    }
    row.update(calculate_metrics(y_test, prediction, probability))
    score_rows.append(row)

    tn, fp, fn, tp = confusion_matrix(
        y_test, prediction, labels=[0, 1]
    ).ravel()
    confusion_rows.append({
        "split": split_name, "model": model_name, "fit": fit_name,
        "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp),
    })

    # Keep IDs for reviewing mistakes, but never put them into model input X.
    errors = X_test.copy()
    errors.insert(0, GROUP_COL, np.asarray(group_test))
    errors["actual"] = np.asarray(y_test)
    errors["predicted"] = prediction
    errors["probability_outcome_1"] = probability
    errors["error_type"] = np.select(
        [(np.asarray(y_test) == 1) & (prediction == 0),
         (np.asarray(y_test) == 0) & (prediction == 1)],
        ["false_negative", "false_positive"], default="correct",
    )
    errors.insert(0, "split", split_name)
    errors.insert(1, "model", model_name)
    errors.insert(2, "fit", fit_name)
    error_frames.append(errors[errors.error_type != "correct"].copy())


def json_safe(value):
    """Convert numpy/pandas values and nonfinite values to strict JSON types."""
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


# Group IDs and outcome are sidecar variables, never feature columns.
data = pd.read_csv(CLEANED)
if GROUP_COL not in data or TARGET_COL not in data:
    raise ValueError(f"Expected {GROUP_COL!r} and {TARGET_COL!r} in {CLEANED}")
groups = data[GROUP_COL].astype(str).to_numpy()
y = pd.to_numeric(data[TARGET_COL], errors="raise").astype(int).to_numpy()
if not set(np.unique(y)).issubset({0, 1}):
    raise ValueError("Outcome / Target must contain only 0 and 1.")
feature_columns = [
    column for column in data.columns if column not in {GROUP_COL, TARGET_COL}
]
X = data[feature_columns].apply(pd.to_numeric, errors="coerce")

# Baselines retain estimator defaults except for reproducibility/one-core limits.
model_specs = {
    "Random Forest": {
        "estimator": RandomForestClassifier(random_state=SEED, n_jobs=N_JOBS),
        "grid": {
            "model__n_estimators": [100, 300],
            "model__max_depth": [None, 10],
            "model__min_samples_leaf": [1, 3],
        },
    },
    "XGBoost": {
        "estimator": XGBClassifier(
            random_state=SEED, n_jobs=N_JOBS, nthread=1
        ),
        "grid": {
            "model__n_estimators": [100, 300],
            "model__max_depth": [3, 5],
            "model__learning_rate": [0.03, 0.1],
        },
    },
}

score_rows, confusion_rows = [], []
error_frames, curve_rows, importance_frames = [], [], []
split_sizes = []

for test_size, split_name in [
    (0.20, "80_train_20_test"),
    (0.38, "62_train_38_test"),
]:
    train_idx, test_idx = group_stratified_holdout(y, groups, test_size)
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]
    group_train, group_test = groups[train_idx], groups[test_idx]
    assert set(group_train).isdisjoint(set(group_test))

    # This internal validation split is also stratified and group-disjoint.
    fit_idx, validation_idx = group_stratified_holdout(
        y_train, group_train, 0.20, seed=SEED
    )
    X_fit, X_validation = X_train.iloc[fit_idx], X_train.iloc[validation_idx]
    y_fit, y_validation = y_train[fit_idx], y_train[validation_idx]
    assert set(group_train[fit_idx]).isdisjoint(set(group_train[validation_idx]))

    split_sizes.append({
        "split": split_name,
        "target_test_fraction": test_size,
        "actual_test_fraction": len(test_idx) / len(y),
        "train_rows": len(train_idx),
        "test_rows": len(test_idx),
        "train_groups": len(set(group_train)),
        "test_groups": len(set(group_test)),
        "validation_rows_inside_train": len(validation_idx),
    })

    # GridSearchCV receives the training group IDs for all five CV folds.
    inner_cv = StratifiedGroupKFold(
        n_splits=5, shuffle=True, random_state=SEED
    )

    for model_name, spec in model_specs.items():
        pipeline = make_pipeline(clone(spec["estimator"]), feature_columns)

        default_fit = clone(pipeline).fit(X_train, y_train)
        score_fit(
            score_rows, confusion_rows, error_frames, split_name, model_name,
            "default", default_fit, X_test, y_test, group_test,
        )

        curve_rows.extend(learning_curve_rows(
            pipeline, X_fit, y_fit, X_validation, y_validation, model_name
        ))

        search = GridSearchCV(
            estimator=pipeline,
            param_grid=spec["grid"],
            scoring={
                "pr_auc": "average_precision",
                "balanced_accuracy": "balanced_accuracy",
            },
            refit="pr_auc",
            cv=inner_cv,
            n_jobs=1,
            return_train_score=False,
            error_score="raise",
        )
        search.fit(X_train, y_train, groups=group_train)
        best_index = search.best_index_
        best_cv_pr_auc = search.cv_results_["mean_test_pr_auc"][best_index]
        best_cv_balanced_accuracy = search.cv_results_[
            "mean_test_balanced_accuracy"
        ][best_index]
        best_model = search.best_estimator_
        score_fit(
            score_rows, confusion_rows, error_frames, split_name, model_name,
            "grid_search_best", best_model, X_test, y_test, group_test,
            cv_pr_auc=float(best_cv_pr_auc),
            cv_balanced_accuracy=float(best_cv_balanced_accuracy),
        )

        feature_names = best_model.named_steps["preprocess"].get_feature_names_out()
        importance_frames.append(pd.DataFrame({
            "feature": feature_names,
            "importance": best_model.named_steps["model"].feature_importances_,
            "model": model_name,
            "split": split_name,
        }))
        with open(
            OUT / f"best_params_{split_name}_{model_name.lower().replace(' ', '_')}.json",
            "w", encoding="utf-8",
        ) as handle:
            json.dump(search.best_params_, handle, indent=2, sort_keys=True)
            handle.write("\n")

# Full score table leads with PR AUC and balanced accuracy.
scores = pd.DataFrame(score_rows).sort_values(
    ["split", "pr_auc_average_precision", "balanced_accuracy", "model", "fit"],
    ascending=[True, False, False, True, True],
).reset_index(drop=True)
lead_columns = ["pr_auc_average_precision", "balanced_accuracy"]
scores = scores[lead_columns + [c for c in scores.columns if c not in lead_columns]]
confusion_table = pd.DataFrame(confusion_rows)
curves = pd.DataFrame(curve_rows)
errors = (
    pd.concat(error_frames, ignore_index=True)
    if error_frames else pd.DataFrame()
)

# Make the JSON score order and winner definition explicit and deterministic.
tuned_scores = scores[scores.fit == "grid_search_best"]
per_split_winners = {}
for split_name in sorted(tuned_scores.split.unique()):
    subset = tuned_scores[tuned_scores.split == split_name].sort_values(
        ["pr_auc_average_precision", "balanced_accuracy", "model"],
        ascending=[False, False, True],
    )
    per_split_winners[split_name] = str(subset.iloc[0].model)
mean_ap = tuned_scores.groupby("model").pr_auc_average_precision.mean()
overall_winner = sorted(
    mean_ap.index,
    key=lambda model: (-float(mean_ap.loc[model]), str(model)),
)[0]

summary = {
    "seed": SEED,
    "n_jobs": N_JOBS,
    "xgboost_nthread": 1,
    "group_id_excluded_from_features": True,
    "outer_splits": split_sizes,
    "lead_metrics": ["pr_auc_average_precision", "balanced_accuracy"],
    "scores": scores.to_dict(orient="records"),
    "confusion_matrices": confusion_table.to_dict(orient="records"),
    "best_params": {
        path.stem: json.loads(path.read_text(encoding="utf-8"))
        for path in sorted(OUT.glob("best_params_*.json"))
    },
    "pr_auc_winner_by_split": per_split_winners,
    "mean_tuned_test_pr_auc_by_model": {
        str(model): float(mean_ap.loc[model]) for model in sorted(mean_ap.index)
    },
    "overall_pr_auc_winner_by_mean_tuned_test_score": str(overall_winner),
}
with open(OUT / "results_summary.json", "w", encoding="utf-8") as handle:
    json.dump(json_safe(summary), handle, indent=2, sort_keys=True, allow_nan=False)
    handle.write("\n")

# Machine-readable companion files are also kept in outputs/.
confusion_table.to_csv(OUT / "confusion_matrices.csv", index=False)
curves.to_csv(OUT / "train_validation_curves.csv", index=False)
errors.to_csv(OUT / "false_negatives_vs_false_positives.csv", index=False)
importance = pd.concat(importance_frames, ignore_index=True)
mean_importance = importance.groupby("feature", as_index=False).importance.mean()
mean_importance = mean_importance.sort_values(
    "importance", ascending=False
).reset_index(drop=True)
mean_importance.to_csv(OUT / "feature_importance.csv", index=False)

# Plot train and validation metrics across trees / boosting rounds.
fig, axes = plt.subplots(2, 2, figsize=(12, 8))
for row, model_name in enumerate(model_specs):
    model_curves = curves[curves.model == model_name]
    for col, metric in enumerate([
        "pr_auc_average_precision", "balanced_accuracy"
    ]):
        ax = axes[row, col]
        for subset_name in ["train", "validation"]:
            curve = model_curves[model_curves.subset == subset_name].sort_values(
                "trees_or_rounds"
            )
            color = plt.get_cmap("inferno")(
                0.78 if subset_name == "train" else 0.42
            )
            ax.plot(
                curve.trees_or_rounds, curve[metric], marker="o",
                color=color, label=subset_name,
            )
        ax.set_title(f"{model_name}: {metric.replace('_', ' ')}")
        ax.set_xlabel(
            "Trees" if model_name == "Random Forest" else "Boosting rounds"
        )
        ax.set_ylabel(metric.replace("_", " "))
        ax.legend()
fig.tight_layout()
fig.savefig(OUT / "train_validation_curves.png", dpi=DPI)
plt.close(fig)

# Average feature importance across the four tuned outer-split models.
plot_importance = mean_importance.sort_values("importance")
fig, ax = plt.subplots(figsize=(9, max(5, 0.32 * len(plot_importance))))
ax.barh(
    plot_importance.feature, plot_importance.importance,
    color=plt.get_cmap("inferno")(0.72),
)
ax.set(title="Mean tuned-model feature importance", xlabel="Mean importance")
fig.tight_layout()
fig.savefig(OUT / "feature_importance.png", dpi=DPI)
plt.close(fig)

# Compare false negatives and false positives for all fit/split combinations.
confusion_table["label"] = (
    confusion_table.split + "\n" + confusion_table.model
    + "\n" + confusion_table.fit
)
positions = np.arange(len(confusion_table))
width = 0.38
fig, ax = plt.subplots(figsize=(12, 6))
ax.bar(
    positions - width / 2, confusion_table.FN, width,
    label="False negatives", color=plt.get_cmap("inferno")(0.82),
)
ax.bar(
    positions + width / 2, confusion_table.FP, width,
    label="False positives", color=plt.get_cmap("inferno")(0.38),
)
ax.set_xticks(positions, confusion_table.label, rotation=35, ha="right")
ax.set_ylabel("Count")
ax.set_title("False negatives compared with false positives")
ax.legend()
fig.tight_layout()
fig.savefig(OUT / "false_negatives_vs_false_positives.png", dpi=DPI)
plt.close(fig)

# Render one inferno confusion matrix per split/model/baseline-or-tuned fit.
fig, axes = plt.subplots(2, 4, figsize=(13, 7))
for ax, (_, row) in zip(axes.flat, confusion_table.iterrows()):
    matrix = np.array([[row.TN, row.FP], [row.FN, row.TP]])
    ax.imshow(matrix, cmap="inferno")
    for (i, j), count in np.ndenumerate(matrix):
        ax.text(j, i, str(count), ha="center", va="center", color="white")
    ax.set_xticks([0, 1], ["Pred 0", "Pred 1"])
    ax.set_yticks([0, 1], ["Actual 0", "Actual 1"])
    ax.set_title(f"{row.split}\n{row.model} · {row.fit}", fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "confusion_matrices.png", dpi=DPI)
plt.close(fig)

print("Lead test metrics:")
print(scores[[
    "pr_auc_average_precision", "balanced_accuracy", "split", "model", "fit"
]].to_string(index=False))
print("\nTuned-model PR-AUC winner by split:", per_split_winners)
print("Mean tuned test PR-AUC winner:", overall_winner)
print("Results saved to:", OUT / "results_summary.json")
