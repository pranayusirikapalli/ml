"""
run_experiment.py
==================
Two full outer experiments — an 80/20 group-aware stratified holdout and a
62/38 one — each with its own default fits, its own compact grid search
(RF + XGBoost, StratifiedGroupKFold(5)), its own four-model score table on
its own held-out test set, and its own confusion matrices / feature
importance / FN-vs-FP plot.

Inside each outer experiment, the train/validation learning curves come from
a *second*, inner group split carved only out of that experiment's outer
training rows (the outer test set is never touched by the curve diagnostic).
The curve models use the hyperparameters the grid search already chose for
that outer experiment, held fixed — the curve step only varies the number of
trees / boosting rounds, it never re-tunes anything, so neither the outer
test set nor the curve-validation rows can influence what the final tuned
model actually is.

Preprocessing gives every one of the five biological-zero columns (glucose,
blood_pressure, skin_thickness, insulin, bmi) its own missing-indicator flag,
deterministically — the indicator step is restricted to exactly those five
columns and always emits five columns, regardless of which rows happen to
land in a given fold.

Everything single-threaded (n_jobs=1 / nthread=1) so it behaves the same on
any machine. Run directly:  python run_experiment.py
    -> outputs/results_summary.json            (both experiments, deterministic)
    -> outputs/split_80_20/confusion_matrices.png
    -> outputs/split_80_20/train_validation_curves.png
    -> outputs/split_80_20/feature_importance.png
    -> outputs/split_80_20/fn_fp_tradeoff.png
    -> outputs/split_62_38/  (same four plots)
"""
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.impute import SimpleImputer, MissingIndicator
from sklearn.preprocessing import RobustScaler, FunctionTransformer
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (average_precision_score, balanced_accuracy_score, roc_auc_score,
                              f1_score, accuracy_score, recall_score, precision_score,
                              matthews_corrcoef, confusion_matrix, ConfusionMatrixDisplay)
from xgboost import XGBClassifier

from preprocess import load_and_clean, run_checks, FEATURE_COLS, BIO_ZERO_COLS, OUTPUT_DIR

SEED = 191
INNER_CURVE_TRAIN_SIZE = 0.75  # fraction of each outer-train kept for the curve fit, rest is curve-val

# compact grids — two full outer experiments each fit these twice (default + grid),
# so this is deliberately small enough to run on a laptop
RF_PARAM_GRID = {
    'clf__n_estimators': [200, 400],
    'clf__max_depth': [None, 8],
    'clf__min_samples_leaf': [1, 2],
}
XGB_PARAM_GRID = {
    'clf__n_estimators': [200, 400],
    'clf__max_depth': [3, 5],
    'clf__learning_rate': [0.05, 0.1],
}
RF_CURVE_STEPS = [25, 50, 100, 200, 300, 400]


# ---------------------------------------------------------------------------
# Group-aware stratified splitting
# ---------------------------------------------------------------------------
def stratified_group_holdout(X, y, groups, train_size, n_candidates, seed):
    """GroupShuffleSplit keeps every member of a group_id on one side of the
    split, but it knows nothing about y. We sample n_candidates splits and
    keep the one whose train/test positive rate is closest to the overall
    rate, i.e. a group-aware *stratified* split."""
    gss = GroupShuffleSplit(n_splits=n_candidates, train_size=train_size, random_state=seed)
    overall_rate = y.mean()
    best, best_gap = None, np.inf
    for tr_idx, te_idx in gss.split(X, y, groups):
        gap = abs(y[tr_idx].mean() - overall_rate) + abs(y[te_idx].mean() - overall_rate)
        if gap < best_gap:
            best_gap, best = gap, (tr_idx, te_idx)
    return best


# ---------------------------------------------------------------------------
# Preprocessing: biological zeros -> missing -> one flag per bio-zero column -> fill -> scale
# ---------------------------------------------------------------------------
def zeros_to_missing(frame, zero_cols):
    frame = frame.copy()
    frame[zero_cols] = frame[zero_cols].replace(0, np.nan)
    return frame


def select_columns(frame, cols):
    return frame[cols]


def build_preprocessor():
    zero_to_nan = FunctionTransformer(zeros_to_missing, kw_args={'zero_cols': BIO_ZERO_COLS},
                                       validate=False)
    # restricted to BIO_ZERO_COLS and features='all', so this always emits exactly
    # five indicator columns, in BIO_ZERO_COLS order, whatever a given fold's
    # missingness pattern happens to look like
    indicator_branch = Pipeline([
        ('select_bio_cols', FunctionTransformer(select_columns, kw_args={'cols': BIO_ZERO_COLS},
                                                 validate=False)),
        ('indicator', MissingIndicator(features='all')),
    ])
    impute_branch = Pipeline([
        ('impute', SimpleImputer(strategy='median')),
    ])
    return Pipeline([
        ('zero_to_nan', zero_to_nan),
        ('features', FeatureUnion([
            ('indicators', indicator_branch),
            ('imputed', impute_branch),
        ])),
        ('scale', RobustScaler()),
    ])


def feature_names_with_indicators():
    # FeatureUnion order is [indicators, imputed], so the indicator flags
    # (one per biological-zero column, always) come first, then the imputed
    # features in FEATURE_COLS order
    return [f"{c}_missing" for c in BIO_ZERO_COLS] + FEATURE_COLS


# ---------------------------------------------------------------------------
# Scoring helpers
# ---------------------------------------------------------------------------
def score_row(name, pipe, X_te, y_te):
    proba = pipe.predict_proba(X_te)[:, 1]
    pred = pipe.predict(X_te)
    tn, fp, fn, tp = confusion_matrix(y_te, pred).ravel()
    return {
        'model': name,
        'pr_auc': average_precision_score(y_te, proba),
        'balanced_accuracy': balanced_accuracy_score(y_te, pred),
        'roc_auc': roc_auc_score(y_te, proba),
        'f1': f1_score(y_te, pred),
        'accuracy': accuracy_score(y_te, pred),
        'recall': recall_score(y_te, pred),
        'specificity': tn / (tn + fp),
        'precision': precision_score(y_te, pred, zero_division=0),
        'mcc': matthews_corrcoef(y_te, pred),
        'fn': int(fn), 'fp': int(fp), 'tn': int(tn), 'tp': int(tp),
    }


def cv_means_at_best(search):
    """Pull the cross-validated mean PR AUC / balanced accuracy for the
    chosen hyperparameters straight out of cv_results_ (indexed with
    best_index_), rather than recomputing anything or relying on
    best_score_ (which only reflects the refit metric)."""
    i = search.best_index_
    return {
        'cv_mean_pr_auc': search.cv_results_['mean_test_pr_auc'][i],
        'cv_mean_balanced_accuracy': search.cv_results_['mean_test_balanced_accuracy'][i],
    }


def round_floats(obj, ndigits=6):
    """Walk a nested dict/list and round every float, so results_summary.json
    is byte-identical across reruns on different machines."""
    if isinstance(obj, dict):
        return {k: round_floats(v, ndigits) for k, v in obj.items()}
    if isinstance(obj, list):
        return [round_floats(v, ndigits) for v in obj]
    if isinstance(obj, (float, np.floating)):
        return round(float(obj), ndigits)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    return obj


# ---------------------------------------------------------------------------
# One full outer experiment (one holdout ratio, start to finish)
# ---------------------------------------------------------------------------
def run_outer_experiment(X, y, groups, outer_train_size, label, seed, plot_dir):
    plot_dir.mkdir(parents=True, exist_ok=True)
    cmap = plt.get_cmap('inferno')

    # --- outer holdout: the only split whose test rows are used for final scoring ---
    train_idx, test_idx = stratified_group_holdout(X, y, groups, train_size=outer_train_size,
                                                     n_candidates=300, seed=seed)
    assert set(groups[train_idx]).isdisjoint(groups[test_idx])

    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]
    groups_train = groups[train_idx]

    # --- default fits, on the full outer-train ---
    rf_pipe = Pipeline([('prep', build_preprocessor()),
                         ('clf', RandomForestClassifier(random_state=seed, n_jobs=1))])
    xgb_pipe = Pipeline([('prep', build_preprocessor()),
                          ('clf', XGBClassifier(random_state=seed, n_jobs=1, nthread=1,
                                                 eval_metric='logloss'))])

    rf_default = rf_pipe.fit(X_train, y_train)
    xgb_default = xgb_pipe.fit(X_train, y_train)
    xgb_default_rounds = xgb_default.named_steps['clf'].get_booster().num_boosted_rounds()

    # --- grid search, tuned on the full outer-train via StratifiedGroupKFold ---
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    scoring = {'pr_auc': 'average_precision', 'balanced_accuracy': 'balanced_accuracy'}

    rf_search = GridSearchCV(rf_pipe, RF_PARAM_GRID, scoring=scoring, refit='pr_auc', cv=cv, n_jobs=1)
    rf_search.fit(X_train, y_train, groups=groups_train)

    xgb_search = GridSearchCV(xgb_pipe, XGB_PARAM_GRID, scoring=scoring, refit='pr_auc', cv=cv, n_jobs=1)
    xgb_search.fit(X_train, y_train, groups=groups_train)

    # --- score all four models on the outer test set (touched nowhere else) ---
    models = {
        'RF default': rf_default, 'RF tuned': rf_search.best_estimator_,
        'XGB default': xgb_default, 'XGB tuned': xgb_search.best_estimator_,
    }
    score_table = pd.DataFrame([score_row(name, p, X_test, y_test) for name, p in models.items()])
    winner = score_table.loc[score_table['pr_auc'].idxmax(), 'model']

    print(f"\n=== {label} (outer train={len(train_idx)}, outer test={len(test_idx)}) ===")
    print(score_table[['model', 'pr_auc', 'balanced_accuracy']].to_string(index=False))
    print(score_table.to_string(index=False))
    print(f"wins on PR AUC: {winner}")

    # --- confusion matrices, on the outer test set ---
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    for ax, (name, pipe) in zip(axes, models.items()):
        ConfusionMatrixDisplay.from_estimator(pipe, X_test, y_test, ax=ax, cmap='inferno', colorbar=False)
        ax.set_title(name)
    fig.tight_layout()
    fig.savefig(plot_dir / 'confusion_matrices.png', dpi=300)
    plt.close(fig)

    # --- inner split for the learning curves: carved only from outer-train,
    #     the outer test set and this inner split never interact ---
    curve_train_idx, curve_val_idx = stratified_group_holdout(
        X_train, y_train, groups_train, train_size=INNER_CURVE_TRAIN_SIZE, n_candidates=300, seed=seed)
    assert set(groups_train[curve_train_idx]).isdisjoint(groups_train[curve_val_idx])

    X_curve_train = X_train.iloc[curve_train_idx]
    X_curve_val = X_train.iloc[curve_val_idx]
    y_curve_train = y_train[curve_train_idx]
    y_curve_val = y_train[curve_val_idx]

    curve_prep = build_preprocessor()
    Xc_tr = curve_prep.fit_transform(X_curve_train)
    Xc_val = curve_prep.transform(X_curve_val)

    # fixed hyperparameters from the grid search above — curves only vary
    # n_estimators / boosting rounds, nothing is re-tuned here
    rf_fixed_params = {k.replace('clf__', ''): v for k, v in rf_search.best_params_.items()
                        if k != 'clf__n_estimators'}
    rf_tr_scores, rf_val_scores = [], []
    rf_curve_model = RandomForestClassifier(warm_start=True, n_estimators=0, random_state=seed,
                                             n_jobs=1, **rf_fixed_params)
    for n in RF_CURVE_STEPS:
        rf_curve_model.n_estimators = n
        rf_curve_model.fit(Xc_tr, y_curve_train)
        rf_tr_scores.append(average_precision_score(y_curve_train, rf_curve_model.predict_proba(Xc_tr)[:, 1]))
        rf_val_scores.append(average_precision_score(y_curve_val, rf_curve_model.predict_proba(Xc_val)[:, 1]))

    xgb_fixed_params = {k.replace('clf__', ''): v for k, v in xgb_search.best_params_.items()}
    xgb_curve_model = XGBClassifier(random_state=seed, n_jobs=1, nthread=1, eval_metric='aucpr',
                                     **xgb_fixed_params)
    xgb_curve_model.fit(Xc_tr, y_curve_train,
                         eval_set=[(Xc_tr, y_curve_train), (Xc_val, y_curve_val)], verbose=False)
    xgb_evals = xgb_curve_model.evals_result()
    xgb_curve_rounds = xgb_curve_model.get_booster().num_boosted_rounds()

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(RF_CURVE_STEPS, rf_tr_scores, marker='o', color=cmap(0.3), label='train')
    axes[0].plot(RF_CURVE_STEPS, rf_val_scores, marker='o', color=cmap(0.75), label='validation')
    axes[0].set_xlabel('n_estimators (trees)'); axes[0].set_ylabel('PR AUC')
    axes[0].set_title('Random Forest (fixed params)'); axes[0].legend()

    rounds = range(1, len(xgb_evals['validation_0']['aucpr']) + 1)
    axes[1].plot(rounds, xgb_evals['validation_0']['aucpr'], color=cmap(0.3), label='train')
    axes[1].plot(rounds, xgb_evals['validation_1']['aucpr'], color=cmap(0.75), label='validation')
    axes[1].set_xlabel('boosting round'); axes[1].set_ylabel('PR AUC')
    axes[1].set_title('XGBoost (fixed params)'); axes[1].legend()
    fig.suptitle(f'{label} — curves from an inner split of the outer-train rows only')
    fig.tight_layout()
    fig.savefig(plot_dir / 'train_validation_curves.png', dpi=300)
    plt.close(fig)

    # --- feature importance, from the tuned models (fit on the full outer-train) ---
    feature_names = feature_names_with_indicators()
    rf_imp = pd.Series(rf_search.best_estimator_.named_steps['clf'].feature_importances_, index=feature_names)
    xgb_imp = pd.Series(xgb_search.best_estimator_.named_steps['clf'].feature_importances_, index=feature_names)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    rf_imp.sort_values().plot.barh(ax=axes[0], color=cmap(0.5))
    axes[0].set_title('Random Forest — feature importance')
    xgb_imp.sort_values().plot.barh(ax=axes[1], color=cmap(0.5))
    axes[1].set_title('XGBoost — feature importance')
    fig.tight_layout()
    fig.savefig(plot_dir / 'feature_importance.png', dpi=300)
    plt.close(fig)

    # --- false negatives vs false positives, on the outer test set ---
    fig, ax = plt.subplots(figsize=(5.5, 5))
    for i, (name, pipe) in enumerate(models.items()):
        pred = pipe.predict(X_test)
        tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
        ax.scatter(fp, fn, s=120, color=cmap(0.2 + 0.2 * i), label=name)
        ax.annotate(name, (fp, fn), textcoords='offset points', xytext=(6, 6))
    ax.set_xlabel('False positives (false alarms)')
    ax.set_ylabel('False negatives (missed positives)')
    ax.set_title(f'{label} — clinical error trade-off')
    fig.tight_layout()
    fig.savefig(plot_dir / 'fn_fp_tradeoff.png', dpi=300)
    plt.close(fig)

    return {
        'outer_train_size': outer_train_size,
        'n_outer_train': len(train_idx),
        'n_outer_test': len(test_idx),
        'inner_curve_split': {
            'train_size': INNER_CURVE_TRAIN_SIZE,
            'n_curve_train': len(curve_train_idx),
            'n_curve_val': len(curve_val_idx),
        },
        'cv': {'n_splits': 5, 'splitter': 'StratifiedGroupKFold'},
        'best_params': {
            'random_forest': rf_search.best_params_,
            'xgboost': xgb_search.best_params_,
        },
        'cv_mean_scores_at_best': {
            'random_forest': cv_means_at_best(rf_search),
            'xgboost': cv_means_at_best(xgb_search),
        },
        'xgb_default_fitted_rounds': xgb_default_rounds,
        'xgb_curve_model_fitted_rounds': xgb_curve_rounds,
        'holdout_scores': score_table.set_index('model').to_dict(orient='index'),
        'winner_pr_auc': winner,
    }


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    raw, clean, fix_summary = load_and_clean()
    run_checks(clean, fix_summary)  # same 776/768/722/157 checks as preprocess.py

    df = clean.dropna(subset=['outcome']).reset_index(drop=True)
    X = df[FEATURE_COLS].copy()
    y = df['outcome'].astype(int).to_numpy()
    groups = df['group_id'].to_numpy()

    experiments = {
        'split_80_20': run_outer_experiment(X, y, groups, outer_train_size=0.80,
                                             label='80/20', seed=SEED,
                                             plot_dir=OUTPUT_DIR / 'split_80_20'),
        'split_62_38': run_outer_experiment(X, y, groups, outer_train_size=0.62,
                                             label='62/38', seed=SEED,
                                             plot_dir=OUTPUT_DIR / 'split_62_38'),
    }

    overall_best = None
    for split_name, result in experiments.items():
        for model_name, scores in result['holdout_scores'].items():
            if overall_best is None or scores['pr_auc'] > overall_best[2]:
                overall_best = (split_name, model_name, scores['pr_auc'])

    summary = {
        'seed': SEED,
        'experiments': experiments,
        'overall_winner_pr_auc': {'split': overall_best[0], 'model': overall_best[1],
                                   'pr_auc': overall_best[2]},
    }
    summary = round_floats(summary)
    with open(OUTPUT_DIR / 'results_summary.json', 'w') as f:
        json.dump(summary, f, indent=2, sort_keys=True)
        f.write('\n')
    print(f"\nwrote {OUTPUT_DIR / 'results_summary.json'}")


if __name__ == '__main__':
    main()