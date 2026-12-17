# MLNN diabetes workbook — cleaning + modelling

## Layout

```
data/
  MLNN_assignment_data_2026A.xlsx   (not included here — put the workbook next to this folder)
code/
  preprocess.py        loading, cleaning, EDA plots
  run_experiment.py     two full outer experiments: splits, tuning, scoring (imports preprocess.py)
  requirements.txt
  README.md
  outputs/              created on first run
```

`run_experiment.py` imports `load_and_clean()` and the column lists straight
from `preprocess.py`, so the cleaning rules only live in one place.

## Install

```
pip install -r requirements.txt
```

Tested against pandas 3.0, numpy 2.5, scikit-learn 1.9 and xgboost 3.4; the
version floors in `requirements.txt` are the oldest versions the code is
expected to run on (`StratifiedGroupKFold` needs scikit-learn >= 1.1,
`MissingIndicator` is older than that so it's not the binding constraint).

## Run

```
cd code
python preprocess.py       # -> outputs/diabetes_clean.csv, outputs/fix_summary.csv, 4 EDA pngs
python run_experiment.py   # -> outputs/results_summary.json + two plot folders
```

`run_experiment.py` re-runs the same cleaning (via `preprocess.load_and_clean`)
rather than reading the csv, so there's only one source of truth for what
"clean" means. Both outer experiments use a compact grid (2×2×2 = 8
candidates per model) so the whole thing is sized for a laptop; expect a few
minutes single-threaded, not tens of minutes.

## What gets checked, and against what

`preprocess.run_checks()` (called by both scripts) asserts:

- 776 rows survive, falling into 768 distinct `group_id`s (8 repeated pairs)
- 722 cells were recovered from text (quotes/units/comma-decimals/the word
  "zero") into a valid number
- 157 cells end up missing in the cleaned output — explicit placeholders
  (`?`, `missing`), the `-999` sentinel recorded in `blood_pressure`, and
  cells that were already blank in the workbook, all added together
- `pregnancies == 0` stays a valid reading (it's not in the biological-zero
  list); `28.1 kg/m2` parses to `28.1`

If any of these drift (e.g. after editing the raw file), the script raises
instead of silently producing different numbers.

## Two full outer experiments, not one holdout plus a side diagnostic

Earlier versions of this script used the 62/38 split only to draw the
train/validation curves, with the 80/20 split carrying all the real scoring.
That's gone: **80/20 and 62/38 are now each a complete, independent
experiment** — own outer holdout, own default fits, own grid search, own
four-model score table, own confusion matrices, own feature importance, own
FN/FP plot. `run_outer_experiment()` runs the whole thing once per split and
returns a dict; `main()` calls it twice and writes both results into one
`results_summary.json`.

```
outputs/
  split_80_20/
    confusion_matrices.png
    train_validation_curves.png
    feature_importance.png
    fn_fp_tradeoff.png
  split_62_38/
    (same four plots)
  results_summary.json   (both experiments, plus which split+model combo
                           won on PR AUC overall)
```

### Where the learning curves come from, and why they can't leak

Inside each outer experiment, after the outer holdout and the grid search are
both done, a **second, inner** group-aware stratified split (`train_size=0.75`,
same `stratified_group_holdout` helper) is carved *only out of that
experiment's outer-train rows* — the outer test set is never involved. The
curve models are fit fresh on the inner curve-train portion using the
hyperparameters the grid search already chose for that outer experiment,
held fixed; the curve step only sweeps `n_estimators` (Random Forest, via
`warm_start`) or boosting rounds (XGBoost, via `eval_set`/`evals_result()`).
Nothing is re-tuned at this stage. That keeps three things fully separate:

- the outer test set (only ever used for the final four-model score table)
- the inner curve-validation rows (only ever used to draw the curves)
- the tuned model's own fit, which uses the *whole* outer-train, including
  whichever rows later get carved into curve-train/curve-val for the
  diagnostic plot — that's fine, since the curve fit is a separate object,
  not the one being scored

### Missing-value flags

Preprocessing (biological zeros → `NaN` → missing-indicator flags → median
fill → `RobustScaler`) is one `Pipeline`, refit inside every CV fold. The
indicator step is restricted to exactly the five biological-zero columns
(`glucose`, `blood_pressure`, `skin_thickness`, `insulin`, `bmi`) via a column
selector in front of `MissingIndicator(features='all')`, so it always emits
five flags, one per column, in the same order — regardless of which rows
happen to be missing in a given fold. (An earlier version used
`MissingIndicator(features='missing-only')` directly on all 8 features,
which could also flag non-biological columns and could drop a flag entirely
if a fold happened to have no missingness in some column; this version
doesn't have either problem.)

## Modelling notes

- Holdouts (`stratified_group_holdout`) use `GroupShuffleSplit` candidates,
  seed 191, picking whichever candidate's train/test positive rate is
  closest to the overall rate — a workaround for scikit-learn not shipping a
  stratified *and* group-aware shuffle split. The same helper builds the
  outer 80/20 and 62/38 splits and the inner curve split.
- Tuning uses `StratifiedGroupKFold(n_splits=5)`, groups passed explicitly
  to `.fit()`. Everything is single-threaded (`n_jobs=1` on the forest and
  both searches, `n_jobs=1, nthread=1` on both XGBoost models).
- `results_summary.json` is written with `sort_keys=True` and every float
  rounded to 6 d.p., so two runs produce a byte-identical file.
- The XGBoost round counts in the JSON (`xgb_default_fitted_rounds`,
  `xgb_curve_model_fitted_rounds`) come from the fitted booster
  (`get_booster().num_boosted_rounds()`), not from the constructor's
  `n_estimators` — they'd only disagree if early stopping were in play, but
  reading them off the actual booster avoids ever trusting a stale config
  value.
- The leading two metrics in `cv_mean_scores_at_best` are pulled straight
  out of `GridSearchCV.cv_results_['mean_test_<metric>'][best_index_]` for
  both `pr_auc` and `balanced_accuracy` — not `best_score_`, which only
  reflects whichever metric was set as `refit`.
- The grid is intentionally compact (`RF_PARAM_GRID` / `XGB_PARAM_GRID` at
  the top of `run_experiment.py`) — two full outer experiments each fitting
  default + grid-searched RF and XGBoost adds up fast, and this is sized to
  stay laptop-friendly. Widen it there if you want a more thorough search
  and have the time to spare.