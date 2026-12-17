# Diabetes cleaning and group-aware model experiment

## Files

- `preprocess.py` reads the assignment workbook, cleans the Data sheet, creates stable group IDs from cleaned rows, writes cleaning counts, and creates the four requested plots.
- `run_experiment.py` runs group-aware holdouts, group-aware five-fold tuning, baseline fits, scoring, and model diagnostic plots.
- `requirements.txt` lists the Python packages.

## Expected layout

Place the workbook at `../data/MLNN_assignment_data_2026A.xlsx` relative to this project directory. Both scripts write generated files to `./outputs/`.

## Install and run

```bash
python -m pip install -r requirements.txt
python preprocess.py
python run_experiment.py
```

Run preprocessing first. It writes `outputs/cleaned_diabetes.csv`, `outputs/cleaning_counts.csv`, and PNG plots at 300 dpi. It checks for 722 recovered string values, 157 markers converted to missing, and verifies that `28.1 kg/m2` becomes numeric 28.1.

The experiment writes the full score table, confusion matrices, selected parameters, curve scores, and false-positive/false-negative rows into `outputs/results_summary.json` and companion CSV/PNG files. The JSON is sorted, has no timestamp, and disallows non-finite values. It reports the tuned-model PR-AUC winner for each holdout and the winner by mean tuned test PR-AUC across both holdouts.

Group IDs are used for GroupShuffleSplit candidates for the 80/20 and approximately 62/38 outer holdouts and the inner validation split. Candidates are ranked first by row-count fit, then by class balance. Five-fold grid search uses StratifiedGroupKFold and receives the group IDs. IDs are never included in model features. The 62/38 ratio is approximate because each split holds out whole groups.

Biological zeros in glucose, blood pressure, skin thickness, insulin, and BMI become missing values. sklearn's MissingIndicator creates binary flags before median imputation; robust scaling and imputation are fitted inside each model pipeline. Random Forest and XGBoost use one job; XGBoost also uses one thread.
