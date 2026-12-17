"""
preprocess.py
=============
Loads the raw "Data" sheet of MLNN_assignment_data_2026A.xlsx, cleans every
column up to a proper numeric dtype, tags repeated rows with a shared
group_id (nothing is dropped), and produces the four EDA plots.

Run directly:  python preprocess.py
    -> outputs/diabetes_clean.csv   (all 776 rows, numeric, + group_id/group_size)
    -> outputs/fix_summary.csv      (per-column recovered-string / marker counts)
    -> outputs/*.png                (EDA plots, 300 dpi, inferno colormap)

Imported by run_experiment.py for load_and_clean() + the shared column lists,
so the two scripts always agree on what "clean" means.
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
HERE = Path(__file__).resolve().parent
DATA_PATH = HERE / '..' / 'data' / 'MLNN_assignment_data_2026A.xlsx'
OUTPUT_DIR = HERE / 'outputs'

# ---------------------------------------------------------------------------
# Column names and cleaning rules
# ---------------------------------------------------------------------------
CLEAN_NAMES = {
    'Pregnancies ': 'pregnancies',
    'glucose_level (mg/dL)': 'glucose',
    'Blood Pressure': 'blood_pressure',
    'SKIN_THICKNESS': 'skin_thickness',
    'Insulin (mu U/ml)': 'insulin',
    'BMI': 'bmi',
    'Diabetes_Pedigree_Func': 'diabetes_pedigree',
    ' Age ': 'age',
    'Outcome / Target': 'outcome',
}
FEATURE_COLS = ['pregnancies', 'glucose', 'blood_pressure', 'skin_thickness',
                'insulin', 'bmi', 'diabetes_pedigree', 'age']
BIO_ZERO_COLS = ['glucose', 'blood_pressure', 'skin_thickness', 'insulin', 'bmi']  # can't be 0 biologically

# literal placeholder tokens (case-insensitive, after stripping whitespace/quotes)
PLACEHOLDERS = {'?', 'missing', '', 'na', 'n/a', 'none', 'null'}
# trailing unit suffixes to strip before parsing
UNIT_PATTERN = re.compile(r'(?i)\s*(mg/dl|mmhg|kg/m2)\s*$')
# known out-of-range codes used in this file as an explicit missing-data sentinel
# (blood_pressure has 9 rows recorded as the text "-999"; nothing else in the
# sheet carries one). Add more {column: {values}} entries here if another
# sentinel code turns up.
SENTINEL_VALUES = {'blood_pressure': {-999.0}}

POSITIVE_TOKENS = {'1', 'yes', 'positive', 'pos', 'true'}
NEGATIVE_TOKENS = {'0', 'no', 'negative', 'neg', 'false'}


def _classify_numeric_cell(x, column):
    """Clean one cell of a numeric feature column.

    Returns (value, kind) where kind is one of:
      'clean'      - already a native int/float, nothing to do
      'recovered'  - was text (quotes/units/commas/the word "zero") and is
                     now a valid number
      'marker'     - an explicit placeholder token or a known missing-data
                     sentinel; value becomes NaN
      'missing'    - the cell was already blank/NaN in the workbook
    """
    if pd.isna(x):
        return np.nan, 'missing'
    if not isinstance(x, str):
        return float(x), 'clean'

    s0 = x.strip()
    if s0.lower() in PLACEHOLDERS:
        return np.nan, 'marker'

    s = s0.strip('"').strip("'").strip()
    if s.lower() == 'zero':
        s = '0'
    s = UNIT_PATTERN.sub('', s).strip()
    s = s.replace(',', '.')
    try:
        val = float(s)
    except ValueError:
        return np.nan, 'marker'

    if val in SENTINEL_VALUES.get(column, set()):
        return np.nan, 'marker'
    return val, 'recovered'


def _classify_outcome_cell(x):
    """Same four-way classification, but mapping text to 0/1 instead of a
    general-purpose number."""
    if pd.isna(x):
        return np.nan, 'missing'
    if not isinstance(x, str):
        return float(x), 'clean'

    s0 = x.strip()
    s = s0.strip('"').strip().lower()
    if s in POSITIVE_TOKENS:
        return 1.0, 'recovered'
    if s in NEGATIVE_TOKENS:
        return 0.0, 'recovered'
    return np.nan, 'marker'


def load_and_clean(data_path=DATA_PATH):
    """Load the Data sheet and return (raw, clean, fix_summary).

    `clean` keeps every one of the 776 rows (nothing is dropped), with every
    feature numeric, `outcome` as 0/1, and two extra columns:
      - group_id:   shared by rows that are identical across every cleaned
                    column (776 rows fall into 768 distinct groups here)
      - group_size: how many rows share that group_id, so repeats are a
                    one-line filter (`clean.query('group_size > 1')`)

    `fix_summary` has one row per column with n_str (how many raw cells were
    text), n_recovered (text cells successfully parsed to a number) and
    n_marker (cells - of any original type - that end up missing: explicit
    placeholders, the blood_pressure sentinel, and already-blank cells).
    """
    raw = pd.read_excel(data_path, sheet_name='Data', header=1).rename(columns=CLEAN_NAMES)

    clean = pd.DataFrame(index=raw.index)
    fix_rows = []

    for col in FEATURE_COLS:
        results = [_classify_numeric_cell(x, col) for x in raw[col]]
        values, kinds = zip(*results)
        clean[col] = values
        kinds = np.asarray(kinds)
        was_str = raw[col].map(lambda x: isinstance(x, str)).to_numpy()
        fix_rows.append({
            'column': col,
            'n_str': int(was_str.sum()),
            'n_recovered': int((kinds == 'recovered').sum()),
            'n_marker': int((kinds == 'marker').sum()) + int((kinds == 'missing').sum()),
        })

    results = [_classify_outcome_cell(x) for x in raw['outcome']]
    values, kinds = zip(*results)
    clean['outcome'] = pd.Series(values, index=raw.index).astype('Int64')
    kinds = np.asarray(kinds)
    was_str = raw['outcome'].map(lambda x: isinstance(x, str)).to_numpy()
    fix_rows.append({
        'column': 'outcome',
        'n_str': int(was_str.sum()),
        'n_recovered': int((kinds == 'recovered').sum()),
        'n_marker': int((kinds == 'marker').sum()) + int((kinds == 'missing').sum()),
    })

    clean.insert(0, 'row_id', raw.index)

    group_cols = FEATURE_COLS + ['outcome']
    clean['group_id'] = clean.groupby(group_cols, dropna=False).ngroup()
    clean['group_size'] = clean.groupby('group_id')['group_id'].transform('size')

    fix_summary = (pd.DataFrame(fix_rows)
                   .sort_values('n_recovered', ascending=False)
                   .reset_index(drop=True))

    return raw, clean, fix_summary


def run_checks(clean, fix_summary):
    """Print the sanity checks asked for; raises if any of them fail."""
    n_recovered = int(fix_summary['n_recovered'].sum())
    n_marker = int(fix_summary['n_marker'].sum())
    n_rows = len(clean)
    n_groups = clean['group_id'].nunique()

    print(f"rows: {n_rows} (expect 776)")
    print(f"distinct groups: {n_groups} (expect 768)")
    print(f"recovered strings: {n_recovered} (expect 722)")
    print(f"markers (= total missing in clean output): {n_marker} (expect 157)")
    assert int(clean[FEATURE_COLS + ['outcome']].isna().sum().sum()) == n_marker

    n_zero_pregnancies = int((clean['pregnancies'] == 0).sum())
    print(f"pregnancies == 0, kept as a valid reading: {n_zero_pregnancies} rows")
    assert n_zero_pregnancies > 0

    val, kind = _classify_numeric_cell('28.1 kg/m2', 'bmi')
    print(f"'28.1 kg/m2' -> {val} ({kind})")
    assert val == 28.1

    assert n_rows == 776
    assert n_groups == 768
    assert n_recovered == 722
    assert n_marker == 157
    print("all checks passed")


# ---------------------------------------------------------------------------
# EDA plots (inferno colormap throughout)
# ---------------------------------------------------------------------------
def make_plots(clean, output_dir=OUTPUT_DIR):
    output_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams['figure.facecolor'] = 'white'
    cmap = plt.get_cmap('inferno')

    # 1. class proportions
    counts = clean['outcome'].value_counts(normalize=True).sort_index()
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.bar(['Negative (0)', 'Positive (1)'], counts.values,
           color=cmap(np.linspace(0.25, 0.75, len(counts))))
    ax.set_ylabel('Proportion of rows')
    ax.set_title('Class proportions — Outcome')
    for i, v in enumerate(counts.values):
        ax.text(i, v + 0.01, f"{v:.1%}", ha='center')
    fig.tight_layout()
    fig.savefig(output_dir / 'class_proportions.png', dpi=300)
    plt.close(fig)

    # 2. violins per feature split by outcome
    plot_df = clean.dropna(subset=['outcome']).copy()
    plot_df['outcome_label'] = plot_df['outcome'].map({0: 'Negative', 1: 'Positive'})
    order = ['Negative', 'Positive']
    palette = {'Negative': cmap(0.35), 'Positive': cmap(0.75)}

    ncols = 4
    nrows = int(np.ceil(len(FEATURE_COLS) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 3.6 * nrows))
    axes = axes.flatten()
    for i, col in enumerate(FEATURE_COLS):
        sns.violinplot(data=plot_df, x='outcome_label', y=col, ax=axes[i], order=order,
                        hue='outcome_label', hue_order=order, palette=palette,
                        legend=False, cut=0)
        axes[i].set_title(col)
        axes[i].set_xlabel('')
    for j in range(len(FEATURE_COLS), len(axes)):
        fig.delaxes(axes[j])
    fig.suptitle('Feature distributions split by Outcome')
    fig.tight_layout()
    fig.savefig(output_dir / 'violins_by_outcome.png', dpi=300)
    plt.close(fig)

    # 3. spearman heatmap
    corr = clean[FEATURE_COLS + ['outcome']].corr(method='spearman')
    fig, ax = plt.subplots(figsize=(8, 7))
    sns.heatmap(corr, annot=True, fmt='.2f', cmap='inferno', square=True, ax=ax,
                cbar_kws={'label': 'Spearman rho'})
    ax.set_title('Spearman correlation')
    fig.tight_layout()
    fig.savefig(output_dir / 'spearman_heatmap.png', dpi=300)
    plt.close(fig)

    # 4. bmi vs insulin density contour
    pair = clean[['bmi', 'insulin']].dropna()
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.kdeplot(data=pair, x='bmi', y='insulin', fill=True, cmap='inferno',
                thresh=0.02, levels=12, ax=ax)
    ax.scatter(pair['bmi'], pair['insulin'], s=6, color='white', alpha=0.3)
    ax.set_title('BMI vs Insulin — density contour')
    fig.tight_layout()
    fig.savefig(output_dir / 'bmi_insulin_contour.png', dpi=300)
    plt.close(fig)


if __name__ == '__main__':
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    raw, clean, fix_summary = load_and_clean()
    run_checks(clean, fix_summary)

    clean.to_csv(OUTPUT_DIR / 'diabetes_clean.csv', index=False)
    fix_summary.to_csv(OUTPUT_DIR / 'fix_summary.csv', index=False)
    print(f"wrote {OUTPUT_DIR / 'diabetes_clean.csv'} and {OUTPUT_DIR / 'fix_summary.csv'}")

    make_plots(clean)
    print(f"wrote EDA plots to {OUTPUT_DIR}")
