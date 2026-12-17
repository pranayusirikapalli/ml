"""Load, clean, audit and plot the diabetes assignment workbook.

Run from anywhere:
    python preprocess.py

The source workbook defaults to ../data/MLNN_assignment_data_2026A.xlsx
relative to this script. All generated files go into ./outputs/.
"""
from pathlib import Path
import re

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

ROOT = Path(__file__).resolve().parent
INPUT = ROOT.parent / "data" / "MLNN_assignment_data_2026A.xlsx"
OUT = ROOT / "outputs"
OUT.mkdir(parents=True, exist_ok=True)
DPI = 300
EXPECTED_RECOVERED = 722
EXPECTED_MARKERS = 157
OUTCOME_COL = "Outcome / Target"

MISSING_WORDS = {"", "?", "missing", "na", "n/a", "nan", "none", "null"}
NUMERIC_WITH_OPTIONAL_UNIT = re.compile(
    r"^([-+]?(?:\d+(?:[.,]\d*)?|[.,]\d+))\s*(?:mg/dL|mmHg|kg/m2)?$",
    flags=re.IGNORECASE,
)


def text_value(value):
    """Normalize quotes/whitespace for recognizing textual markers."""
    return str(value).strip().strip("\"'").strip()


def marker_kind(value, column):
    """Return the marker reason, or None when this is not a missing marker."""
    if pd.isna(value):
        return "blank"
    if not isinstance(value, str):
        return None
    text = text_value(value)
    if text.lower() in MISSING_WORDS:
        return "missing_token"
    # This source uses -999 as an explicit missing sentinel in blood pressure.
    if column == "Blood Pressure" and text == "-999":
        return "sentinel_-999"
    return None


def parse_numeric(value, column):
    """Parse a numeric cell, including decimal commas, quotes and units."""
    if marker_kind(value, column) is not None:
        return np.nan
    if isinstance(value, (int, float, np.integer, np.floating)):
        return float(value)

    text = text_value(value)
    if text.lower() == "zero":
        return 0.0
    normalized = text.replace(",", ".")
    match = NUMERIC_WITH_OPTIONAL_UNIT.fullmatch(normalized)
    if not match:
        raise ValueError(f"Cannot parse numeric value {value!r} in {column!r}")
    return float(match.group(1))


def parse_outcome(value):
    """Normalize numeric and text labels to the binary outcome 0/1."""
    if marker_kind(value, OUTCOME_COL) is not None:
        return np.nan
    text = text_value(value).lower()
    labels = {
        "positive": 1, "pos": 1, "yes": 1, "y": 1, "true": 1,
        "negative": 0, "neg": 0, "no": 0, "n": 0, "false": 0,
    }
    if text in labels:
        return labels[text]
    number = float(text.replace(",", "."))
    if number not in (0.0, 1.0):
        raise ValueError(f"Outcome must be 0/1 or a recognized label: {value!r}")
    return int(number)


def cleaned_row_key(row):
    """Build stable duplicate keys from cleaned values, before adding IDs."""
    return tuple("<MISSING>" if pd.isna(v) else float(v) for v in row)


# Row 1 is blank and row 2 contains the headers. Do not drop data rows.
raw = pd.read_excel(INPUT, sheet_name="Data", header=1, dtype=object)
raw.columns = [str(c).strip() for c in raw.columns]
if OUTCOME_COL not in raw.columns:
    raise ValueError(f"Expected outcome column {OUTCOME_COL!r}; saw {list(raw.columns)}")

clean = pd.DataFrame(index=raw.index)
recovered_by_column = {}
markers_by_column = {}

for column in raw.columns:
    source = raw[column]
    marker_flags = source.map(lambda value: marker_kind(value, column) is not None)
    markers_by_column[column] = int(marker_flags.sum())

    if column == OUTCOME_COL:
        parsed = source.map(parse_outcome)
    else:
        parsed = source.map(lambda value: parse_numeric(value, column))

    # Every successfully parsed string is a recovery, including text "0"/"1"
    # outcomes, words such as "Positive", and the string "zero" for insulin.
    recovered_by_column[column] = int(sum(
        isinstance(original, str) and not is_marker and not pd.isna(result)
        for original, is_marker, result in zip(source, marker_flags, parsed)
    ))
    clean[column] = parsed

clean[OUTCOME_COL] = clean[OUTCOME_COL].astype("Int64")

recovered_total = sum(recovered_by_column.values())
marker_total = sum(markers_by_column.values())
assert recovered_total == EXPECTED_RECOVERED, (
    f"Recovered-string check failed: expected {EXPECTED_RECOVERED}, got {recovered_total}"
)
assert marker_total == EXPECTED_MARKERS, (
    f"Marker check failed: expected {EXPECTED_MARKERS}, got {marker_total}"
)

# Explicit check for the decimal-comma BMI literal. The attached workbook has
# the period form, so accept that nonempty fallback too.
bmi_col = next(c for c in clean.columns if c.lower() == "bmi")
comma_literal = raw[bmi_col].map(text_value).eq("28,1 kg/m2")
period_literal = raw[bmi_col].map(text_value).eq("28.1 kg/m2")
assert comma_literal.any() or period_literal.any(), (
    "Expected literal '28,1 kg/m2' or '28.1 kg/m2' in the BMI column."
)
literal_rows = comma_literal | period_literal
assert (clean.loc[literal_rows, bmi_col] == 28.1).all()

# IDs describe the cleaned row, including the cleaned 0/1 outcome.
row_keys = pd.Series(
    [cleaned_row_key(row) for row in clean.itertuples(index=False, name=None)],
    dtype="object",
)
group_numbers, _ = pd.factorize(row_keys, sort=False)
clean.insert(0, "Group_ID", [f"G{number + 1:04d}" for number in group_numbers])

clean.to_csv(OUT / "cleaned_diabetes.csv", index=False, na_rep="")
fix_counts = pd.DataFrame({
    "Column": list(raw.columns),
    "Recovered_strings": [recovered_by_column[c] for c in raw.columns],
    "Markers_to_missing": [markers_by_column[c] for c in raw.columns],
})
fix_counts.loc[len(fix_counts)] = [
    "TOTAL", recovered_total, marker_total,
]
fix_counts.to_csv(OUT / "cleaning_counts.csv", index=False)

# All charts use Inferno and are saved at 300 dpi.
sns.set_theme(style="whitegrid")
features = [c for c in clean.columns if c not in {"Group_ID", OUTCOME_COL}]
plot_data = clean.copy()
plot_data["Outcome"] = plot_data[OUTCOME_COL].map({0: "0", 1: "1"})

counts = clean[OUTCOME_COL].value_counts().reindex([0, 1], fill_value=0)
proportions = counts / counts.sum()
fig, ax = plt.subplots(figsize=(6, 4))
colors = [plt.get_cmap("inferno")(x) for x in (0.32, 0.78)]
ax.bar(["0", "1"], proportions.values, color=colors)
ax.set(title="Class proportions", xlabel="Outcome", ylabel="Proportion")
ax.set_ylim(0, max(0.1, proportions.max() * 1.15))
for i, value in enumerate(proportions.values):
    ax.text(i, value, f"{value:.1%}", ha="center", va="bottom")
fig.tight_layout()
fig.savefig(OUT / "class_proportions.png", dpi=DPI)
plt.close(fig)

ncols = 3
nrows = int(np.ceil(len(features) / ncols))
fig, axes = plt.subplots(nrows, ncols, figsize=(14, 4 * nrows))
axes = np.asarray(axes).reshape(-1)
for ax, feature in zip(axes, features):
    sns.violinplot(
        data=plot_data, x="Outcome", y=feature, hue="Outcome",
        palette="inferno", legend=False, inner="quartile", cut=0, ax=ax,
    )
    ax.set_title(feature)
    ax.set_xlabel("Outcome")
for ax in axes[len(features):]:
    ax.remove()
fig.suptitle("Feature distributions by outcome", y=1.01)
fig.tight_layout()
fig.savefig(OUT / "feature_violins.png", dpi=DPI, bbox_inches="tight")
plt.close(fig)

correlation = clean.drop(columns="Group_ID").corr(
    method="spearman", numeric_only=True
)
fig, ax = plt.subplots(figsize=(10, 8))
sns.heatmap(
    correlation, cmap="inferno", vmin=-1, vmax=1, center=0,
    annot=True, fmt=".2f", square=True, ax=ax,
)
ax.set_title("Spearman correlation")
fig.tight_layout()
fig.savefig(OUT / "spearman_heatmap.png", dpi=DPI)
plt.close(fig)

insulin_col = next(c for c in clean.columns if "insulin" in c.lower())
xy = clean[[insulin_col, bmi_col]].dropna()
fig, ax = plt.subplots(figsize=(7, 5))
if len(xy) >= 4:
    density, x_edges, y_edges = np.histogram2d(
        xy[insulin_col], xy[bmi_col], bins=25
    )
    x_centers = (x_edges[:-1] + x_edges[1:]) / 2
    y_centers = (y_edges[:-1] + y_edges[1:]) / 2
    if density.max() > 0:
        ax.contourf(x_centers, y_centers, density.T, levels=8, cmap="inferno")
        ax.contour(
            x_centers, y_centers, density.T, levels=8,
            colors="white", linewidths=0.5, alpha=0.7,
        )
ax.set(title="BMI vs insulin density", xlabel=insulin_col, ylabel=bmi_col)
fig.tight_layout()
fig.savefig(OUT / "bmi_insulin_contour.png", dpi=DPI)
plt.close(fig)

print(f"Rows retained: {len(clean)}")
print(f"Unique cleaned groups: {clean.Group_ID.nunique()}")
print(f"Repeated rows beyond first copy: {len(clean) - clean.Group_ID.nunique()}")
print(f"String recoveries: {recovered_total}")
print(f"Markers converted to missing: {marker_total}")
print(f"Outputs written to: {OUT}")
