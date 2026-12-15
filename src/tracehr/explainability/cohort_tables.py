# src/tracehr/explainability/cohort_tables.py
"""Cohort summaries of the explanations of pipelines 03 and 06: the tables (CSV) and figures
(PNG + SVG) of <output_dir>/explainability/, computed from the rows of
token_attributions.parquet (one row per explained prediction x target x window position).
Every number pools at least MIN_PATIENTS distinct patients (the 5-patient rule,
finetune_plots), and every figure is drawn from its table alone, so it can be redrawn from the
CSV without a model:

  code_contributions        Integrated Gradients by code: importance (mean |contribution|) and
                            direction (mean contribution), patient-bootstrap intervals
  time_before_prediction    the share of each prediction's |IG| per window before it
  time_attribution_by_window  the same for the Time2Vec time attribution (with Time2Vec only)
  code_occlusion            occlusion by code: every copy of the code dropped (sex and static
                            tokens one at a time)
  window_occlusion          occlusion by window: every code event of the window dropped
  attention_by_code         the readout attention on each code, per layer, against uniform
  attention_by_time         the readout attention on the front block and per window, per layer
  checks.json, faithfulness.csv  the faithfulness checks (summarise_checks)
  explainability.json       the settings and counts of the run

Pipeline 06 writes one set per run (multiclass: one per explained class, _class{k}; classes are
never pooled); pipeline 03 one set per target kind and per-target tables (generation_explain).
Sex and static rows are hidden together under the 5-patient rule (see _reportable_codes).
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..finetuning.finetune_plots import FIG_WIDTH, HIDDEN, MIN_PATIENTS, STYLE, hidden_groups, save_figure
from ..generation.model_io import json_safe

# Windows before the prediction, in DAYS
TIME_BIN_EDGES = (0, 30, 91, 365, 730, 1826, np.inf)
TIME_BIN_LABELS = ("< 1 month", "1–3 months", "3–12 months", "1–2 years", "2–5 years", "≥ 5 years")
FRONT_BLOCK = "front block"   # the SOS/CON, sex and static positions in the attention tables
N_BOOTSTRAP = 1000            # patient resamples per interval
SEED = 2000                   # the random sample of explained predictions and the bootstrap
_BOOTSTRAP_CHUNK = 100        # resamples drawn at once: memory stays ~100 x n_patients numbers
# Sign colours of the figures (raises / lowers the explained output)
POSITIVE_COLOR, NEGATIVE_COLOR = "#d62728", "#1f77b4"

# The unit of the explained output: the head's raw score (multiclass: each prediction's own
# class logit, see _unit); "generation" is pipeline 03's log p(target)
_UNIT = {"binary": "log-odds", "regression": "outcome units", "survival": "log relative risk",
         "generation": "log p(target)"}
# What a positive / negative contribution pushes the explained output toward
_DIRECTION = {
    "binary": ("event", "no event"),
    "regression": ("higher prediction", "lower prediction"),
    "survival": ("higher risk", "lower risk"),
    "generation": ("raises p(target)", "lowers p(target)"),
}
# Every file the summaries write in explainability/ (and those earlier versions wrote there),
# deleted by clear_summary_files before a run writes, so a folder never mixes two runs
SUMMARY_FILES = ("code_contributions*", "time_before_prediction*", "time_attribution_*",
                 "attention_by_*", "occlusion_by_window*", "code_occlusion*", "window_occlusion*",
                 "target_*", "checks.json", "faithfulness.csv", "explainability*.json")


def clear_summary_files(out_dir: Path) -> None:
    """Delete the SUMMARY_FILES of an earlier run in out_dir (explainability/), nothing else."""
    for pattern in SUMMARY_FILES:
        for path in Path(out_dir).glob(pattern):
            path.unlink()


def _unit(task: str, target: int | None) -> str:
    """The unit of the explained output; target is the explained class (multiclass), else None."""
    return _UNIT[task] if target is None else f"class {target} logit"


def _direction(task: str, target: int | None) -> tuple[str, str]:
    """(positive, negative) labels of a contribution; target is the explained class
    (multiclass), else None."""
    return _DIRECTION[task] if target is None else (f"class {target}", f"away from class {target}")


# ============================================================================ #
# Tables
# ============================================================================ #
def patient_bootstrap(values: np.ndarray, patients: np.ndarray, rng: np.random.Generator,
                      n_bootstrap: int = N_BOOTSTRAP) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(mean, low, high) of every column of values ([n_predictions, k], one row per prediction):
    the mean over the predictions and its 95% percentile interval from resampling patients, a
    patient's predictions together."""
    values = np.asarray(values, dtype=np.float64).reshape(len(patients), -1)
    _, idx = np.unique(np.asarray(patients), return_inverse=True)
    n = int(idx.max()) + 1
    sums = np.stack([np.bincount(idx, weights=values[:, j], minlength=n)
                     for j in range(values.shape[1])], axis=1)                  # [n, k]
    counts = np.bincount(idx, minlength=n).astype(np.float64)
    means = []
    for start in range(0, n_bootstrap, _BOOTSTRAP_CHUNK):
        draws = rng.multinomial(n, np.full(n, 1.0 / n),
                                size=min(_BOOTSTRAP_CHUNK, n_bootstrap - start))   # [b, n]
        means.append((draws @ sums) / (draws @ counts)[:, None])
    low, high = np.percentile(np.concatenate(means), [2.5, 97.5], axis=0)
    return sums.sum(axis=0) / counts.sum(), low, high


def _window(rows: pd.DataFrame) -> pd.Series:
    """Each timed event's window before its prediction (TIME_BIN_LABELS)."""
    before = rows["anchor_age"] - rows["age"]
    if before.isna().any() or (before < 0).any():
        raise ValueError("every event must lie a known, non-negative number of days before its anchor")
    return pd.cut(before, TIME_BIN_EDGES, right=False, labels=TIME_BIN_LABELS).astype(str)


def _shares_by_window(rows: pd.DataFrame, value_col: str, windows: list[str],
                      min_patients: int) -> tuple[pd.DataFrame, list[str], dict]:
    """(shares, shown, n_patients) for the rows of the predictions that have a positive total of
    value_col: shares holds one row per prediction (index sample_index, patient_id) and one
    column per window, the share of the prediction's total value_col in it; shown the windows
    the 5-patient rule leaves visible (hidden_groups: the shares add up to 100%); n_patients
    the distinct patients with a position in each window."""
    share = rows[value_col] / rows.groupby("sample_index")[value_col].transform("sum")
    shares = (share.groupby([rows["sample_index"], rows["patient_id"], rows["window"]]).sum()
              .unstack("window", fill_value=0.0).reindex(columns=windows, fill_value=0.0))
    patients = [set(rows.loc[rows["window"] == w, "patient_id"]) for w in windows]
    hidden = hidden_groups(patients, min_patients)
    shown = [w for w, h in zip(windows, hidden) if not h]
    return shares, shown, {w: len(p) for w, p in zip(windows, patients)}


def _reportable_codes(per_prediction: pd.DataFrame, min_patients: int, attributes) -> set:
    """The codes of per_prediction (columns token, patient_id) that may be shown: those of at
    least min_patients distinct patients. The categories of one attribute (attributes: sets of
    token names, e.g. the sex tokens, the static tokens) add up to the explained patients, so
    when one is hidden a second is hidden with it (hidden_groups), and no hidden count follows
    by subtraction from the total."""
    patients = per_prediction.groupby("token")["patient_id"].agg(set)
    shown = {code for code, p in patients.items() if len(p) >= min_patients}
    for members in attributes:
        present = [code for code in patients.index if code in members]
        for code, hidden in zip(present, hidden_groups([patients[c] for c in present], min_patients)):
            if hidden:
                shown.discard(code)
    return shown


def code_contributions(attr: pd.DataFrame, structural: set, rng: np.random.Generator,
                       min_patients: int = MIN_PATIENTS, value_col: str = "attribution",
                       per_code: bool = False, attributes=(), signed: bool = True) -> pd.DataFrame:
    """One row per code seen in at least min_patients patients, ranked by importance. A code's
    contribution to one prediction is the sum of its value_col over that prediction's history;
    mean_abs (importance) and mean (direction) average it over the predictions whose history
    holds the code, with patient-bootstrap intervals. prevalence is the share of explained
    predictions that hold the code. Structural tokens are left out; sex and static tokens are
    kept, as patient attributes, and hidden together (attributes, _reportable_codes). per_code:
    value_col is already one value per code and prediction, repeated on every copy (code-level
    occlusion), so it is taken once, and positions without a value (NaN) are left out.
    signed False leaves out the direction (mean), for tables that pool different targets."""
    columns = ["code", "n_patients", "n_predictions", "prevalence", "mean_abs", "mean_abs_low",
               "mean_abs_high", "mean", "mean_low", "mean_high"]
    n_explained = attr["sample_index"].nunique()
    codes = attr[~attr["token"].isin(structural)]
    if per_code:
        codes = codes.dropna(subset=[value_col]).drop_duplicates(["token", "sample_index"])
    per_prediction = codes.groupby(["token", "sample_index", "patient_id"], as_index=False)[value_col].sum()
    shown = _reportable_codes(per_prediction, min_patients, attributes)
    rows = []
    for code, g in per_prediction.groupby("token"):
        if code not in shown:
            continue
        v = g[value_col].to_numpy()
        mean, low, high = patient_bootstrap(np.column_stack([np.abs(v), v]), g["patient_id"].to_numpy(), rng)
        rows.append([code, g["patient_id"].nunique(), len(g), len(g) / n_explained,
                     mean[0], low[0], high[0], mean[1], low[1], high[1]])
    table = (pd.DataFrame(rows, columns=columns)
             .sort_values("mean_abs", ascending=False, ignore_index=True))
    return table if signed else table.drop(columns=["mean", "mean_low", "mean_high"])


def time_before_prediction(attr: pd.DataFrame, structural: set, rng: np.random.Generator,
                           min_patients: int = MIN_PATIENTS,
                           value_col: str = "abs_attribution") -> pd.DataFrame:
    """One row per window before the prediction: the mean share of each prediction's total
    value_col (abs_attribution: |IG| of the codes; abs_attribution_time: |IG| of the Time2Vec
    features) that falls on its events in the window, with its patient-bootstrap interval. Only
    timed events count (the front block and structural tokens are left out), so a prediction
    without any is left out too. Windows are hidden under the 5-patient rule."""
    columns = ["window", "n_patients_with_events", "share", "share_low", "share_high"]
    events = attr[~attr["front_block"] & ~attr["token"].isin(structural)]
    events = events[events.groupby("sample_index")[value_col].transform("sum") > 0]
    left_out = attr["sample_index"].nunique() - events["sample_index"].nunique()
    if left_out:
        print(f"  [explain] {left_out} explained prediction(s) without timed events are left out "
              f"of the time-before-prediction summary")
    if events.empty:
        return pd.DataFrame(columns=columns)
    events = events.assign(window=_window(events))
    shares, shown, n_patients = _shares_by_window(events, value_col, list(TIME_BIN_LABELS),
                                                  min_patients)
    mean, low, high = patient_bootstrap(shares.to_numpy(), shares.index.get_level_values("patient_id"), rng)
    return pd.DataFrame([[w, n_patients[w], mean[i], low[i], high[i]]
                         for i, w in enumerate(shares.columns) if w in shown], columns=columns)


def window_occlusion(attr: pd.DataFrame, rng: np.random.Generator, min_patients: int = MIN_PATIENTS,
                     signed: bool = True) -> pd.DataFrame:
    """One row per window before the prediction: the effect of dropping every code event of the
    window (attribution_occlusion_window, the same value on each of them), mean |effect| and
    mean effect over the predictions with code events in the window, with patient-bootstrap
    intervals. The means do not add up to a total, so a window of fewer than min_patients
    patients is hidden on its own. signed False leaves out the direction (mean)."""
    columns = ["window", "n_patients", "n_predictions", "mean_abs", "mean_abs_low", "mean_abs_high",
               "mean", "mean_low", "mean_high"]
    rows = attr.dropna(subset=["attribution_occlusion_window"])
    out = []
    if not rows.empty:
        rows = rows.assign(window=_window(rows)).drop_duplicates(["sample_index", "window"])
        for window in TIME_BIN_LABELS:
            g = rows[rows["window"] == window]
            if g["patient_id"].nunique() < min_patients:
                continue
            v = g["attribution_occlusion_window"].to_numpy()
            mean, low, high = patient_bootstrap(np.column_stack([np.abs(v), v]), g["patient_id"].to_numpy(), rng)
            out.append([window, g["patient_id"].nunique(), len(g), mean[0], low[0], high[0],
                        mean[1], low[1], high[1]])
    table = pd.DataFrame(out, columns=columns)
    return table if signed else table.drop(columns=["mean", "mean_low", "mean_high"])


def codes_vs_time_share(attr: pd.DataFrame, rng: np.random.Generator,
                        min_patients: int = MIN_PATIENTS) -> dict | None:
    """The mean share of each prediction's total |attribution| (codes + time, every position)
    that falls on its codes, and the remainder on its times, with patient-bootstrap intervals;
    with a time attribution only. Predictions with no attribution at all are left out; None
    when fewer than min_patients patients remain."""
    totals = attr.groupby(["sample_index", "patient_id"])[["abs_attribution", "abs_attribution_time"]].sum()
    totals = totals[totals.sum(axis=1) > 0]
    patients = totals.index.get_level_values("patient_id")
    if patients.nunique() < min_patients:
        return None
    share = totals["abs_attribution"] / totals.sum(axis=1)
    mean, low, high = patient_bootstrap(share.to_numpy(), patients.to_numpy(), rng)
    return {"codes": mean[0], "codes_low": low[0], "codes_high": high[0],
            "time": 1 - mean[0], "time_low": 1 - high[0], "time_high": 1 - low[0]}


def _attention_layers(attr: pd.DataFrame) -> list[int]:
    """The layers of the attention_layer{l} columns, in order."""
    return sorted(int(c.removeprefix("attention_layer")) for c in attr.columns
                  if c.startswith("attention_layer"))


def attention_by_time(attr: pd.DataFrame, rng: np.random.Generator,
                      min_patients: int = MIN_PATIENTS) -> pd.DataFrame:
    """One row per (layer, window): the mean share of the readout attention on the front block
    or on the events of the window, with its patient-bootstrap interval, and the share under
    uniform attention. The shares add up to 100% per layer, so the windows are hidden under the
    5-patient rule."""
    columns = ["layer", "window", "n_patients", "share", "share_low", "share_high", "uniform_share"]
    if attr.empty:
        return pd.DataFrame(columns=columns)
    rows = attr.assign(window=FRONT_BLOCK)
    timed = ~rows["front_block"]
    rows.loc[timed, "window"] = _window(rows[timed])
    windows = [FRONT_BLOCK, *TIME_BIN_LABELS]
    uniform, shown, n_patients = _shares_by_window(rows, "attention_uniform", windows, min_patients)
    uniform_mean = uniform.mean(axis=0)
    out = []
    for layer in _attention_layers(attr):
        shares, _, _ = _shares_by_window(rows, f"attention_layer{layer}", windows, min_patients)
        mean, low, high = patient_bootstrap(shares.to_numpy(), shares.index.get_level_values("patient_id"), rng)
        out += [[layer, w, n_patients[w], mean[i], low[i], high[i], uniform_mean[w]]
                for i, w in enumerate(shares.columns) if w in shown]
    return pd.DataFrame(out, columns=columns)


def attention_by_code(attr: pd.DataFrame, structural: set, rng: np.random.Generator,
                      min_patients: int = MIN_PATIENTS, attributes=()) -> pd.DataFrame:
    """One row per (layer, code seen in at least min_patients patients): the mean share of the
    readout attention on the code, over the predictions whose history holds it, with its
    patient-bootstrap interval, and the share under uniform attention. Structural tokens are
    left out; sex and static rows are hidden together (attributes, _reportable_codes). Rows are
    grouped by layer, each layer's codes ranked by share."""
    columns = ["layer", "code", "n_patients", "share", "share_low", "share_high", "uniform_share"]
    layers = _attention_layers(attr)
    value_cols = [f"attention_layer{layer}" for layer in layers]
    per_prediction = (attr[~attr["token"].isin(structural)]
                      .groupby(["token", "sample_index", "patient_id"], as_index=False)
                      [value_cols + ["attention_uniform"]].sum())
    shown = _reportable_codes(per_prediction, min_patients, attributes)
    out = []
    for code, g in per_prediction.groupby("token"):
        if code not in shown:
            continue
        mean, low, high = patient_bootstrap(g[value_cols].to_numpy(), g["patient_id"].to_numpy(), rng)
        uniform = g["attention_uniform"].mean()
        out += [[layer, code, g["patient_id"].nunique(), mean[i], low[i], high[i], uniform]
                for i, layer in enumerate(layers)]
    return (pd.DataFrame(out, columns=columns)
            .sort_values(["layer", "share"], ascending=[True, False], ignore_index=True))


def summarise_checks(records: pd.DataFrame, rng: np.random.Generator,
                     min_patients: int = MIN_PATIENTS) -> tuple[dict, pd.DataFrame]:
    """(checks, deletion table) of the faithfulness records (captum_core.faithfulness, one row
    per checked prediction, with patient_id). The deletion table: per method and number of
    codes dropped (and AOPC, their mean), the mean output change with its patient-bootstrap
    interval. checks: the AOPC per method, the agreement and randomisation Spearman (median and
    quartiles) and the mean infidelity per method with intervals. Fewer than min_patients
    checked patients: nothing is reported."""
    columns = ["method", "codes_dropped", "n_patients", "mean", "mean_low", "mean_high"]
    n_patients = records["patient_id"].nunique() if len(records) else 0
    if n_patients < min_patients:
        return ({"n_checked_predictions": HIDDEN if len(records) else 0, "n_checked_patients": HIDDEN,
                 "skipped": f"fewer than {min_patients} checked patients"}, pd.DataFrame(columns=columns))
    patients = records["patient_id"].to_numpy()
    deletion = [c for c in records.columns if c.startswith("deletion_")]
    methods = list(dict.fromkeys(c.removeprefix("deletion_").rsplit("_", 1)[0] for c in deletion))
    rows, checks = [], {"n_checked_predictions": len(records), "n_checked_patients": n_patients}
    for method in methods:
        cols = [c for c in deletion if c.removeprefix("deletion_").rsplit("_", 1)[0] == method]
        values = records[cols].to_numpy()
        values = np.column_stack([values, values.mean(axis=1)])                  # + AOPC
        mean, low, high = patient_bootstrap(values, patients, rng)
        for i, label in enumerate([c.rsplit("_", 1)[1] for c in cols] + ["AOPC"]):
            rows.append([method, label, n_patients, mean[i], low[i], high[i]])
        checks.setdefault("aopc", {})[method] = {"mean": mean[-1], "low": low[-1], "high": high[-1]}
    for name in ("agreement", "randomisation"):
        if name not in records:
            continue
        values = records[name].dropna()
        if records.loc[values.index, "patient_id"].nunique() >= min_patients:
            q1, median, q3 = np.percentile(values, [25, 50, 75])
            checks[f"{name}_spearman"] = {"median": median, "q1": q1, "q3": q3, "n_predictions": len(values)}
    for col in [c for c in records.columns if c.startswith("infidelity_")]:
        values = records[col].dropna()            # NaN when Captum cannot normalise (all scores 0)
        if records.loc[values.index, "patient_id"].nunique() < min_patients:
            continue
        mean, low, high = patient_bootstrap(values.to_numpy(), records.loc[values.index, "patient_id"].to_numpy(), rng)
        checks.setdefault("infidelity", {})[col.removeprefix("infidelity_")] = {
            "mean": mean[0], "low": low[0], "high": high[0]}
    return checks, pd.DataFrame(rows, columns=columns)


# ============================================================================ #
# Figures (each drawn from its table alone)
# ============================================================================ #
def plot_code_contributions(table: pd.DataFrame, task: str, target: int | None = None,
                            top_k: int = 20):
    """The top_k codes of a code_contributions table: (a) importance, mean |contribution| with
    its interval; (b) direction, the mean contribution of each code with its interval (only
    when the table has it). Returns the figure."""
    top = table.head(top_k).iloc[::-1]                       # most important at the top
    y = np.arange(len(top))
    signed = "mean" in table.columns
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 2 if signed else 1, sharey=True, squeeze=False,
                                 figsize=(FIG_WIDTH if signed else 0.6 * FIG_WIDTH, 0.8 + 0.2 * len(top)),
                                 gridspec_kw={"width_ratios": [1, 1.3] if signed else [1]},
                                 constrained_layout=True)
        ax_abs = axes[0, 0]
        ax_abs.barh(y, top["mean_abs"], color="0.65", height=0.7)
        ax_abs.hlines(y, top["mean_abs_low"], top["mean_abs_high"], color="0.2", linewidth=0.8)
        ax_abs.set_yticks(y, [f"{code} (n={n})" for code, n in zip(top["code"], top["n_patients"])])
        ax_abs.set_xlim(left=0)
        ax_abs.set_xlabel(f"Mean |contribution| ({_unit(task, target)})")
        ax_abs.set_title("a  Importance", loc="left", fontweight="bold")
        if signed:
            ax_dir = axes[0, 1]
            colors = [POSITIVE_COLOR if m >= 0 else NEGATIVE_COLOR for m in top["mean"]]
            ax_dir.axvline(0, color="0.5", linewidth=0.6)
            ax_dir.hlines(y, top["mean_low"], top["mean_high"], colors=colors, linewidth=0.8)
            ax_dir.scatter(top["mean"], y, c=colors, s=12, zorder=3)
            pos, neg = _direction(task, target)
            ax_dir.set_xlabel(f"Mean contribution ({_unit(task, target)})\n← {neg}  |  {pos} →")
            ax_dir.set_title("b  Direction", loc="left", fontweight="bold")
            ax_dir.tick_params(axis="y", length=0)
    return fig


def plot_time_before_prediction(table: pd.DataFrame, ylabel: str = "Share of |attribution| (%)"):
    """A time_before_prediction table: the share per window, as bars with intervals. Returns
    the figure."""
    x = np.arange(len(table))
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(0.6 * FIG_WIDTH, 2.4), constrained_layout=True)
        ax.bar(x, 100 * table["share"], color="0.65", width=0.7)
        ax.vlines(x, 100 * table["share_low"], 100 * table["share_high"], color="0.2", linewidth=0.8)
        ax.set_xticks(x, table["window"], rotation=30, ha="right")
        ax.set_xlabel("Time before the prediction")
        ax.set_ylabel(ylabel)
        ax.set_ylim(bottom=0)
    return fig


def _plot_windows(ax, table: pd.DataFrame, unit: str) -> None:
    """A window_occlusion table on ax: the mean effect of dropping each window (or, without
    the direction, the mean |effect|), a dot with its interval."""
    col = "mean" if "mean" in table.columns else "mean_abs"
    x = np.arange(len(table))
    colors = ([POSITIVE_COLOR if m >= 0 else NEGATIVE_COLOR for m in table[col]]
              if col == "mean" else "0.3")
    ax.axhline(0, color="0.5", linewidth=0.6)
    ax.vlines(x, table[f"{col}_low"], table[f"{col}_high"], colors=colors, linewidth=0.8)
    ax.scatter(x, table[col], c=colors, s=14, zorder=3)
    ax.set_xticks(x, table["window"], rotation=30, ha="right")
    ax.set_xlim(-0.6, max(len(table), 1) - 0.4)
    ax.set_xlabel("Time before the prediction")
    ax.set_ylabel(f"{'Mean' if col == 'mean' else 'Mean |'}effect of removing the window"
                  f"{'' if col == 'mean' else '|'}\n({unit})")


def plot_window_occlusion(table: pd.DataFrame, task: str, target: int | None = None):
    """A window_occlusion table: the effect of dropping each window's code events. Returns the
    figure."""
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(0.6 * FIG_WIDTH, 2.6), constrained_layout=True)
        _plot_windows(ax, table, _unit(task, target))
    return fig


def plot_target(codes: pd.DataFrame, occlusion_codes: pd.DataFrame, windows: pd.DataFrame,
                title: str, top_k: int = 20):
    """One target code of pipeline 03: (a) which codes, the top_k codes of its
    code_contributions table by importance, the mean IG contribution with its interval (dot)
    and the mean effect of removing the code (diamond, from its code_occlusion table); (b)
    when, its window_occlusion table. Returns the figure."""
    top = codes.head(top_k).iloc[::-1]
    y = np.arange(len(top))
    occlusion = occlusion_codes.set_index("code")["mean"].reindex(top["code"]).to_numpy()
    with plt.rc_context(STYLE):
        fig, (ax_codes, ax_time) = plt.subplots(
            1, 2, figsize=(FIG_WIDTH, max(2.6, 0.9 + 0.2 * len(top))), constrained_layout=True,
            gridspec_kw={"width_ratios": [1.4, 1]})
        colors = [POSITIVE_COLOR if m >= 0 else NEGATIVE_COLOR for m in top["mean"]]
        ax_codes.axvline(0, color="0.5", linewidth=0.6)
        ax_codes.hlines(y, top["mean_low"], top["mean_high"], colors=colors, linewidth=0.8)
        ax_codes.scatter(top["mean"], y, c=colors, s=14, zorder=3, label="Integrated Gradients")
        ax_codes.scatter(occlusion, y, marker="D", facecolors="none", edgecolors="0.3", s=16, zorder=4,
                         label="Occlusion")
        ax_codes.set_yticks(y, [f"{code} (n={n})" for code, n in zip(top["code"], top["n_patients"])])
        pos, neg = _direction("generation", None)
        ax_codes.set_xlabel(f"Mean contribution ({_unit('generation', None)})\n← {neg}  |  {pos} →")
        ax_codes.set_title("a  Which codes", loc="left", fontweight="bold")
        ax_codes.legend(frameon=False, loc="lower right")
        _plot_windows(ax_time, windows, _unit("generation", None))
        ax_time.set_title("b  When", loc="left", fontweight="bold")
        fig.suptitle(title, fontsize=8, x=0.01, ha="left")
    return fig


def plot_attention_by_time(table: pd.DataFrame):
    """An attention_by_time table as a heatmap: one row per layer, then the uniform reference;
    one column for the front block and each shown window; each cell its mean share (%).
    Returns the figure."""
    windows = list(dict.fromkeys(table["window"]))
    layers = sorted(table["layer"].unique())
    shares = table.pivot(index="layer", columns="window", values="share").reindex(index=layers, columns=windows)
    uniform = table[table["layer"] == layers[0]].set_index("window")["uniform_share"].reindex(windows)
    values = 100 * np.vstack([shares.to_numpy(), uniform.to_numpy()[None]])
    row_labels = [f"Layer {layer}" for layer in layers] + ["Uniform"]
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(FIG_WIDTH, 0.9 + 0.28 * len(row_labels)), constrained_layout=True)
        vmax = max(float(values.max()), 1e-9)
        mesh = ax.pcolormesh(values, cmap="Blues", vmin=0, vmax=vmax, edgecolors="white", linewidth=0.5)
        for (r, c), v in np.ndenumerate(values):
            ax.text(c + 0.5, r + 0.5, f"{v:.1f}", ha="center", va="center", fontsize=6,
                    color="white" if v > 0.6 * vmax else "black")
        ax.set_xticks(np.arange(len(windows)) + 0.5, windows, rotation=30, ha="right")
        ax.set_yticks(np.arange(len(row_labels)) + 0.5, row_labels)
        ax.invert_yaxis()
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_xlabel("Position in the history")
        fig.colorbar(mesh, ax=ax, label="Share of readout attention (%)")
    return fig


def plot_attention_by_code(table: pd.DataFrame, top_k: int = 20):
    """The final layer's top_k codes of an attention_by_code table: the mean share of readout
    attention with its interval (filled), and the share under uniform attention (open).
    Returns the figure."""
    final = table[table["layer"] == table["layer"].max()]
    top = final.sort_values("share", ascending=False).head(top_k).iloc[::-1]
    y = np.arange(len(top))
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(0.6 * FIG_WIDTH, 0.8 + 0.2 * len(top)), constrained_layout=True)
        ax.hlines(y, 100 * top["share_low"], 100 * top["share_high"], color="0.2", linewidth=0.8)
        ax.scatter(100 * top["share"], y, color="C0", s=14, zorder=3, label="Observed")
        ax.scatter(100 * top["uniform_share"], y, facecolors="none", edgecolors="0.4", s=14, zorder=3,
                   label="Uniform attention")
        ax.set_yticks(y, [f"{code} (n={n})" for code, n in zip(top["code"], top["n_patients"])])
        ax.set_xlim(left=0)
        ax.set_xlabel("Share of final-layer readout attention (%)")
        ax.tick_params(axis="y", length=0)
        ax.legend(frameon=False, loc="lower right")
    return fig


# ============================================================================ #
# Writing the summaries
# ============================================================================ #
def write_tables(group: pd.DataFrame, *, task: str, target: int | None, out_dir: Path, suffix: str,
                 structural: set, attributes, rng: np.random.Generator, min_patients: int,
                 top_k: int, signed: bool = True) -> dict | None:
    """The code, time and occlusion tables (CSV) and figures of one group of explanation rows
    (one run, one class, or one target kind), each file name ending in suffix; signed False
    leaves out the directions (tables that pool different targets). Returns the group's
    codes_vs_time_share (None without a time attribution)."""
    timed = group[group["anchor_age"].notna()] if "anchor_age" in group else group.iloc[:0]
    codes = code_contributions(group, structural, rng, min_patients, attributes=attributes, signed=signed)
    times = time_before_prediction(timed, structural, rng, min_patients)
    _write(codes, out_dir / f"code_contributions{suffix}",
           lambda: plot_code_contributions(codes, task, target, top_k))
    _write(times, out_dir / f"time_before_prediction{suffix}", lambda: plot_time_before_prediction(times))
    shares = None
    if group["abs_attribution_time"].notna().any():            # a backbone with Time2Vec
        by_window = time_before_prediction(timed, structural, rng, min_patients, value_col="abs_attribution_time")
        _write(by_window, out_dir / f"time_attribution_by_window{suffix}",
               lambda: plot_time_before_prediction(by_window, "Share of |time attribution| (%)"))
        shares = codes_vs_time_share(group, rng, min_patients)
    occlusion_codes = code_contributions(group, structural, rng, min_patients, value_col="attribution_occlusion_code",
                                         per_code=True, attributes=attributes, signed=signed)
    _write(occlusion_codes, out_dir / f"code_occlusion{suffix}",
           lambda: plot_code_contributions(occlusion_codes, task, target, top_k))
    windows = window_occlusion(timed, rng, min_patients, signed=signed)
    _write(windows, out_dir / f"window_occlusion{suffix}", lambda: plot_window_occlusion(windows, task, target))
    return shares


def write_attention(attr: pd.DataFrame, out_dir: Path, structural: set, attributes,
                    rng: np.random.Generator, min_patients: int, top_k: int, suffix: str = "") -> None:
    """attention_by_code and attention_by_time (CSV and figure) of the explanation rows attr,
    one row per explained prediction and position (the attention does not depend on the
    target)."""
    timed = attr[attr["anchor_age"].notna()]
    by_code = attention_by_code(attr, structural, rng, min_patients, attributes)
    by_time = attention_by_time(timed, rng, min_patients)
    _write(by_code, out_dir / f"attention_by_code{suffix}", lambda: plot_attention_by_code(by_code, top_k))
    _write(by_time, out_dir / f"attention_by_time{suffix}", lambda: plot_attention_by_time(by_time))


def write_checks(records: pd.DataFrame, out_dir: Path, rng: np.random.Generator, min_patients: int) -> dict:
    """faithfulness.csv (the deletion table) of the faithfulness records; returns the checks
    for checks.json."""
    checks, table = summarise_checks(records, rng, min_patients)
    table.to_csv(out_dir / "faithfulness.csv", index=False, float_format="%.6g")
    return checks


def summarise_explanations(attr: pd.DataFrame, *, task: str, out_dir, structural: set,
                           meta: dict, min_patients: int = MIN_PATIENTS, top_k: int = 20,
                           attributes=(), checks: pd.DataFrame | None = None) -> None:
    """Pipeline 06's summaries of the explanation rows attr in out_dir: every table (CSV) and
    figure (PNG + SVG) of write_tables and write_attention, the faithfulness checks of the
    checks records (checks.json, faithfulness.csv), and explainability.json: meta plus the
    summary settings. Multiclass gets one set per explained class (suffix _class{k}); a group of
    fewer than min_patients patients is skipped, and the json says so. An earlier run's summary
    files in out_dir are deleted first (clear_summary_files), so a folder never mixes two runs.
    structural: the names of the structural tokens (left out of the code tables); attributes:
    the sex tokens and the static tokens, each hidden together (_reportable_codes)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    clear_summary_files(out_dir)

    rng = np.random.default_rng(SEED)
    timed = attr["anchor_age"].notna() if "anchor_age" in attr else pd.Series(dtype=bool)
    if not timed.all():
        print(f"  [explain] {attr.loc[~timed, 'sample_index'].nunique()} explained prediction(s) "
              f"without an anchor are left out of the time summaries")
    if attr.empty:                         # no explained prediction: only the json is written
        groups = []
    elif task != "multiclass":
        groups = [(None, attr)]
    else:
        groups = [(int(k), g) for k, g in attr.groupby("target_class")]
    written, skipped, codes_vs_time = [], [], {}
    for target, group in groups:
        if group["patient_id"].nunique() < min_patients:
            skipped.append(target)
            continue
        written.append(target)
        suffix = "" if target is None else f"_class{target}"
        shares = write_tables(group, task=task, target=target, out_dir=out_dir, suffix=suffix,
                              structural=structural, attributes=attributes, rng=rng,
                              min_patients=min_patients, top_k=top_k)
        write_attention(group, out_dir, structural, attributes, rng, min_patients, top_k, suffix)
        if shares is not None:
            codes_vs_time["all" if target is None else f"class{target}"] = shares

    summary = {**meta, "min_patients": min_patients,
               "time_windows_days": {"edges": list(TIME_BIN_EDGES[:-1]), "labels": list(TIME_BIN_LABELS)},
               "n_bootstrap": N_BOOTSTRAP, "seed": SEED}
    if codes_vs_time:
        summary["codes_vs_time_share"] = codes_vs_time
    if task == "multiclass":
        summary["classes_summarised"] = written
        summary["classes_skipped"] = skipped      # fewer than min_patients explained patients
    elif not written:
        summary["skipped"] = f"fewer than {min_patients} explained patients: no summary written"
    if checks is not None:
        with open(out_dir / "checks.json", "w") as f:
            json.dump(json_safe(write_checks(checks, out_dir, rng, min_patients)), f, indent=2)
    with open(out_dir / "explainability.json", "w") as f:
        json.dump(json_safe(summary), f, indent=2)


def _write(table: pd.DataFrame, stem: Path, draw) -> None:
    """stem.csv, and the figure draw() returns as stem.png/.svg when the table has rows."""
    table.to_csv(stem.parent / f"{stem.name}.csv", index=False, float_format="%.6g")
    if not table.empty:
        save_figure(draw(), stem)
