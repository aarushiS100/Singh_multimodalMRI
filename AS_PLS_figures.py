#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Generate PLS Figures 4–7, S1–S2, Tables S4–S6 and matched component
sensitivity from completed AS_PLS_main.py outputs.

Integrated plotting sources:
  AS_PLS_validation.py:
      Prediction-panel layout and fixed-pair bootstrap convention.
  AS_PLS_corr_matrix.py:
      Paired clustered similarity heatmaps.
  network_vis.py:
      Annotated contribution/stability heatmaps and consensus atlas maps.
  AS_PLS_directional_heatmap.py:
      Age-score association heatmap and interpretation panel.

No model fitting, permutations or latent-score reconstruction occur here.

Definitions:
* Primary partial Q² pools all held-out residual rows before repeat averaging.
* Secondary R²/r and their fixed-pair intervals use mouse-averaged pairs.
* Bootstrap intervals resample fixed pairs without model refitting.
* CV-WSR = fold mean / (sample fold SD + 1e-8), descriptively.
* Similarity uses abs(mean(sign-aligned fold weights)) across ALL
  exported regional entries. Pearson P/BH values are exploratory.
* Anatomical displays explicitly omit CSF/unclassified entries.
* LV1 consensus retains five factors, excluding Weight; threshold 4/5.
* LV2 consensus retains all six factors; threshold 4/6.
* An all-six-factor LV1 membership sensitivity is also exported.
* Whole-data age scores are in-sample descriptive scores.
* Component sensitivity is descriptive, not nested model selection.

Use the expanded shared region key containing structures_encompassed.
Save it beside this script as region_display_key.csv.

Examples:
    python3 -u AS_PLS_figures.py

    python3 -u AS_PLS_figures.py --skip-sensitivity

    python3 -u AS_PLS_figures.py --require-permutations

    python3 -u AS_PLS_figures.py --dpi 300
"""

import argparse
import hashlib
import json
import os
import re
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from scipy.stats import pearsonr


# ============================================================
# 1. Paths, display definitions and execution configuration
# ============================================================

HERE = Path(__file__).resolve().parent
PROJECT = Path("/mnt/newStor/paros/paros_WORK/aarushi")
RESULTS_BASE = PROJECT / "results/final_mouse_scripts/PLS_Q2_final"

RESULTS_DIR = RESULTS_BASE / "PLS_LV1_LV2"
OUTPUT_DIR = RESULTS_BASE / "PLS_figures"

COHORT_CSV = HERE / "cohort_164.csv"
REGION_KEY = HERE / "region_display_key.csv"
EXPECTED_N = 164

ATLAS_IMG = (
    PROJECT
    / "data/median_images/labels_MDT"
    / "MDT_chass_symmetric3_labels.nii.gz"
)
ATLAS_CSV = (
    PROJECT
    / "data/median_images/labels_MDT"
    / "CHASSSYMM3AtlasLegends021826.csv"
)
BACKGROUND_IMG = PROJECT / "data/median_images/MDT_fa.nii.gz"

FACTORS = [
    "Age_Years", "Weight", "Sex", "APOE2", "APOE4", "HN_effect"
]

DISPLAY_NAMES = {
    "Age_Years": "Age",
    "Weight": "Weight",
    "Sex": "Sex",
    "APOE2": "APOE2",
    "APOE4": "APOE4",
    "HN_effect": "HN",
}

FACTORS_BY_LV = {
    "LV1": [f for f in FACTORS if f != "Weight"],
    "LV2": FACTORS.copy(),
}

MIN_BSR_RECURRENCE = {"LV1": 4, "LV2": 4}

# Retain this internal variable name for adapted plotting functions.
# All user-facing interpretation uses CV-WSR, not bootstrap ratio.
BSR_THRESHOLD = 2.0

REGION_NAME_ALIASES = {}

SLICE_ORIENTATION = "coronal"
N_SLICES = 20
N_ROWS = 4

# Preserve the source atlas-map slice coordinates.
USE_FIXED_SLICES = True
FIXED_SLICE_START = 40
FIXED_SLICE_END = 340

DPI = 600
N_BOOT = 5000
SEED = 0

REGION_DISPLAY = None
INPUTS = {}
OUTPUTS = {}
WARNINGS = []

STYLE_CHANGES = [
    "Prediction axes identify residual units; permutation labels "
    "use the current matched null.",
    "Regional contribution and CV-WSR panels share a scale "
    "within each combined figure.",
    "CV-WSR replaces bootstrap-ratio terminology; age-associated "
    "scores replace trajectory wording.",
    "Display labels come from the shared CSV.",
]

sns.set_theme(style="white", context="paper")
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 12,
    "savefig.dpi": DPI,
})


# ============================================================
# 2. File tracking and numerical utilities
# ============================================================

def log(message):
    print(
        f"[{time.strftime('%H:%M:%S')}] {message}",
        flush=True,
    )


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def track(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    INPUTS[str(path.resolve())] = file_hash(path)
    return path


def read_csv(path, **kwargs):
    return pd.read_csv(track(path), **kwargs)


def read_json(path):
    return json.loads(track(path).read_text())


def numeric(frame, columns, context):
    values = (
        frame[columns]
        .apply(pd.to_numeric, errors="raise")
        .to_numpy(float)
    )
    if not np.isfinite(values).all():
        raise ValueError(f"Nonfinite {context}")
    return values


def save_table(frame, name, paper_output):
    path = OUTPUT_DIR / f"{name}.csv"
    frame.to_csv(path, index=False)
    OUTPUTS[path.name] = paper_output


def save_plot(fig, path, paper_output=None):
    """Export PNG/PDF without altering the source panel layout."""
    path = Path(path)
    for suffix in [".png", ".pdf"]:
        destination = path.with_suffix(suffix)
        fig.savefig(
            destination,
            dpi=DPI,
            bbox_inches="tight",
        )
        OUTPUTS[destination.name] = (
            paper_output or path.stem
        )


def normalize_name(name):
    name = (
        str(name).strip().lower()
        .replace("acustic", "acoustic")
    )
    return re.sub(
        "_+", "_",
        re.sub("[^a-z0-9]+", "_", name),
    ).strip("_")


def excluded_anatomy(name):
    key = normalize_name(name)
    return (
        "csf" in key
        or "cerebrospinal_fluid" in key
        or "unclassified" in key
    )


def prettify_structure_name(name):
    key = normalize_name(name)
    if key not in REGION_DISPLAY.index:
        raise ValueError(
            f"Region absent from display key: {name}"
        )
    return REGION_DISPLAY.loc[key, "display_name"]


def stars(p):
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return ""


def bh(p):
    p = np.asarray(p, float)
    if (
        not np.isfinite(p).all()
        or ((p < 0) | (p > 1)).any()
    ):
        raise ValueError("Invalid P values")

    order = np.argsort(p)
    adjusted = (
        p[order] * len(p)
        / np.arange(1, len(p) + 1)
    )

    out = np.empty_like(adjusted)
    out[order] = np.minimum(
        1,
        np.minimum.accumulate(adjusted[::-1])[::-1],
    )
    return out


def performance(frame):
    y, predicted = numeric(
        frame,
        ["y_true_resid", "y_pred_resid"],
        "prediction pairs",
    ).T

    total = np.sum((y - y.mean()) ** 2)
    if total <= 0 or np.std(predicted) <= 0:
        raise ValueError(
            "Undefined prediction performance"
        )

    return {
        "cv_r2": float(
            1 - np.sum((y - predicted) ** 2) / total
        ),
        "pearson_r": float(
            np.corrcoef(y, predicted)[0, 1]
        ),
        "rmse": float(
            np.sqrt(np.mean((y - predicted) ** 2))
        ),
        "mae": float(np.mean(abs(y - predicted))),
    }


def paired_intervals(frame):
    """Fixed-pair percentile intervals; no model refitting."""
    pairs = numeric(
        frame,
        ["y_true_resid", "y_pred_resid"],
        "bootstrap pairs",
    )

    rng = np.random.default_rng(SEED)
    values = []

    for _ in range(N_BOOT):
        y, predicted = pairs[
            rng.integers(0, len(pairs), len(pairs))
        ].T

        denominator = np.sum((y - y.mean()) ** 2)
        if denominator <= 0 or np.std(predicted) <= 0:
            continue

        values.append([
            1 - np.sum((y - predicted) ** 2) / denominator,
            np.corrcoef(y, predicted)[0, 1],
        ])

    if len(values) < 0.9 * N_BOOT:
        raise ValueError(
            "Too many degenerate bootstrap draws"
        )

    limits = np.percentile(
        values, [2.5, 97.5], axis=0
    )

    return {
        "r2_ci_low": limits[0, 0],
        "r2_ci_high": limits[1, 0],
        "r_ci_low": limits[0, 1],
        "r_ci_high": limits[1, 1],
    }


# ============================================================
# 3. Validate completed analysis outputs
# ============================================================

def validate_predictions(frame, ids, folds, repeats):
    required = {
        "subject_idx",
        "subject_id",
        "repeat",
        "fold_within_repeat",
        "fold",
        "y_true_resid",
        "y_pred_resid",
    }

    if not required.issubset(frame):
        raise ValueError(
            "Missing CV prediction columns"
        )

    numeric(
        frame,
        list(required - {"subject_id"}),
        "CV predictions",
    )

    if (
        len(frame) != len(ids) * repeats
        or frame.groupby(
            ["repeat", "subject_id"]
        ).size().ne(1).any()
    ):
        raise ValueError(
            "Incomplete or duplicated CV prediction coverage"
        )

    if (
        set(frame.subject_id) != set(ids)
        or set(frame["repeat"])
        != set(range(1, repeats + 1))
    ):
        raise ValueError(
            "CV subjects/repeats disagree with analysis contract"
        )

    mapping = dict(enumerate(ids))
    if not frame.subject_idx.map(mapping).eq(
        frame.subject_id
    ).all():
        raise ValueError(
            "CV subject index/ID mismatch"
        )

    if not frame.fold.eq(
        (frame["repeat"] - 1) * folds
        + frame.fold_within_repeat
    ).all():
        raise ValueError(
            "Inconsistent fold numbering"
        )

    for _, part in frame.groupby("repeat"):
        if set(part.fold_within_repeat) != set(
            range(1, folds + 1)
        ):
            raise ValueError("Missing CV fold")


def subject_average(frame):
    out = frame.groupby(
        ["subject_idx", "subject_id"],
        as_index=False,
    )[["y_true_resid", "y_pred_resid"]].mean()

    return (
        out.sort_values("subject_idx")
        .reset_index(drop=True)
    )


def load_component(root, count, ids, identity=None):
    """Require completed compatible outputs; no historical fallback."""
    contract = read_json(
        root / "analysis_contract.json"
    )
    complete = read_json(root / "complete.json")
    config = contract["configuration"]

    if (
        contract["components"] != count
        or complete["components"] != count
    ):
        raise ValueError(
            f"Component count mismatch: {root}"
        )

    if (
        contract["identity"] != complete["identity"]
        or (
            identity is not None
            and contract["identity"] != identity
        )
    ):
        raise ValueError(
            f"Input identity mismatch: {root}"
        )

    if (
        config["ids"] != ids
        or config["cohort_sha256"]
        != file_hash(COHORT_CSV)
    ):
        raise ValueError(
            f"Cohort mismatch: {root}"
        )

    if contract["performance"] != (
        "pooled-held-out-partial-q2-v1"
    ):
        raise ValueError(
            "Unexpected performance definition"
        )

    if config["folds"] != 5 or config["repeats"] != 4:
        raise ValueError(
            "Expected matched five-fold/four-repeat outputs"
        )

    subjects = read_csv(
        root / "subject_order.csv",
        dtype={"ID": str},
    )
    factors = read_csv(
        root / "factor_values.csv",
        dtype={"ID": str},
    )

    if (
        subjects.ID.tolist() != ids
        or factors.ID.tolist() != ids
    ):
        raise ValueError(
            "Subject order mismatch"
        )

    numeric(factors, FACTORS, "factor values")

    regions = read_csv(root / "region_lookup.csv")
    if (
        regions.region_idx.tolist()
        != list(range(len(regions)))
        or regions.region_name.isna().any()
    ):
        raise ValueError("Invalid region lookup")

    names = regions.region_name.astype(str).tolist()
    if len({normalize_name(x) for x in names}) != len(names):
        raise ValueError("Duplicate region keys")

    records = {}
    rows = []

    for factor in FACTORS:
        folder = root / factor
        marker = read_json(folder / "complete.json")

        if marker != {
            "identity": contract["identity"],
            "components": count,
        }:
            raise ValueError(
                "Incomplete factor fit"
            )

        predictions = read_csv(
            folder / "cv_predictions.csv",
            dtype={"subject_id": str},
        )

        validate_predictions(
            predictions,
            ids,
            config["folds"],
            config["repeats"],
        )

        averaged = subject_average(predictions)

        saved = read_csv(
            folder / "cv_predictions_subject_averaged.csv",
            dtype={"subject_id": str},
        )

        if (
            saved.subject_id.tolist() != ids
            or not np.allclose(
                numeric(
                    saved,
                    ["y_true_resid", "y_pred_resid"],
                    "saved averages",
                ),
                averaged[
                    ["y_true_resid", "y_pred_resid"]
                ],
            )
        ):
            raise ValueError(
                "Saved/recomputed subject averages differ"
            )

        stats = performance(averaged)
        y = predictions.y_true_resid.to_numpy(float)
        predicted = predictions.y_pred_resid.to_numpy(float)
        if not np.isfinite(y).all() or not np.isfinite(predicted).all() or y @ y <= 0:
            raise ValueError("Invalid pooled Q² prediction pairs")
        stats["cv_q2"] = float(1 - np.sum((y-predicted)**2)/(y @ y))
        saved_stats = read_json(
            folder / "performance.json"
        )

        for key, value in stats.items():
            if not np.isclose(
                value,
                saved_stats[key],
                rtol=1e-6,
                atol=1e-8,
            ):
                raise ValueError(
                    f"Performance mismatch: {factor}/{key}"
                )

        metrics = read_csv(
            folder / "fold_metrics.csv"
        )
        if metrics.fold.tolist() != list(range(1, 21)):
            raise ValueError(
                "Incomplete fold metrics"
            )

        assignments = read_json(
            folder / "fold_assignments.json"
        )
        if len(assignments) != 20:
            raise ValueError(
                "Incomplete fold assignments"
            )

        for plan in assignments:
            train = set(plan["train_idx"])
            test = set(plan["test_idx"])
            part = predictions[
                predictions.fold == plan["fold"]
            ]

            if (
                train & test
                or (train | test) != set(range(len(ids)))
                or test != set(part.subject_idx)
            ):
                raise ValueError(
                    "Fold assignments disagree with predictions"
                )

        weights = {}

        for lv in range(1, count + 1):
            array = np.load(
                track(
                    folder / f"fold_weights_lv{lv}.npy"
                ),
                allow_pickle=False,
            )

            if (
                array.shape != (20, len(names))
                or not np.isfinite(array).all()
            ):
                raise ValueError(
                    "Invalid regional fold weights"
                )

            weights[f"LV{lv}"] = array

        records[factor] = {
            "predictions": predictions,
            "average": averaged,
            "weights": weights,
            "stats": stats,
        }

        rows.append({
            "factor": factor,
            "components": count,
            "n": len(ids),
            **stats,
            **paired_intervals(averaged),
        })

    return {
        "contract": contract,
        "factors": records,
        "regions": names,
        "values": factors,
        "performance": pd.DataFrame(rows),
    }


def load_permutations(model, require=False):
    """Recalculate P values from saved null draws, then apply BH."""
    directory = RESULTS_DIR / "permutations"
    rows = []

    for factor in FACTORS:
        files = [
            directory / f"{factor}_{suffix}"
            for suffix in [
                "null_contract.json",
                "null_q2.csv",
                "permutation_summary.csv",
            ]
        ]

        present = [p.exists() for p in files]

        if not any(present):
            continue
        if not all(present):
            raise ValueError(
                f"Incomplete permutation output for {factor}"
            )

        contract = read_json(files[0])
        null = read_csv(files[1])
        summary = read_csv(files[2])

        if (
            contract["identity"]
            != model["contract"]["identity"]
            or contract["factor"] != factor
            or contract["components"] != 2
            or contract["repeats"] != 4
            or contract["scope"] != "nuisance-aware-imaging"
            or contract.get("statistic") != "pooled-held-out-partial-q2-v1"
        ):
            raise ValueError(
                "Permutation contract mismatch"
            )

        if (
            null.perm.tolist() != list(range(len(null)))
            or not null.factor.eq(factor).all()
            or len(null) == 0
        ):
            raise ValueError(
                "Invalid null draw indices"
            )

        numeric(null, ["cv_q2"], "null Q2")

        observed = model["factors"][factor]["stats"]["cv_q2"]
        p = float(
            (1 + (null.cv_q2 >= observed).sum())
            / (len(null) + 1)
        )

        if (
            len(summary) != 1
            or int(summary.iloc[0].n_perm) != len(null)
            or not np.isclose(
                summary.iloc[0].observed_q2, observed
            )
            or not np.isclose(summary.iloc[0].p_perm, p)
        ):
            raise ValueError(
                "Permutation summary does not match saved draws"
            )

        if (
            summary.iloc[0].observed_repeats != 4
            or summary.iloc[0].null_repeats != 4
        ):
            raise ValueError(
                "Permutation repeat mismatch"
            )

        rows.append({
            "factor": factor,
            "p_perm": p,
            "n_perm": len(null),
            "observed_q2": observed,
            "null_mean_q2": float(null.cv_q2.mean()),
            "null_sd_q2": float(
                null.cv_q2.to_numpy().std()
            ),
        })

    if require and len(rows) != 6:
        raise ValueError(
            "All six primary permutation tests are required"
        )

    out = pd.DataFrame(
        rows,
        columns=[
            "factor", "p_perm", "n_perm", "observed_q2",
            "null_mean_q2", "null_sd_q2",
        ],
    )

    out["q_six_factor"] = (
        bh(out.p_perm) if len(rows) == 6 else np.nan
    )

    if len(rows) != 6:
        WARNINGS.append(
            "Primary permutations incomplete; missing tests are "
            "labeled unavailable; six-factor q values withheld."
        )

    return out


# ============================================================
# 4. Figure 4 — adapted prediction_panel
#    Source: AS_PLS_validation.py
# ============================================================

def prediction_panel(pred_dict, stats_dict, outfile):
    factors = list(pred_dict.keys())

    fig, axes = plt.subplots(
        3, 2,
        figsize=(13, 15),
        constrained_layout=True,
    )
    fig.set_constrained_layout_pads(h_pad=0.20)
    axes = axes.ravel()

    for ax, factor in zip(axes, factors):
        frame = pred_dict[factor]
        r = np.corrcoef(
            frame["y_true_resid"],
            frame["y_pred_resid"],
        )[0, 1]

        row = PERMUTATIONS.get(factor)

        if row is None:
            p_string = "Permutation test unavailable"
            n_perm = 0
        else:
            p_string = f"Pperm = {row['p_perm']:.4g}"
            if np.isfinite(row["q_six_factor"]):
                p_string += (
                    f"; q = {row['q_six_factor']:.4g}"
                )
            n_perm = int(row["n_perm"])

        sns.regplot(
            data=frame,
            x="y_true_resid",
            y="y_pred_resid",
            scatter_kws={
                "s": 45,
                "alpha": 0.75,
                "edgecolor": "black",
                "linewidths": 0.3,
            },
            line_kws={
                "linewidth": 2,
                "color": "black",
            },
            ci=95,
            seed=SEED,
            ax=ax,
        )

        ymin, ymax = ax.get_ylim()
        ax.set_ylim(
            ymin,
            ymax + 0.20 * (ymax - ymin),
        )

        ax.set_title(
            DISPLAY_NAMES.get(factor, factor),
            fontsize=16,
            fontweight="normal",
            pad=12,
        )

        ax.text(
            -0.10, 1.10,
            ["A", "B", "C", "D", "E", "F"][
                factors.index(factor)
            ],
            transform=ax.transAxes,
            fontsize=18,
            fontweight="bold",
            ha="left",
            va="top",
        )

        ax.set_xlabel(
            "Observed residual phenotype", fontsize=14
        )
        ax.set_ylabel(
            "Predicted residual phenotype", fontsize=14
        )
        ax.tick_params(axis="both", labelsize=14)

        stats_text = (
            f"$Q^2_{{partial}}$ = {stats_dict[factor]['cv_q2']:.3f}\n"
            f"$r$ = {r:.3f}\n"
            f"$R^2_{{CV}}$ = "
            f"{stats_dict[factor]['cv_r2']:.3f}\n"
            f"{p_string} ({n_perm} perms)"
        )

        ax.text(
            0.03, 0.97,
            stats_text,
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=10,
            bbox={
                "facecolor": "white",
                "edgecolor": "gray",
                "alpha": 0.6,
            },
        )

    save_plot(
        fig,
        outfile,
        "Figure 4: mouse-averaged held-out prediction",
    )
    plt.close(fig)


# ============================================================
# 5. Figure 5 — adapted paired clustered heatmaps
#    Source: AS_PLS_corr_matrix.py
# ============================================================

def significance_heatmap_side_by_side(
    lv1_corr, lv1_fdr, lv2_corr, lv2_fdr, outfile
):
    from scipy.cluster.hierarchy import linkage, dendrogram
    from scipy.spatial.distance import squareform

    def prepare(corr_df, fdr_df):
        corr = corr_df.copy()
        fdr = fdr_df.copy()

        corr.index = [
            DISPLAY_NAMES.get(x, x) for x in corr.index
        ]
        corr.columns = [
            DISPLAY_NAMES.get(x, x)
            for x in corr.columns
        ]

        fdr.index = corr.index
        fdr.columns = corr.columns

        distance = np.maximum(0, 1 - corr.values)
        np.fill_diagonal(distance, 0)

        linkage_matrix = linkage(
            squareform((distance + distance.T) / 2),
            method="average",
        )

        order = dendrogram(
            linkage_matrix, no_plot=True
        )["leaves"]

        corr = corr.iloc[order, order]
        fdr = fdr.iloc[order, order]
        annot = corr.copy().astype(object)

        for i in range(len(corr)):
            for j in range(len(corr)):
                if i == j:
                    annot.iloc[i, j] = "1.00"
                else:
                    annot.iloc[i, j] = (
                        f"{corr.iloc[i, j]:.2f}"
                        f"{stars(fdr.iloc[i, j])}"
                    )

        return corr, annot, linkage_matrix

    lv1, ann1, Z1 = prepare(lv1_corr, lv1_fdr)
    lv2, ann2, Z2 = prepare(lv2_corr, lv2_fdr)

    fig = plt.figure(figsize=(18, 8))
    grid = fig.add_gridspec(
        2, 6,
        width_ratios=[0.6, 4, 0.3, 0.6, 4, 0.18],
        height_ratios=[0.55, 4],
        wspace=0.05,
        hspace=0.05,
    )

    def draw(column, corr, annot, Z):
        ax_top = fig.add_subplot(grid[0, column + 1])
        ax_left = fig.add_subplot(grid[1, column])
        position = ax_left.get_position()

        ax_left.set_position([
            position.x0 - 0.035,
            position.y0,
            position.width,
            position.height,
        ])

        ax_heat = fig.add_subplot(grid[1, column + 1])

        dendrogram(
            Z,
            ax=ax_top,
            no_labels=True,
            color_threshold=0,
            above_threshold_color="black",
        )
        dendrogram(
            Z,
            ax=ax_left,
            orientation="left",
            no_labels=True,
            color_threshold=0,
            above_threshold_color="black",
        )

        for ax in [ax_top, ax_left]:
            for line in ax.collections:
                line.set_linewidth(0.8)
            ax.set_axis_off()

        sns.heatmap(
            corr,
            ax=ax_heat,
            annot=annot,
            fmt="",
            cmap="coolwarm",
            center=0,
            vmin=-1,
            vmax=1,
            square=True,
            linewidths=0.5,
            linecolor="white",
            cbar=False,
            annot_kws={
                "fontsize": 12,
                "fontweight": "bold",
            },
        )

        ax_heat.tick_params(
            axis="x", rotation=45, labelsize=12
        )
        ax_heat.tick_params(
            axis="y", rotation=0, labelsize=12
        )
        ax_heat.set_xlabel("")
        ax_heat.set_ylabel("")

    draw(0, lv1, ann1, Z1)
    draw(3, lv2, ann2, Z2)

    fig.text(
        0.08, 0.95, "A",
        fontsize=20, fontweight="bold",
        ha="left", va="top",
    )
    fig.text(
        0.105, 0.95, "LV1",
        fontsize=20, ha="left", va="top",
    )
    fig.text(
        0.48, 0.95, "B",
        fontsize=20, fontweight="bold",
        ha="left", va="top",
    )
    fig.text(
        0.505, 0.95, "LV2",
        fontsize=20, ha="left", va="top",
    )

    cax = fig.add_subplot(grid[1, 5])
    scalar = plt.cm.ScalarMappable(
        cmap="coolwarm",
        norm=plt.Normalize(-1, 1),
    )
    scalar.set_array([])

    colorbar = fig.colorbar(scalar, cax=cax)
    colorbar.set_label(
        "Pearson\ncorrelation (r)", fontsize=10
    )
    colorbar.ax.tick_params(labelsize=12)
    colorbar.outline.set_visible(False)

    save_plot(
        fig,
        outfile,
        "Figure 5: regional magnitude-profile similarity",
    )
    plt.close(fig)


# ============================================================
# 6. Figures 6/S1 — adapted annotated regional heatmaps
#    Source: network_vis.py
# ============================================================

def plot_factor_heatmap(
    lv,
    counts,
    value_dict,
    ranking_column,
    title,
    colorbar_label,
    outfile_suffix,
    ax=None,
    cbar=True,
    save=True,
):
    factors = FACTORS_BY_LV[lv]

    if counts.empty:
        if ax is None:
            _, ax = plt.subplots(figsize=(9, 4))
        ax.axis("off")
        ax.text(
            0.5, 0.5,
            "No regions meet the fixed CV-WSR criterion",
            ha="center",
            transform=ax.transAxes,
        )
        return pd.DataFrame()

    consensus = counts[
        counts["n_patterns"] >= MIN_BSR_RECURRENCE[lv]
    ].copy().sort_values(
        ranking_column, ascending=False
    )

    nonconsensus = []

    for recurrence in sorted(
        counts.loc[
            counts["n_patterns"] < MIN_BSR_RECURRENCE[lv],
            "n_patterns",
        ].unique(),
        reverse=True,
    ):
        nonconsensus.append(
            counts[
                counts["n_patterns"] == recurrence
            ].sort_values(
                ranking_column, ascending=False
            )
        )

    counts = pd.concat(
        [consensus] + nonconsensus,
        ignore_index=True,
    )

    values = []
    labels = []

    for _, row in counts.iterrows():
        region = row["region_name"]
        values.append([
            value_dict[region].get(factor, 0)
            for factor in factors
        ])

        labels.append(
            f"{prettify_structure_name(region)} "
            f"({int(row['n_patterns'])}/"
            f"{int(row['patterns_total'])})"
        )

    matrix = pd.DataFrame(
        values,
        index=labels,
        columns=[
            x.replace("_Years", "").replace("_effect", "")
            for x in factors
        ],
    )

    if "weight" in outfile_suffix.lower():
        matrix *= 10000

    if ax is None:
        _, ax = plt.subplots(
            figsize=(9, max(10, len(matrix) * 0.28))
        )

    sns.heatmap(
        matrix,
        ax=ax,
        cmap="plasma",
        vmin=0,
        vmax=SHARED_HEATMAP_VMAX,
        annot=True,
        fmt=".1f",
        annot_kws={
            "fontsize": 12,
            "fontweight": "bold",
        },
        linewidths=0.3,
        linecolor="gray",
        cbar=cbar,
        cbar_kws=(
            {"label": colorbar_label}
            if cbar else None
        ),
    )

    divider = np.sum(
        counts["n_patterns"] >= MIN_BSR_RECURRENCE[lv]
    )
    ax.axhline(
        divider, color="white", linewidth=2
    )

    ax.set_title(
        title, fontsize=16, fontweight="bold"
    )
    ax.set_xlabel("Factor")
    ax.set_ylabel("Region")
    ax.tick_params(axis="x", rotation=45)

    return matrix


def plot_factor_heatmap_combined(
    lv1_counts,
    lv1_values,
    lv2_counts,
    lv2_values,
    ranking_column,
    title,
    colorbar_label,
    outfile_suffix,
):
    global SHARED_HEATMAP_VMAX

    multiplier = (
        10000 if "weight" in outfile_suffix.lower() else 1
    )

    SHARED_HEATMAP_VMAX = max(
        1e-8,
        max(
            value * multiplier
            for store in [lv1_values, lv2_values]
            for row in store.values()
            for value in row.values()
        ),
    )

    fig, axes = plt.subplots(
        1, 2,
        figsize=(
            18,
            max(
                4,
                max(len(lv1_counts), len(lv2_counts)) * 0.28,
            ),
        ),
        constrained_layout=True,
    )

    plot_factor_heatmap(
        "LV1", lv1_counts, lv1_values,
        ranking_column, "", colorbar_label,
        outfile_suffix,
        ax=axes[0], cbar=False, save=False,
    )
    plot_factor_heatmap(
        "LV2", lv2_counts, lv2_values,
        ranking_column, "", colorbar_label,
        outfile_suffix,
        ax=axes[1], cbar=True, save=False,
    )

    axes[0].set_title("")
    axes[1].set_title("")

    for x, letter, lv in [
        (0.02, "A", "LV1"),
        (0.52, "B", "LV2"),
    ]:
        fig.text(
            x, 1.02, letter,
            fontsize=18, fontweight="bold",
            ha="left", va="top",
        )
        fig.text(
            x + 0.025, 1.02, lv,
            fontsize=18, ha="left", va="top",
        )

    save_plot(
        fig,
        OUTPUT_DIR / f"LV1_LV2_{outfile_suffix}.png",
        (
            "Figure S1"
            if "stability" in outfile_suffix
            else "Figure 6"
        ),
    )
    plt.close(fig)


# ============================================================
# 7. Figure 7 — adapted consensus atlas-map layout
#    Source: network_vis.py
# ============================================================

def match_regions_to_atlas(selected_regions, region_masks):
    norm_to_atlas = {
        normalize_name(region): region
        for region in region_masks
    }
    mapping = {}
    unmatched = []

    for region in selected_regions:
        alias = REGION_NAME_ALIASES.get(region, region)
        normalized = normalize_name(alias)

        if normalized in norm_to_atlas:
            mapping[region] = norm_to_atlas[normalized]
        else:
            unmatched.append(region)

    if unmatched:
        raise ValueError(
            "Could not match regions to atlas Level_4 names:\n"
            + "\n".join(f"  - {r}" for r in unmatched)
            + "\nInspect the shared key and atlas definitions."
        )

    return mapping


def orient_slice(data, index):
    if SLICE_ORIENTATION == "coronal":
        return np.rot90(data[index, :, :], 3)
    if SLICE_ORIENTATION == "sagittal":
        return data[:, index, :].T
    if SLICE_ORIENTATION == "axial":
        return data[:, :, index].T

    raise ValueError(
        "SLICE_ORIENTATION must be coronal, sagittal or axial"
    )


def plot_shared_regions_map_combined(
    lv1_counts,
    lv2_counts,
    atlas,
    background,
    region_masks,
    ranking_column,
    colorbar_label,
    outfile_prefix,
    scale_factor=1,
):
    selected = {}

    for lv, counts in zip(
        ["LV1", "LV2"],
        [lv1_counts, lv2_counts],
    ):
        frame = counts[
            counts["n_patterns"] >= MIN_BSR_RECURRENCE[lv]
        ].copy()

        frame = frame.sort_values(
            ranking_column, ascending=False
        )
        frame[ranking_column] *= scale_factor
        selected[lv] = frame

    vmin = min(
        selected["LV1"][ranking_column].min(),
        selected["LV2"][ranking_column].min(),
    )
    vmax = max(
        selected["LV1"][ranking_column].max(),
        selected["LV2"][ranking_column].max(),
    )

    normalization = Normalize(vmin=vmin, vmax=vmax)
    cmap = plt.cm.plasma

    nrows = N_ROWS
    ncols = int(np.ceil(N_SLICES / nrows))

    fig = plt.figure(
        figsize=(2 * 4 * ncols + 4, 4 * nrows)
    )
    outer = fig.add_gridspec(
        1, 2,
        width_ratios=[1, 1],
        wspace=0.55,
    )

    for panel, lv in enumerate(["LV1", "LV2"]):
        inner = outer[panel].subgridspec(
            nrows, ncols
        )

        mapping = match_regions_to_atlas(
            selected[lv]["region_name"].tolist(),
            region_masks,
        )

        atlas_region_names = [
            mapping[region]
            for region in selected[lv]["region_name"]
        ]

        region_to_color = {}

        for _, row in selected[lv].iterrows():
            region_to_color[mapping[row["region_name"]]] = (
                cmap(normalization(row[ranking_column]))
            )

        handles = []

        for rank, (_, row) in enumerate(
            selected[lv].iterrows(),
            start=1,
        ):
            atlas_region = mapping[row["region_name"]]
            label = (
                f"#{rank} "
                f"{prettify_structure_name(row['region_name'])}\n"
                f"{int(row['n_patterns'])}/"
                f"{int(row['patterns_total'])}"
            )
            handles.append(Line2D(
                [0], [0],
                color=region_to_color[atlas_region],
                lw=4,
                label=label,
            ))

        if USE_FIXED_SLICES:
            slices = np.linspace(
                FIXED_SLICE_START,
                FIXED_SLICE_END,
                N_SLICES,
            ).astype(int)[::-1]
        else:
            slices = choose_slices(
                atlas,
                [
                    region_masks[region]
                    for region in atlas_region_names
                ],
            )

        first_ax = None

        for i, index in enumerate(slices):
            ax = fig.add_subplot(
                inner[i // ncols, i % ncols]
            )

            if first_ax is None:
                first_ax = ax

            background_slice = orient_slice(
                background, index
            )

            ax.imshow(
                background_slice,
                cmap="gray",
                origin="lower",
                vmin=np.percentile(background_slice, 2),
                vmax=np.percentile(background_slice, 99),
            )

            for region_mask in region_masks.values():
                region_slice = orient_slice(
                    region_mask, index
                )
                if np.any(region_slice):
                    ax.contour(
                        region_slice.astype(float),
                        levels=[0.5],
                        colors="white",
                        linewidths=0.4,
                    )

            for atlas_region in reversed(atlas_region_names):
                region_slice = orient_slice(
                    region_masks[atlas_region], index
                )
                if not np.any(region_slice):
                    continue

                overlay = np.zeros(
                    (*region_slice.shape, 4)
                )
                color = region_to_color[atlas_region]

                overlay[..., 0] = color[0]
                overlay[..., 1] = color[1]
                overlay[..., 2] = color[2]
                overlay[..., 3] = (
                    region_slice.astype(float) * 0.65
                )

                ax.imshow(overlay, origin="lower")
                ax.contour(
                    region_slice.astype(float),
                    levels=[0.5],
                    colors="white",
                    linewidths=0.8,
                )

            ax.axis("off")

        first_ax.legend(
            handles=handles,
            loc="upper right",
            bbox_to_anchor=(-0.12, 0.7),
            frameon=False,
            title="Region recurrence",
            fontsize=16,
            title_fontsize=18,
            handlelength=2.5,
            borderaxespad=0,
        ).get_title().set_fontweight("bold")

        x = 0.02 if panel == 0 else 0.505

        fig.text(
            x, 0.975,
            "A" if lv == "LV1" else "B",
            fontsize=26,
            fontweight="bold",
            ha="left",
            va="top",
        )
        fig.text(
            x + 0.010, 0.975, lv,
            fontsize=24,
            ha="left",
            va="top",
        )

    scalar = plt.cm.ScalarMappable(
        cmap=cmap, norm=normalization
    )
    scalar.set_array([])

    cax = fig.add_axes([0.93, 0.20, 0.015, 0.60])
    colorbar = fig.colorbar(scalar, cax=cax)
    colorbar.set_label(
        colorbar_label, fontsize=12
    )

    save_plot(
        fig,
        OUTPUT_DIR / f"{outfile_prefix}_LV1_LV2.png",
        "Figure 7",
    )
    plt.close(fig)


# ============================================================
# 8. Regional summaries, recurrence and similarity
# ============================================================

def regional_summary(model):
    rows = []

    for factor in FACTORS:
        for lv, weights in (
            model["factors"][factor]["weights"].items()
        ):
            mean = weights.mean(axis=0)
            sd = weights.std(axis=0, ddof=1)
            ratio = mean / (sd + 1e-8)

            consistency = (
                np.sign(weights) == np.sign(mean)
            ).mean(axis=0)

            for i, name in enumerate(model["regions"]):
                rows.append({
                    "factor": factor,
                    "LV": lv,
                    "region_name": name,
                    "mean_weight": float(mean[i]),
                    "sample_sd": float(sd[i]),
                    "cv_wsr": float(ratio[i]),
                    "abs_cv_wsr": float(abs(ratio[i])),
                    "abs_mean_weight": float(abs(mean[i])),
                    "sign_consistency": float(consistency[i]),
                    "anatomical_display": (
                        not excluded_anatomy(name)
                    ),
                })

    return pd.DataFrame(rows)


def consensus_table(regional, lv, factors):
    rows = []

    part = regional[
        (regional.LV == lv)
        & regional.factor.isin(factors)
    ]

    for name, group in part.groupby(
        "region_name", sort=False
    ):
        if excluded_anatomy(name):
            continue

        if set(group.factor) != set(factors):
            raise ValueError(
                "Incomplete consensus factors"
            )

        hits = group[
            group.abs_cv_wsr >= BSR_THRESHOLD
        ]

        rows.append({
            "region_name": name,
            "display_name": prettify_structure_name(name),
            "n_patterns": len(hits),
            "patterns_total": len(factors),
            "factors": ";".join(sorted(hits.factor)),
            "consensus_abs_weight": float(
                group.abs_mean_weight.mean()
            ),
            "consensus_abs_bsr": float(
                group.abs_cv_wsr.mean()
            ),
            "cv_wsr_threshold": BSR_THRESHOLD,
            "consensus": (
                len(hits) >= MIN_BSR_RECURRENCE[lv]
            ),
        })

    return (
        pd.DataFrame(rows)
        .sort_values(
            ["consensus", "n_patterns", "consensus_abs_weight"],
            ascending=[False, False, False],
            kind="stable",
        )
        .reset_index(drop=True)
    )


def heatmap_counts(table, ranking):
    # Source displays regions meeting the stability criterion in at
    # least one model. Zero-recurrence rows remain in numeric exports.
    active = table[table.n_patterns > 0]

    return pd.concat([
        active[active.consensus].sort_values(
            ranking,
            ascending=False,
            kind="stable",
        ),
        active[~active.consensus].sort_values(
            ["n_patterns", ranking],
            ascending=[False, False],
            kind="stable",
        ),
    ], ignore_index=True)


def regional_plots(regional):
    counts = {}
    magnitudes = {}
    ratios = {}

    save_table(
        regional,
        "regional_weight_summary",
        "Figures 5–7, S1 and S4: all exported regions",
    )

    for lv in ["LV1", "LV2"]:
        table = consensus_table(
            regional, lv, FACTORS_BY_LV[lv]
        )
        counts[lv] = table

        save_table(
            table,
            f"{lv}_consensus_and_recurrence",
            "Figures 6–7 and S1",
        )

        ordered = table.sort_values(
            "consensus_abs_weight",
            ascending=False,
            kind="stable",
        )
        save_table(
            ordered,
            f"{lv}_all_regions_ranked",
            "Optional shared regional ordering input",
        )

        for column, stem, store in [
            ("abs_mean_weight", "contribution", magnitudes),
            ("abs_cv_wsr", "cv_wsr", ratios),
        ]:
            matrix = (
                regional[regional.LV == lv]
                .pivot(
                    index="region_name",
                    columns="factor",
                    values=column,
                )
            )

            ranking = (
                "consensus_abs_weight"
                if stem == "contribution"
                else "consensus_abs_bsr"
            )

            selected = matrix.loc[
                heatmap_counts(table, ranking).region_name,
                FACTORS_BY_LV[lv],
            ]

            exported = selected.copy()
            exported.insert(
                0, "region_name", exported.index
            )
            save_table(
                exported.reset_index(drop=True),
                f"{lv}_{stem}_heatmap_values",
                "Figure 6" if stem == "contribution" else "Figure S1",
            )

            store[lv] = matrix.to_dict(orient="index")

        if not table.consensus.any():
            WARNINGS.append(
                f"{lv}: no regions meet the fixed consensus "
                "criterion; no threshold was lowered."
            )

    save_table(
        consensus_table(regional, "LV1", FACTORS),
        "LV1_all_six_factor_consensus_sensitivity",
        "Descriptive sensitivity; 4/6 rather than main-figure 4/5",
    )

    plot_factor_heatmap_combined(
        heatmap_counts(
            counts["LV1"], "consensus_abs_weight"
        ),
        magnitudes["LV1"],
        heatmap_counts(
            counts["LV2"], "consensus_abs_weight"
        ),
        magnitudes["LV2"],
        "consensus_abs_weight",
        "Regional Latent Contributions",
        r"Mean Absolute Latent Weight ($\times10^{4}$)",
        "factor_weight_heatmap",
    )

    plot_factor_heatmap_combined(
        heatmap_counts(
            counts["LV1"], "consensus_abs_bsr"
        ),
        ratios["LV1"],
        heatmap_counts(
            counts["LV2"], "consensus_abs_bsr"
        ),
        ratios["LV2"],
        "consensus_abs_bsr",
        "Regional Cross-validation Weight Stability",
        "|CV-WSR|",
        "factor_stability_heatmap",
    )

    return counts


def similarity(model):
    correlations = {}
    adjusted = {}
    rows = []

    for lv in ["LV1", "LV2"]:
        # Keep all exported regional entries in this calculation.
        profiles = np.array([
            abs(
                model["factors"][factor]["weights"][lv]
                .mean(axis=0)
            )
            for factor in FACTORS
        ])

        if np.any(profiles.std(axis=1) <= 0):
            raise ValueError(
                "Undefined constant regional magnitude profile"
            )

        corr = np.eye(6)
        pairs = []

        for i in range(6):
            for j in range(i + 1, 6):
                r, pvalue = pearsonr(
                    profiles[i], profiles[j]
                )
                corr[i, j] = corr[j, i] = r
                pairs.append((i, j, r, pvalue))

        qvalues = bh([pair[3] for pair in pairs])
        q = np.ones((6, 6))

        for (i, j, r, pvalue), qvalue in zip(
            pairs, qvalues
        ):
            q[i, j] = q[j, i] = qvalue

            rows.append({
                "LV": lv,
                "factor_1": DISPLAY_NAMES[FACTORS[i]],
                "factor_2": DISPLAY_NAMES[FACTORS[j]],
                "n_regions": len(model["regions"]),
                "pearson_r": r,
                "raw_p_exploratory": pvalue,
                "bh_p_exploratory": qvalue,
                "significance_exploratory": stars(qvalue),
            })

        correlations[lv] = pd.DataFrame(
            corr, index=FACTORS, columns=FACTORS
        )
        adjusted[lv] = pd.DataFrame(
            q, index=FACTORS, columns=FACTORS
        )

    table = pd.DataFrame(rows)

    save_table(
        table,
        "appendix_S5_similarity",
        "Table S5 and Figure 5",
    )
    render_table(
        table,
        "Table S5. Regional magnitude-profile similarity "
        "(exploratory P/BH)",
        "appendix_S5_similarity",
        rows_per_page=15,
    )

    significance_heatmap_side_by_side(
        correlations["LV1"],
        adjusted["LV1"],
        correlations["LV2"],
        adjusted["LV2"],
        OUTPUT_DIR / "figure5_similarity.png",
    )


# ============================================================
# 9. Atlas inputs and slice-sized region masks
# ============================================================

class AtlasRegion:
    """Slice-indexable region mask, avoiding cached 3D masks."""

    def __init__(self, atlas, labels):
        self.atlas = atlas
        self.labels = labels

    def __getitem__(self, item):
        return np.isin(self.atlas[item], self.labels)


def choose_slices(atlas, selected_masks):
    labels = np.unique(np.concatenate([
        region.labels for region in selected_masks
    ]))

    profile = np.array([
        np.isin(slab, labels).sum()
        for slab in atlas
    ])
    candidates = np.flatnonzero(profile > 0)

    if len(candidates):
        return np.linspace(
            candidates.min(),
            candidates.max(),
            N_SLICES,
        ).astype(int)[::-1]

    return np.linspace(
        0, atlas.shape[0] - 1, N_SLICES
    ).astype(int)


def atlas_inputs(counts):
    atlas_img = nib.load(str(track(ATLAS_IMG)))
    background_img = nib.load(
        str(track(BACKGROUND_IMG))
    )

    if (
        atlas_img.shape != background_img.shape
        or not np.allclose(
            atlas_img.affine, background_img.affine
        )
    ):
        raise ValueError(
            "Atlas/background geometry mismatch"
        )

    values = atlas_img.get_fdata(caching="unchanged")

    if (
        values.ndim != 3
        or not np.isfinite(values).all()
        or not np.allclose(values, np.round(values))
    ):
        raise ValueError(
            "Atlas must contain finite integer labels in 3D"
        )

    atlas = np.round(values).astype(np.int32)
    del values

    background = background_img.get_fdata(
        caching="unchanged"
    )

    if not np.isfinite(background).all():
        raise ValueError("Nonfinite background")

    lookup = read_csv(ATLAS_CSV)
    lookup.columns = lookup.columns.str.strip()
    lookup = (
        lookup[["index2", "Level_4"]]
        .dropna()
        .copy()
    )
    lookup["index2"] = lookup.index2.astype(int)

    if lookup.index2.duplicated().any():
        raise ValueError("Duplicate atlas indices")

    if set(np.unique(atlas)) - set(lookup.index2) - {0}:
        raise ValueError("Unmapped atlas indices")

    masks = {
        name: AtlasRegion(
            atlas, part.index2.to_numpy()
        )
        for name, part in lookup.groupby(
            "Level_4", sort=False
        )
    }

    for lv, table in counts.items():
        selected = table[table.consensus]
        mapping = match_regions_to_atlas(
            selected.region_name, masks
        )

        for name in selected.region_name:
            if not np.isin(
                atlas, masks[mapping[name]].labels
            ).any():
                raise ValueError(
                    f"Empty selected atlas region: {name}"
                )

    axis = {
        "coronal": 0,
        "sagittal": 1,
        "axial": 2,
    }[SLICE_ORIENTATION]

    if (
        USE_FIXED_SLICES
        and not (
            0 <= FIXED_SLICE_START
            <= FIXED_SLICE_END
            < atlas.shape[axis]
        )
    ):
        raise ValueError(
            "Fixed source slices 40–340 are out of bounds. "
            "Inspect geometry; do not silently replace coordinates."
        )

    return atlas, background, masks


def anatomical_plot(counts):
    atlas, background, masks = atlas_inputs(counts)

    if all(
        counts[lv].consensus.any()
        for lv in ["LV1", "LV2"]
    ):
        plot_shared_regions_map_combined(
            counts["LV1"],
            counts["LV2"],
            atlas,
            background,
            masks,
            "consensus_abs_weight",
            r"Mean Absolute Latent Weight ($\times10^{4}$)",
            "weightmap",
            10000,
        )

    else:
        # Do not lower thresholds if a consensus set is empty.
        fig, axes = plt.subplots(
            1, 2, figsize=(18, 8)
        )
        union = pd.concat([
            table[table.consensus]
            for table in counts.values()
        ])

        vmax = (
            max(
                1e-8,
                float(
                    union.consensus_abs_weight.max()
                    * 10000
                ),
            )
            if len(union)
            else 1
        )

        for ax, lv in zip(axes, ["LV1", "LV2"]):
            index = (
                (FIXED_SLICE_START + FIXED_SLICE_END) // 2
                if USE_FIXED_SLICES
                else atlas.shape[0] // 2
            )

            ax.imshow(
                orient_slice(background, index),
                cmap="gray",
                origin="lower",
            )
            ax.axis("off")
            ax.set_title(lv)

            selected = counts[lv][counts[lv].consensus]

            if selected.empty:
                ax.text(
                    0.5, 0.05,
                    "No regions meet the fixed consensus criterion",
                    transform=ax.transAxes,
                    ha="center",
                )
            else:
                overlay = np.full(
                    orient_slice(atlas, index).shape,
                    np.nan,
                )

                for _, row in selected.iterrows():
                    mapping = match_regions_to_atlas(
                        [row.region_name], masks
                    )
                    region_slice = orient_slice(
                        masks[mapping[row.region_name]],
                        index,
                    )
                    overlay[region_slice] = (
                        row.consensus_abs_weight * 10000
                    )

                ax.imshow(
                    np.ma.masked_invalid(overlay),
                    cmap="plasma",
                    vmin=0,
                    vmax=vmax,
                    origin="lower",
                    alpha=0.65,
                )

        save_plot(
            fig,
            OUTPUT_DIR / "weightmap_LV1_LV2.png",
            "Figure 7: explicitly labeled empty-consensus fallback",
        )
        plt.close(fig)

        WARNINGS.append(
            "Figure 7 uses an explicitly labeled fallback because "
            "at least one consensus is empty."
        )

    del atlas, background, masks


# ============================================================
# 10. Appendix tables
# ============================================================

def render_table(
    frame, title, stem, rows_per_page=12
):
    """Readable paginated PDF/PNG tables; CSV retains exact values."""
    import textwrap
    from matplotlib.backends.backend_pdf import PdfPages

    pdf_path = OUTPUT_DIR / f"{stem}.pdf"

    with PdfPages(pdf_path) as pdf:
        for page, start in enumerate(
            range(0, len(frame), rows_per_page),
            start=1,
        ):
            part = frame.iloc[start:start + rows_per_page]
            cells = []

            for _, row in part.iterrows():
                displayed = []

                for value in row:
                    if isinstance(
                        value, (float, np.floating)
                    ):
                        displayed.append(
                            f"{value:.4g}"
                            if np.isfinite(value)
                            else "Unavailable"
                        )
                    else:
                        width = (
                            95 if len(frame.columns) <= 3 else 25
                        )
                        displayed.append(
                            "\n".join(
                                textwrap.wrap(str(value), width)
                            )
                        )

                cells.append(displayed)

            heights = [
                max(
                    str(cell).count("\n") + 1
                    for cell in row
                )
                for row in cells
            ]
            height = max(
                3, 2 + 0.24 * sum(heights)
            )

            fig, ax = plt.subplots(
                figsize=(18, height)
            )
            ax.axis("off")
            ax.set_title(
                f"{title}\nPage {page}",
                loc="left",
                fontsize=12,
                pad=15,
            )

            widths = (
                [0.2, 0.8]
                if len(frame.columns) == 2
                else None
            )

            artist = ax.table(
                cellText=cells,
                colLabels=frame.columns,
                cellLoc="left",
                loc="center",
                colWidths=widths,
            )
            artist.auto_set_font_size(False)
            artist.set_fontsize(8)

            denominator = (
                sum(heights)
                + len(heights) * 0.5
                + 1.5
            )

            for (row, column), cell in (
                artist.get_celld().items()
            ):
                cell.set_edgecolor(".7")
                cell.set_linewidth(0.4)

                cell.set_height(
                    (
                        1.5
                        if row == 0
                        else heights[row - 1] + 0.5
                    ) / denominator
                )

                if row == 0:
                    cell.set_facecolor(".94")
                    cell.set_text_props(weight="bold")

            pdf.savefig(fig, bbox_inches="tight")

            path = OUTPUT_DIR / f"{stem}_page{page}.png"
            fig.savefig(
                path,
                dpi=min(DPI, 300),
                bbox_inches="tight",
            )
            OUTPUTS[path.name] = title
            plt.close(fig)

    OUTPUTS[pdf_path.name] = title


def performance_tables(models, regional, permutations):
    all_rows = []

    for count in [2, 1, 3]:
        if count not in models:
            continue

        table = models[count]["performance"].copy()

        for lv in ["LV1", "LV2"]:
            store = (
                regional
                if count == 2
                else regional_summary(models[count])
            )

            means = (
                store[store.LV == lv]
                .groupby("factor")
                .abs_cv_wsr.mean()
            )
            table[f"mean_abs_cv_wsr_{lv}"] = (
                table.factor.map(means)
            )

        if count == 2:
            table = table.merge(
                permutations,
                on="factor",
                how="left",
                validate="one_to_one",
            )
        else:
            for column in [
                "p_perm",
                "q_six_factor",
                "n_perm",
                "null_mean_q2",
                "null_sd_q2",
            ]:
                table[column] = np.nan

        table["interval_type"] = (
            f"{N_BOOT} fixed prediction-pair resamples; "
            "no refitting"
        )
        all_rows.append(table)

        displayed = pd.DataFrame({
            "Factor": table.factor.map(DISPLAY_NAMES),
            "Partial Q² (primary)": table.cv_q2,
            "Mouse-averaged R²": table.cv_r2,
            "Pearson r": table.pearson_r,
            "95% interval (secondary R²)": [
                f"{low:.3f} to {high:.3f}"
                for low, high in zip(
                    table.r2_ci_low,
                    table.r2_ci_high,
                )
            ],
            "Mean |CV-WSR| LV1": table.mean_abs_cv_wsr_LV1,
            "Mean |CV-WSR| LV2": table.mean_abs_cv_wsr_LV2,
            "Null mean Q²": table.null_mean_q2,
            "Null SD Q²": table.null_sd_q2,
            "Pperm": table.p_perm,
            "q (six factors)": table.q_six_factor,
            "Null draws": table.n_perm,
        })

        panel = {2: "A", 1: "B", 3: "C"}[count]

        render_table(
            displayed,
            f"Table S4{panel}. Matched {count}-component model; "
            "fixed-pair intervals",
            f"appendix_S4{panel}_performance",
            6,
        )

    save_table(
        pd.concat(all_rows, ignore_index=True),
        "appendix_S4_performance",
        "Table S4: full-precision values",
    )


def anatomy_table():
    key = REGION_DISPLAY.reset_index(drop=True)

    if "structures_encompassed" not in key:
        raise ValueError(
            "Table S6 requires structures_encompassed "
            "in the shared key."
        )

    present = (
        key.structures_encompassed
        .fillna("")
        .str.strip()
        .ne("")
    )

    if "structures_table_order" in key:
        key = key.sort_values(
            "structures_table_order",
            kind="stable",
        )
        present = (
            key.structures_encompassed
            .fillna("")
            .str.strip()
            .ne("")
        )

    table = key.loc[
        present,
        ["display_name", "structures_encompassed"],
    ].copy()

    table.columns = [
        "Display name", "Structures encompassed"
    ]

    if table.empty:
        raise ValueError(
            "No manuscript structure descriptions supplied "
            "for Table S6"
        )

    save_table(
        table,
        "appendix_S6_anatomical_key",
        "Table S6: supplied manuscript anatomical descriptions",
    )
    render_table(
        table,
        "Table S6. Anatomical display names and constituent structures",
        "appendix_S6_anatomical_key",
        5,
    )

    missing = key.loc[
        ~present, "display_name"
    ].tolist()

    if missing:
        WARNINGS.append(
            "Table S6 retains supplied manuscript descriptions "
            "only; descriptions not supplied for: "
            + ", ".join(missing)
        )


# ============================================================
# 11. Figure S2 — age-associated whole-data score correlations
#     Source: AS_PLS_directional_heatmap.py
# ============================================================

def age_associations(model, ids):
    scores = read_csv(
        RESULTS_DIR / "Age_Years/lv_scores.csv",
        dtype={"ID": str},
    )

    if (
        scores.ID.duplicated().any()
        or set(scores.ID) != set(ids)
    ):
        raise ValueError(
            "Age-score IDs differ from cohort"
        )

    scores = (
        scores.set_index("ID")
        .loc[ids]
        .reset_index()
    )
    audit = read_csv(
        RESULTS_DIR / "Age_Years/lv_alignment_audit.csv"
    )
    values = model["values"].set_index("ID").loc[ids]

    if not np.allclose(
        scores.factor_value, values.Age_Years
    ):
        raise ValueError(
            "Age score/factor metadata mismatch"
        )

    rows = []
    age_r = {}

    for lv in ["LV1", "LV2"]:
        selected_audit = audit[audit.LV == lv]

        if (
            len(selected_audit) != 1
            or selected_audit[
                "positive_direction"
            ].iloc[0] != "higher raw factor value"
        ):
            raise ValueError(
                "Unexpected saved score orientation"
            )

        score = scores[f"{lv}_brain"].to_numpy(float)

        if (
            not np.isfinite(score).all()
            or np.std(score) <= 0
        ):
            raise ValueError("Invalid age scores")

        age_r[lv] = float(
            pearsonr(values.Age_Years, score).statistic
        )

        if age_r[lv] < -1e-8:
            raise ValueError(
                "Saved age axis is not oriented toward older age"
            )

        for factor in FACTORS:
            r, p = pearsonr(values[factor], score)
            rows.append({
                "factor": factor,
                "LV": lv,
                "pearson_r": r,
                "raw_p_exploratory": p,
                "n": len(ids),
                "score_type": "whole-data in-sample",
                "positive_axis": "older age",
            })

    table = pd.DataFrame(rows)

    save_table(
        table,
        "age_score_associations",
        "Figure S2: descriptive in-sample associations",
    )

    selected = ["APOE4", "APOE2", "HN_effect"]

    heat = table.pivot(
        index="factor",
        columns="LV",
        values="pearson_r",
    ).loc[selected, ["LV1", "LV2"]]

    pvalues = table.pivot(
        index="factor",
        columns="LV",
        values="raw_p_exploratory",
    ).loc[selected, ["LV1", "LV2"]]

    annotations = heat.copy().astype(object)

    for i in range(3):
        for j in range(2):
            annotations.iloc[i, j] = (
                f"{heat.iloc[i, j]:.2f}"
                f"{stars(pvalues.iloc[i, j])}"
            )

    heat.index = [
        DISPLAY_NAMES[factor] for factor in selected
    ]

    fig = plt.figure(figsize=(10.5, 9.5))
    grid = fig.add_gridspec(
        2, 1,
        height_ratios=[4.2, 1.0],
        hspace=0.25,
    )
    ax = fig.add_subplot(grid[0])

    sns.heatmap(
        heat,
        ax=ax,
        cmap="coolwarm",
        center=0,
        vmin=-1,
        vmax=1,
        annot=annotations,
        fmt="",
        linewidths=0.75,
        linecolor="white",
        square=False,
        annot_kws={
            "fontsize": 10,
            "fontweight": "bold",
        },
        cbar_kws={"label": "Correlation (r)"},
    )

    ax.set_title(
        "APOE Genotype and HN Associations with\n"
        "Age-Associated Latent Brain Scores",
        fontsize=16,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel(
        "Age-derived latent brain score",
        fontsize=13,
    )
    ax.set_ylabel("")
    ax.set_xticklabels([
        f"LV1\n(r = {age_r['LV1']:.2f})",
        f"LV2\n(r = {age_r['LV2']:.2f})",
    ])
    ax.tick_params(axis="both", labelsize=12)

    text_ax = fig.add_subplot(grid[1])
    text_ax.axis("off")
    text_ax.text(
        0.5, 0.5,
        "Column labels show the correlation between age and each "
        "whole-data age-model brain score.\n\n"
        "Cells show descriptive factor–score correlations; scores "
        "are in-sample, not held-out predictions.\n\n"
        "* p<0.05   ** p<0.01   *** p<0.001 "
        "(unadjusted, exploratory)",
        ha="center",
        va="center",
        fontsize=7,
    )

    fig.subplots_adjust(
        top=0.88,
        bottom=0.12,
        left=0.16,
        right=0.88,
        hspace=0.35,
    )

    save_plot(
        fig,
        OUTPUT_DIR / "figureS2_age_score_associations.png",
        "Figure S2",
    )
    plt.close(fig)


# ============================================================
# 12. Matched component sensitivity
# ============================================================

def sensitivity(models):
    primary = models[2]
    rows = []

    for count, model in sorted(models.items()):
        if model["regions"] != primary["regions"]:
            raise ValueError(
                "Sensitivity regional universe mismatch"
            )

        if not np.allclose(
            model["values"][FACTORS],
            primary["values"][FACTORS],
        ):
            raise ValueError(
                "Sensitivity factor-value mismatch"
            )

        for factor in FACTORS:
            reference = (
                primary["factors"][factor]["predictions"]
                .sort_values(["repeat", "subject_idx"])
                .reset_index(drop=True)
            )
            predictions = (
                model["factors"][factor]["predictions"]
                .sort_values(["repeat", "subject_idx"])
                .reset_index(drop=True)
            )

            if (
                not predictions[
                    ["subject_id", "repeat", "fold"]
                ].equals(
                    reference[
                        ["subject_id", "repeat", "fold"]
                    ]
                )
                or not np.allclose(
                    predictions.y_true_resid,
                    reference.y_true_resid,
                )
            ):
                raise ValueError(
                    f"Unmatched sensitivity folds/targets: {factor}"
                )

            stats = model["factors"][factor]["stats"]
            baseline = primary["factors"][factor]["stats"]

            rows.append({
                "factor": factor,
                "components": count,
                **stats,
                "delta_q2_vs_two": stats["cv_q2"] - baseline["cv_q2"],
                "delta_r2_vs_two": (
                    stats["cv_r2"] - baseline["cv_r2"]
                ),
                "delta_rmse_vs_two": (
                    stats["rmse"] - baseline["rmse"]
                ),
            })

    table = pd.DataFrame(rows)

    baseline_rmse = (
        table[table.components == 2]
        .set_index("factor")
        .rmse
    )
    if (baseline_rmse <= 0).any():
        raise ValueError(
            "Relative RMSE requires positive primary-model RMSE"
        )

    table["rmse_relative_to_two"] = (
        table.rmse / table.factor.map(baseline_rmse)
    )

    save_table(
        table,
        "matched_component_sensitivity",
        "New descriptive sensitivity supplement",
    )

    provided = (
        RESULTS_BASE / "PLS_matched_component_performance.csv"
    )

    if provided.exists():
        saved = read_csv(provided)
        metrics = ["cv_q2", "cv_r2", "pearson_r", "rmse", "mae"]

        for _, row in table.iterrows():
            match = saved[
                (saved.factor == row.factor)
                & (saved.components == row.components)
            ]

            if (
                len(match) != 1
                or not np.allclose(
                    match[metrics].to_numpy(float),
                    row[metrics].to_numpy(float),
                )
            ):
                raise ValueError(
                    "Saved matched-component performance "
                    "summary differs"
                )

    fig, axes = plt.subplots(
        1, 2,
        figsize=(15, 6),
        constrained_layout=True,
    )

    for factor, part in table.groupby(
        "factor", sort=False
    ):
        for ax, metric, label in zip(
            axes,
            ["cv_q2", "rmse_relative_to_two"],
            ["Partial Q²", "RMSE / two-component RMSE"],
        ):
            ax.plot(
                part.components,
                part[metric],
                marker="o",
                label=DISPLAY_NAMES[factor],
            )
            ax.set_xticks([1, 2, 3])
            ax.set_xlabel("PLS components")
            ax.set_ylabel(label)
            ax.axvline(
                2, color=".6", linestyle=":", linewidth=1
            )

    axes[0].legend(fontsize=10)
    axes[0].axhline(0, color=".6", linewidth=1)

    fig.suptitle(
        "Matched component sensitivity: descriptive comparison"
    )

    save_plot(
        fig,
        OUTPUT_DIR / "component_sensitivity.png",
        "New sensitivity supplement; final number pending",
    )
    plt.close(fig)


# ============================================================
# 13. Execute validated figure generation
# ============================================================

def main():
    global COHORT_CSV, REGION_KEY, RESULTS_BASE
    global RESULTS_DIR, OUTPUT_DIR, DPI, N_BOOT
    global REGION_DISPLAY, PERMUTATIONS, USE_FIXED_SLICES

    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument(
        "--cohort", type=Path, default=COHORT_CSV
    )
    parser.add_argument(
        "--region-key", type=Path, default=REGION_KEY
    )
    parser.add_argument(
        "--results-base", type=Path, default=RESULTS_BASE
    )
    parser.add_argument(
        "--output", type=Path, default=None
    )
    parser.add_argument(
        "--dpi", type=int, default=DPI
    )
    parser.add_argument(
        "--require-permutations",
        action="store_true", default=True,
        help="Require all six completed primary-factor nulls.",
    )
    parser.add_argument(
        "--skip-sensitivity",
        action="store_true",
        help=(
            "Primary-only figures when matched sensitivity "
            "fits are not complete."
        ),
    )

    args = parser.parse_args()

    COHORT_CSV = args.cohort.resolve()
    REGION_KEY = args.region_key.resolve()
    RESULTS_BASE = args.results_base.resolve()
    RESULTS_DIR = RESULTS_BASE / "PLS_LV1_LV2"

    OUTPUT_DIR = (
        args.output.resolve()
        if args.output
        else RESULTS_BASE / "PLS_figures"
    )

    if args.dpi < 1:
        parser.error("--dpi must be positive")
    DPI = args.dpi

    workflow = read_json(RESULTS_BASE / "WORKFLOW_COMPLETE.json")
    if workflow.get("status") != "complete" or workflow.get("statistic") != "pooled-held-out-partial-q2-v1":
        raise RuntimeError("Run is not complete for Q²; inspect analysis/merge logs first.")

    cohort = read_csv(
        COHORT_CSV, dtype={"ID": str}
    )
    if "ID" not in cohort:
        raise ValueError("Cohort requires ID")

    ids = cohort.ID.str.strip().tolist()

    if (
        len(ids) != EXPECTED_N
        or len(set(ids)) != EXPECTED_N
        or not all(
            isinstance(identifier, str)
            and re.fullmatch(r"N\d+", identifier)
            for identifier in ids
        )
    ):
        raise ValueError(
            "Invalid 164-mouse cohort"
        )

    key = read_csv(REGION_KEY, dtype=str)

    for column in [
        "atlas_region",
        "display_name",
        "anatomical_group",
    ]:
        if (
            column not in key
            or key[column].isna().any()
            or key[column].str.strip().eq("").any()
        ):
            raise ValueError(
                f"Invalid region-key column: {column}"
            )
        key[column] = key[column].str.strip()

    key["key"] = key.atlas_region.map(normalize_name)
    if key.key.duplicated().any():
        raise ValueError(
            "Duplicate normalized display keys"
        )

    REGION_DISPLAY = key.set_index("key")

    if "structures_encompassed" not in key:
        raise ValueError(
            "Use the supplied expanded shared key for Table S6"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    lock = OUTPUT_DIR / ".AS_PLS_figures.lock"
    try:
        descriptor = os.open(
            lock,
            os.O_CREAT | os.O_EXCL | os.O_WRONLY,
        )
    except FileExistsError:
        raise RuntimeError(
            "Another figure run is active, or a stale "
            "figure lock requires inspection"
        )
    os.close(descriptor)

    try:
        marker = OUTPUT_DIR / "figures_complete.json"
        marker.unlink(missing_ok=True)

        log("Validating primary two-component outputs")
        primary = load_component(
            RESULTS_DIR, 2, ids
        )
        models = {2: primary}

        if not args.skip_sensitivity:
            for count in [1, 3]:
                log(
                    f"Validating matched {count}-component outputs"
                )
                models[count] = load_component(
                    RESULTS_BASE
                    / "PLS_component_sensitivity"
                    / f"components_{count}",
                    count,
                    ids,
                    primary["contract"]["identity"],
                )

        for name in primary["regions"]:
            if not excluded_anatomy(name):
                prettify_structure_name(name)

        if workflow["identity"] != primary["contract"]["identity"]:
            raise ValueError("Workflow identity differs from primary fits")
        permutations = load_permutations(
            primary, args.require_permutations
        )
        if not permutations.n_perm.eq(workflow["permutations_per_factor"]).all():
            raise ValueError("Permutation totals differ from completed workflow")
        PERMUTATIONS = (
            permutations.set_index("factor")
            .to_dict(orient="index")
        )

        regional = regional_summary(primary)

        universe = pd.DataFrame({
            "region_name": primary["regions"]
        })
        universe["in_similarity"] = True
        universe["in_anatomical_display"] = (
            ~universe.region_name.map(excluded_anatomy)
        )

        save_table(
            universe,
            "regional_universe",
            "Figure 5 numerical universe versus "
            "Figures 6–7/S1 display universe",
        )
        save_table(
            permutations,
            "primary_permutation_summary",
            "Figure 4 and Table S4; recomputed from saved null draws",
        )

        log("Rendering Figure 4")
        prediction_panel(
            {
                factor: primary["factors"][factor]["average"]
                for factor in FACTORS
            },
            {
                factor: primary["factors"][factor]["stats"]
                for factor in FACTORS
            },
            OUTPUT_DIR / "figure4_prediction_panel.png",
        )

        log("Rendering Figure 5 and Table S5")
        similarity(primary)

        log("Rendering Figure 6 and Figure S1")
        counts = regional_plots(regional)

        log("Rendering Figure 7")
        anatomical_plot(counts)

        log("Rendering Tables S4 and S6")
        performance_tables(
            models, regional, permutations
        )
        anatomy_table()

        log("Rendering Figure S2")
        age_associations(primary, ids)

        if not args.skip_sensitivity:
            log("Rendering matched component sensitivity")
            sensitivity(models)
        else:
            WARNINGS.append(
                "Sensitivity explicitly skipped; Tables S4B/C "
                "and sensitivity figure are not generated "
                "in this run."
            )

        manifest = {
            "figures_script_sha256": file_hash(__file__),
            "analysis_identity": (
                primary["contract"]["identity"]
            ),
            "n_mice": len(ids),
            "folds": 5,
            "repeats": 4,
            "inputs_sha256": INPUTS,
            "outputs": OUTPUTS,
            "warnings": WARNINGS,
            "display_changes": STYLE_CHANGES,
            "source_scripts": {
                "Figure 4": (
                    "AS_PLS_validation.py: prediction_panel"
                ),
                "Figure 5": (
                    "AS_PLS_corr_matrix.py: "
                    "significance_heatmap_side_by_side"
                ),
                "Figures 6/7/S1": (
                    "network_vis.py: plot_factor_heatmap*, "
                    "plot_shared_regions_map_combined"
                ),
                "Figure S2": (
                    "AS_PLS_directional_heatmap.py: "
                    "publication-figure section"
                ),
            },
            "consensus_factors": FACTORS_BY_LV,
            "recurrence_threshold": MIN_BSR_RECURRENCE,
            "cv_wsr_threshold": BSR_THRESHOLD,
            "similarity_region_count": len(
                primary["regions"]
            ),
            "fixed_slices": [
                FIXED_SLICE_START,
                FIXED_SLICE_END,
                N_SLICES,
            ],
            "bootstrap_draws": N_BOOT,
            "bootstrap_type": (
                "fixed prediction-pair percentile, no refitting"
            ),
            "sensitivity": (
                "skipped"
                if args.skip_sensitivity
                else "matched descriptive 1/2/3 components"
            ),
            "completed_at": time.strftime(
                "%Y-%m-%d %H:%M:%S"
            ),
        }

        (OUTPUT_DIR / "output_manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n"
        )

        marker.write_text(
            json.dumps({
                "status": "complete",
                "analysis_identity": (
                    primary["contract"]["identity"]
                ),
                "output_files": list(OUTPUTS),
                "warnings": WARNINGS,
            }, indent=2) + "\n"
        )

        for warning in WARNINGS:
            log("NOTE: " + warning)

        log(f"COMPLETE: {OUTPUT_DIR}")

    finally:
        lock.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
