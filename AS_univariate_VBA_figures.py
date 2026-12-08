#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Generate univariate VBA figures and appendix calculation tables.

Required analysis outputs
-------------------------
FDR-thresholded z maps and animal lists produced by
AS_univariate_VBA_main.py.

Regional summaries
------------------
Within each anatomical region, positive voxels are defined as z > 1
and negative voxels as z < -1 in the FDR-thresholded z map.

The displayed regional score is:

    mean_positive_z * positive_voxel_percentage
    + mean_negative_z * negative_voxel_percentage

Percentages use the full atlas-region voxel count and range from
0 to 100. Calculations retain full precision; appendix text is rounded
for display.

These are descriptive summaries of voxelwise inference, not additional
regional significance tests. This script does not fit statistical models
or perform additional FDR correction.

Figure organization
-------------------
Region names and anatomical groups come from region_display_key.csv.
The organizing LV1/LV2 files determine region order only. Their values
are not used to calculate univariate effects.

Brain display
-------------
Main effects:
    Absolute FA and Jacobian z magnitudes, with overlap shown separately.

Interactions:
    Signed z scores.

Brain maps are loaded as needed rather than retaining all input volumes.
Temporary disk storage is used to calculate display percentiles without
concatenating all volumes in RAM. Temporary files are removed afterward.

Execution
---------
Both sections:
    python3 AS_univariate_VBA_figures.py

Main effects only:
    python3 AS_univariate_VBA_figures.py --section main

Interactions only:
    python3 AS_univariate_VBA_figures.py --section interactions
"""

from pathlib import Path
import argparse
import json
import re
import tempfile

import numpy as np
import pandas as pd
import nibabel as nib

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, LinearSegmentedColormap
from matplotlib.cm import ScalarMappable


# ============================================================
# 1. Paths and figure configuration
# ============================================================

HERE = Path(__file__).resolve().parent

PROJECT = Path("/mnt/newStor/paros/paros_WORK/aarushi")

# Analysis results are kept separate from previous runs.
RESULTS = PROJECT / "results/final_mouse_scripts"

# All figures, appendix tables and supporting numeric CSVs.
OUTPUT = RESULTS / "univariate_figures"

# Change these settings together when intentionally using another cohort.
COHORT_CSV = HERE / "cohort_164.csv"
EXPECTED_N = 164

# Shared display labels for univariate, multivariate and PLS figures.
REGION_KEY = HERE / "region_display_key.csv"

ATLAS_PATH = (
    PROJECT
    / "data/median_images/labels_MDT"
    / "MDT_chass_symmetric3_labels.nii.gz"
)

ATLAS_LEGEND = (
    PROJECT
    / "data/median_images/labels_MDT"
    / "CHASSSYMM3AtlasLegends021826.csv"
)

BACKGROUND_PATH = PROJECT / "data/median_images/MDT_fa.nii.gz"
MASK_PATH = PROJECT / "data/median_images/MDT_mask_e3.nii"

# These files organize the displayed regions; they do not supply
# univariate results. Replace these paths if using a different
# organizing result in a future revision.
ORDER_LV1 = (
    PROJECT
    / "results/PLS_LV1_LV2/validation/figures/shared_lv_regions"
    / "LV1_all_regions_ranked.csv"
)

ORDER_LV2 = (
    PROJECT
    / "results/PLS_LV1_LV2/validation/figures/shared_lv_regions"
    / "LV2_all_regions_ranked.csv"
)

DPI = 300
GAP_ROWS = 2

MODALITIES = [
    "fa",
    "ad",
    "rd",
    "md",
    "jac",
    "QSMpos",
    "QSMneg",
]

MODALITY_LABELS = [
    "FA",
    "AD",
    "RD",
    "MD",
    "JAC",
    "QSM+",
    "QSM−",
]

# Display label: (analysis variable, saved contrast name).
MAIN_EFFECTS = {
    "APOE2": ("APOE", "APOE2_vs_3"),
    "APOE4": ("APOE", "APOE4_vs_3"),
    "HN": ("HN", "HN_effect"),
    "Age": ("Age_Years", "Age_Years"),
    "Sex": ("Sex", "Sex"),
    "Weight": ("Weight", "Weight"),
}

# Variable order must match the corresponding analysis invocation,
# because it determines the saved directory and filename prefix.
INTERACTIONS = [
    ("Age × HN", ("Age_Years", "HN")),
    ("Age × Weight", ("Age_Years", "Weight")),
    ("APOE2 × Age", ("APOE", "Age_Years")),
    ("APOE4 × Age", ("APOE", "Age_Years")),
    ("APOE2 × HN", ("APOE", "HN")),
    ("APOE4 × HN", ("APOE", "HN")),
    ("APOE2 × Sex", ("APOE", "Sex")),
    ("APOE4 × Sex", ("APOE", "Sex")),
    ("APOE2 × Weight", ("APOE", "Weight")),
    ("APOE4 × Weight", ("APOE", "Weight")),
    ("HN × Weight", ("HN", "Weight")),
    ("HN × Sex", ("HN", "Sex")),
    ("Sex × Weight", ("Sex", "Weight")),
]

# The interaction brain panel displays these contrasts for FA and JAC.
# The regional heatmaps and appendix retain all interactions above.
BRAIN_INTERACTIONS = [
    "APOE2 × Age",
    "APOE2 × HN",
    "APOE4 × HN",
    "HN × Weight",
]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.dpi": DPI,
})


# ============================================================
# 2. Input validation and shared region organization
# ============================================================

def normalize_name(value):
    """Normalize atlas keys while retaining identifying numeric prefixes."""
    value = str(value).strip().lower()
    value = value.replace("acustic", "acoustic")

    return re.sub(
        "_+",
        "_",
        re.sub("[^a-z0-9]+", "_", value),
    ).strip("_")


def load_image(path, reference=None):
    """Require finite image values and matching reference geometry."""
    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(path)

    image = nib.load(str(path))
    data = image.get_fdata()

    if not np.isfinite(data).all():
        raise ValueError(f"Nonfinite image values: {path}")

    if reference is not None:
        if image.shape != reference.shape:
            raise ValueError(f"Image shape mismatch: {path}")

        if not np.allclose(image.affine, reference.affine):
            raise ValueError(f"Image affine mismatch: {path}")

    return image, data


def load_cohort():
    """Read the specified cohort rather than discovering available mice."""
    cohort = pd.read_csv(COHORT_CSV, dtype={"ID": str})

    if "ID" not in cohort:
        raise ValueError("Cohort CSV requires an ID column.")

    ids = cohort["ID"].str.strip()

    if (
        ids.isna().any()
        or ids.eq("").any()
        or ids.duplicated().any()
    ):
        raise ValueError("Missing or duplicate cohort IDs.")

    if len(ids) != EXPECTED_N:
        raise ValueError(f"Expected {EXPECTED_N} cohort IDs.")

    return ids.tolist()


def load_order_weights(path):
    """Validate the organizing weights used only for display ordering."""
    table = pd.read_csv(path)

    required = {"region_name", "consensus_abs_weight"}

    if not required.issubset(table.columns):
        raise ValueError(f"Missing organizing columns: {path}")

    if table.empty or table["region_name"].isna().any():
        raise ValueError(
            f"Empty organizing input or missing region names: {path}"
        )

    table["key"] = table["region_name"].map(normalize_name)

    if table["key"].eq("").any() or table["key"].duplicated().any():
        raise ValueError(
            f"Empty or duplicate normalized region keys: {path}"
        )

    weights = pd.to_numeric(
        table["consensus_abs_weight"],
        errors="coerce",
    )

    if not np.isfinite(weights).all() or (weights < 0).any():
        raise ValueError(f"Invalid organizing weights: {path}")

    return dict(zip(table["key"], weights))


def load_display_key(available_regions):
    """Combine shared display labels with the selected organizing files."""
    key = pd.read_csv(REGION_KEY, dtype=str)

    required = [
        "atlas_region",
        "display_name",
        "anatomical_group",
    ]

    if not set(required).issubset(key.columns):
        raise ValueError(
            f"Region key requires columns: {required}"
        )

    for column in required:
        key[column] = key[column].str.strip()

        if key[column].isna().any() or key[column].eq("").any():
            raise ValueError(
                f"Missing values in region key: {column}"
            )

    key["key"] = key["atlas_region"].map(normalize_name)

    if key["key"].duplicated().any():
        raise ValueError(
            "Duplicate normalized atlas keys in region-display file."
        )

    atlas_names = {
        normalize_name(region): region
        for region in available_regions
    }

    if len(atlas_names) != len(available_regions):
        raise ValueError(
            "Atlas region names collide after normalization."
        )

    lv1 = load_order_weights(ORDER_LV1)
    lv2 = load_order_weights(ORDER_LV2)

    candidates = sorted(
        region
        for region in set(lv1) | set(lv2)
        if "csf" not in region
        and "cerebrospinal_fluid" not in region
        and "unclassified" not in region
    )

    if not candidates:
        raise ValueError(
            "No display regions found in organizing inputs."
        )

    keyed = key.set_index("key")

    missing = [
        region
        for region in candidates
        if region not in keyed.index or region not in atlas_names
    ]

    if missing:
        raise ValueError(
            f"Regions missing from display key or atlas: {missing}"
        )

    display = keyed.loc[candidates].copy()

    display["atlas_region"] = [
        atlas_names[region] for region in candidates
    ]

    # Relative LV2-versus-LV1 bias affects ordering only.
    display["bias"] = [
        (lv2.get(region, 0) - lv1.get(region, 0))
        / (lv2.get(region, 0) + lv1.get(region, 0) + 1e-8)
        for region in candidates
    ]

    group_order = (
        display.groupby("anatomical_group", sort=False)["bias"]
        .mean()
        .sort_values(kind="stable")
        .index
    )

    return pd.concat([
        display[
            display["anatomical_group"] == group
        ].sort_values("bias", kind="stable")
        for group in group_order
    ]).reset_index(drop=True)


# ============================================================
# 3. Locate analysis outputs and verify cohort membership
# ============================================================

def main_spec(modality, effect):
    variable, contrast = MAIN_EFFECTS[effect]

    prefix = f"{modality}_{variable}"
    folder = RESULTS / modality / "main_effects"

    return folder, prefix, contrast


def interaction_spec(modality, label, variables):
    left, right = label.split(" × ")

    coded = {
        "Age": "Age_Years",
        "HN": "HN_effect",
    }

    contrast = "_x_".join(sorted([
        coded.get(left, left),
        coded.get(right, right),
    ]))

    prefix = f"{modality}_{'_'.join(variables)}"

    folder = (
        RESULTS
        / modality
        / ("_".join(variable.lower() for variable in variables)
           + "_interac")
    )

    return folder, prefix, contrast


def read_result(spec, cohort_ids, reference):
    """Require the expected animals and geometry before summarizing a map."""
    folder, prefix, contrast = spec

    subjects = pd.read_csv(
        folder / f"{prefix}_animals_used.csv",
        dtype=str,
    )

    if "ID" not in subjects:
        raise ValueError(
            f"Subject list lacks biological IDs: {prefix}"
        )

    if subjects["ID"].str.strip().tolist() != cohort_ids:
        raise ValueError(f"Cohort/order mismatch: {prefix}")

    path = folder / f"{contrast}_{prefix}_fdr_q05_zmap.nii.gz"

    _, data = load_image(path, reference)

    return data, str(path)


# ============================================================
# 4. Regional descriptive calculations
# ============================================================

def summarize_regions(zmap, atlas, region_labels):
    """
    Summarize signed effects within full atlas regions.

    The denominator remains the complete atlas-region voxel count.
    The z > 1 and z < -1 summary thresholds are retained.
    """
    rows = []

    for region, labels in region_labels.items():
        values = zmap[np.isin(atlas, labels)]
        total = len(values)

        if total == 0:
            raise ValueError(
                f"Atlas region has no voxels: {region}"
            )

        positive = values[values > 1]
        negative = values[values < -1]

        mean_positive = (
            float(positive.mean()) if len(positive) else 0.0
        )
        mean_negative = (
            float(negative.mean()) if len(negative) else 0.0
        )

        pct_positive = 100.0 * len(positive) / total
        pct_negative = 100.0 * len(negative) / total

        impact = (
            mean_positive * pct_positive
            + mean_negative * pct_negative
        )

        rows.append({
            "atlas_region": region,
            "total_region_voxels": total,
            "positive_voxels": len(positive),
            "negative_voxels": len(negative),
            "mean_positive_z": mean_positive,
            "mean_negative_z": mean_negative,
            "positive_percentage": pct_positive,
            "negative_percentage": pct_negative,
            "impact": impact,
        })

    return pd.DataFrame(rows).set_index("atlas_region")


def calculation_text(row):
    """Format the calculation without changing its stored precision."""
    if row["positive_voxels"] + row["negative_voxels"] == 0:
        return "No suprathreshold voxels\n= 0.00"

    return (
        f"({row['mean_positive_z']:+.2f} × "
        f"{row['positive_percentage']:.2f}%)\n"
        f"+ ({row['mean_negative_z']:+.2f} × "
        f"{row['negative_percentage']:.2f}%)\n"
        f"= {row['impact']:.2f}"
    )


def display_matrix(summaries, column_keys, display, formatted=False):
    """Use identical region order and separators in tables and heatmaps."""
    matrix = pd.DataFrame(index=display["atlas_region"])

    for column in column_keys:
        frame = summaries[column].loc[display["atlas_region"]]

        values = (
            frame.apply(calculation_text, axis=1)
            if formatted
            else frame["impact"]
        )

        matrix[column] = values.to_numpy()

    rows = []
    labels = []
    previous_group = None

    for index, (_, region) in enumerate(display.iterrows()):
        group = region["anatomical_group"]

        if previous_group is not None and group != previous_group:
            for _ in range(GAP_ROWS):
                rows.append(
                    [""] * len(column_keys)
                    if formatted
                    else [np.nan] * len(column_keys)
                )
                labels.append("")

        rows.append(matrix.iloc[index].tolist())
        labels.append(region["display_name"])
        previous_group = group

    return pd.DataFrame(
        rows,
        index=labels,
        columns=matrix.columns,
    )


def add_group_gaps(matrix, display):
    """Return the separated matrix and anatomical group positions."""
    boundaries = []
    row = 0
    previous_group = None

    for group in display["anatomical_group"]:
        if previous_group is not None and group != previous_group:
            row += GAP_ROWS

        if group != previous_group:
            boundaries.append((row, group))

        row += 1
        previous_group = group

    if len(matrix) != row:
        raise ValueError(
            "Table/heatmap separator alignment mismatch."
        )

    return (
        matrix.to_numpy(dtype=float),
        matrix.index.tolist(),
        boundaries,
    )


# ============================================================
# 5. Regional heatmaps and appendix tables
# ============================================================

def save_figure(fig, stem):
    for extension in ["png", "pdf"]:
        fig.savefig(
            OUTPUT / f"{stem}.{extension}",
            dpi=DPI,
            bbox_inches="tight",
        )

    plt.close(fig)


def heatmap_panel(
    matrices,
    display,
    titles,
    column_labels,
    stem,
):
    # Separator rows are excluded from the display-scale calculation.
    limit_values = np.concatenate([
        np.abs(matrix.to_numpy(dtype=float)).ravel()
        for matrix in matrices
    ])
    limit_values = limit_values[np.isfinite(limit_values)]

    vmax = max(float(np.percentile(limit_values, 98)), 1e-8)

    fig, axes = plt.subplots(
        1,
        len(matrices),
        figsize=(max(12, 3.5 * len(matrices)), 13),
        squeeze=False,
        sharey=True,
    )

    for index, (matrix, title) in enumerate(zip(matrices, titles)):
        ax = axes[0, index]

        values, labels, boundaries = add_group_gaps(
            matrix,
            display,
        )

        cmap = plt.get_cmap("coolwarm").copy()
        cmap.set_bad("white")

        ax.imshow(
            np.ma.masked_invalid(values),
            aspect="auto",
            cmap=cmap,
            vmin=-vmax,
            vmax=vmax,
            interpolation="nearest",
        )

        ax.set_title(title)
        ax.set_xticks(range(len(column_labels)))
        ax.set_xticklabels(column_labels, rotation=90)
        ax.set_yticks(range(len(labels)))
        ax.set_yticklabels(labels, fontsize=8)
        ax.tick_params(axis="both", length=0)

        if index == 0:
            for start, group in boundaries:
                ax.text(
                    -0.65,
                    start,
                    group,
                    transform=ax.get_yaxis_transform(),
                    ha="right",
                    va="center",
                    fontsize=8,
                    fontweight="bold",
                )

    fig.subplots_adjust(
        left=0.3,
        right=0.9,
        bottom=0.15,
        wspace=0.08,
    )

    cax = fig.add_axes([0.92, 0.22, 0.012, 0.55])

    fig.colorbar(
        ScalarMappable(
            norm=Normalize(-vmax, vmax),
            cmap="coolwarm",
        ),
        cax=cax,
        label="Weighted effect (z × % voxel density)",
    )

    save_figure(fig, stem)


def appendix_table(matrix, title, stem):
    """Export readable calculations and their corresponding CSV."""
    matrix.to_csv(
        OUTPUT / f"{stem}.csv",
        index_label="Region",
    )

    fig, ax = plt.subplots(
        figsize=(max(13, 2.0 * len(matrix.columns) + 3), 15)
    )

    ax.axis("off")
    ax.set_title(title, loc="left", fontsize=13, pad=15)

    table = ax.table(
        cellText=matrix.to_numpy(),
        colLabels=matrix.columns,
        rowLabels=matrix.index,
        cellLoc="left",
        rowLoc="left",
        bbox=[0.16, 0, 0.84, 0.97],
    )

    table.auto_set_font_size(False)
    table.set_fontsize(6 if len(matrix.columns) > 7 else 7)

    for (row, column), cell in table.get_celld().items():
        cell.set_edgecolor("0.65")
        cell.set_linewidth(0.4)

        if row == 0:
            cell.set_text_props(weight="bold")
            cell.set_facecolor("0.94")

    save_figure(fig, stem)


# ============================================================
# 6. Brain-panel display utilities
# ============================================================

def orient_slice(data, index):
    return np.rot90(data[index, :, :], 3)


def brain_volume(source):
    """Load one volume; brain-map dictionaries retain paths only."""
    if isinstance(source, np.ndarray):
        return source

    return load_image(source)[1]


def choose_slices(maps):
    """Use the 12th–90th percentile coronal signal range."""
    profile = None

    for source in maps:
        volume = brain_volume(source)

        if profile is None:
            profile = np.zeros(
                volume.shape[0],
                dtype=np.float64,
            )

        # Accumulate a one-dimensional signal profile without stacking
        # all input volumes or constructing a full-volume sum.
        for index in range(volume.shape[0]):
            profile[index] += np.abs(volume[index]).sum(
                dtype=np.float64
            )

        del volume

    candidates = np.flatnonzero(
        profile > 0.01 * profile.max()
    )

    # If every supplied map is zero, retain an anatomical display.
    if len(candidates) == 0:
        candidates = np.arange(len(profile))

    start = int(np.percentile(candidates, 12))
    stop = int(np.percentile(candidates, 90))

    return np.linspace(start, stop, 5).astype(int)[::-1]


def map_limit(maps, include_zeros=False):
    """
    Calculate the 99.8th display percentile using temporary disk storage.

    Main effects use nonzero absolute values. Interactions include zeros,
    matching the respective source plotting functions.

    This changes display scaling only; it does not threshold results.
    """
    count = 0

    for source in maps:
        volume = brain_volume(source)

        for slab in volume:
            count += (
                slab.size
                if include_zeros
                else np.count_nonzero(slab)
            )

        del volume

    if count == 0:
        return 1.0

    with tempfile.TemporaryDirectory(
        prefix="display_scale_",
        dir=OUTPUT,
    ) as temporary_directory:

        values = np.memmap(
            Path(temporary_directory) / "values.dat",
            dtype=np.float64,
            mode="w+",
            shape=(count,),
        )

        position = 0

        for source in maps:
            volume = brain_volume(source)

            for slab in volume:
                part = np.abs(slab).ravel()

                if not include_zeros:
                    part = part[part > 0]

                values[position:position + len(part)] = part
                position += len(part)

            del volume

        values.flush()

        limit = float(
            np.percentile(
                values,
                99.8,
                overwrite_input=True,
            )
        )

        del values

    return max(limit, 1e-8)


def anatomical_outlines(ax, atlas, index, region_labels):
    """Draw Level_4 boundaries using slice-sized masks."""
    atlas_slice = orient_slice(atlas, index)

    for labels in region_labels.values():
        region = np.isin(atlas_slice, labels)

        # Constant slices have no contour boundary to draw.
        if region.any() and not region.all():
            ax.contour(
                region.astype(float),
                levels=[0.5],
                colors="white",
                linewidths=0.6,
                alpha=0.85,
                zorder=10,
            )


def anatomy(ax, background, index):
    background_slice = orient_slice(background, index)

    ax.imshow(
        background_slice,
        cmap="gray",
        origin="lower",
        vmin=0,
        vmax=max(
            float(np.percentile(background_slice, 99)),
            1e-8,
        ),
        interpolation="nearest",
    )

    ax.set_xticks([])
    ax.set_yticks([])

    for spine in ax.spines.values():
        spine.set_visible(False)


# ============================================================
# 7. Main-effect and interaction brain panels
# ============================================================

def main_brain_panel(
    main_maps,
    background,
    mask,
    atlas,
    region_labels,
):
    factors = [
        "Age",
        "Sex",
        "Weight",
        "HN",
        "APOE2",
        "APOE4",
    ]

    paths = [
        main_maps[modality, factor]
        for factor in factors
        for modality in ["fa", "jac"]
    ]

    slices = choose_slices(paths)
    vmax = map_limit(paths)

    fa_cmap = LinearSegmentedColormap.from_list(
        "fa_overlay",
        ["#FFD54A", "#FF8C00"],
    )

    jac_cmap = LinearSegmentedColormap.from_list(
        "jac_overlay",
        ["#4FC3F7", "#1565C0"],
    )

    overlap_cmap = LinearSegmentedColormap.from_list(
        "overlap_overlay",
        ["#66FF66", "#39FF14"],
    )

    fig, axes = plt.subplots(6, 5, figsize=(12, 14))

    for row, factor in enumerate(factors):
        # Only this row's two result volumes are held in memory.
        fa_volume = brain_volume(main_maps["fa", factor])
        jac_volume = brain_volume(main_maps["jac", factor])

        for column, index in enumerate(slices):
            ax = axes[row, column]
            anatomy(ax, background, index)

            selected_mask = orient_slice(mask, index)

            fa = (
                np.abs(orient_slice(fa_volume, index))
                * selected_mask
            )

            jac = (
                np.abs(orient_slice(jac_volume, index))
                * selected_mask
            )

            overlap = np.where(
                (fa > 0) & (jac > 0),
                np.minimum(fa, jac),
                0,
            )

            for values, cmap, opacity in [
                (fa, fa_cmap, 0.80),
                (jac, jac_cmap, 0.80),
                (overlap, overlap_cmap, 0.30),
            ]:
                ax.imshow(
                    values,
                    cmap=cmap,
                    origin="lower",
                    vmin=0,
                    vmax=vmax,
                    alpha=np.where(values > 0, opacity, 0),
                    interpolation="nearest",
                )

            anatomical_outlines(
                ax,
                atlas,
                index,
                region_labels,
            )

            if column == 0:
                ax.set_ylabel(
                    factor,
                    fontsize=11,
                    fontweight="bold",
                )

        del fa_volume, jac_volume

    fig.suptitle(
        "Main effects: FA (gold), Jacobian (blue), overlap (green)\n"
        "Absolute z magnitude at FDR-significant voxels",
        fontsize=12,
    )

    fig.subplots_adjust(
        wspace=0.02,
        hspace=0.03,
        right=0.85,
    )

    for x, cmap, label in [
        (0.87, fa_cmap, "FA |z|"),
        (0.93, jac_cmap, "JAC |z|"),
    ]:
        cax = fig.add_axes([x, 0.2, 0.015, 0.58])

        fig.colorbar(
            ScalarMappable(
                norm=Normalize(0, vmax),
                cmap=cmap,
            ),
            cax=cax,
            label=label,
        )

    save_figure(fig, "univariate_main_effect_brain_panel")

    return {
        "main_brain_slices": slices.tolist(),
        "main_brain_vmax": vmax,
    }


def interaction_brain_panel(
    interaction_maps,
    background,
    mask,
    atlas,
    region_labels,
):
    rows = [
        (modality, label)
        for label in BRAIN_INTERACTIONS
        for modality in ["fa", "jac"]
    ]

    paths = [interaction_maps[key] for key in rows]

    slices = choose_slices(paths)
    vmax = map_limit(paths, include_zeros=True)

    fig, axes = plt.subplots(
        len(rows),
        5,
        figsize=(13, 18),
    )

    for row, key in enumerate(rows):
        modality, label = key
        volume = brain_volume(interaction_maps[key])

        for column, index in enumerate(slices):
            ax = axes[row, column]
            anatomy(ax, background, index)

            values = (
                orient_slice(volume, index)
                * orient_slice(mask, index)
            )

            ax.imshow(
                values,
                cmap="RdBu_r",
                origin="lower",
                vmin=-vmax,
                vmax=vmax,
                alpha=np.where(values != 0, 0.80, 0),
                interpolation="nearest",
            )

            anatomical_outlines(
                ax,
                atlas,
                index,
                region_labels,
            )

            if column == 0:
                ax.set_ylabel(
                    f"{modality.upper()} | {label}",
                    fontsize=9,
                )

        del volume

    fig.suptitle(
        "Interaction effects: signed FDR-thresholded z scores"
    )

    fig.subplots_adjust(
        wspace=0.02,
        hspace=0.03,
        right=0.88,
    )

    cax = fig.add_axes([0.91, 0.2, 0.015, 0.58])

    fig.colorbar(
        ScalarMappable(
            norm=Normalize(-vmax, vmax),
            cmap="RdBu_r",
        ),
        cax=cax,
        label="z score",
    )

    save_figure(fig, "univariate_interaction_brain_panel")

    return {
        "interaction_brain_slices": slices.tolist(),
        "interaction_brain_vmax": vmax,
    }


# ============================================================
# 8. Execute selected sections and export supporting values
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description=(
            "Univariate main/interaction figures "
            "and appendix calculation tables"
        )
    )

    parser.add_argument(
        "--section",
        choices=["all", "main", "interactions"],
        default="all",
        help=(
            "Generate sections independently when only some "
            "analyses have completed."
        ),
    )

    args = parser.parse_args()

    make_main = args.section in ["all", "main"]
    make_interactions = args.section in ["all", "interactions"]

    cohort_ids = load_cohort()

    atlas_image, atlas_values = load_image(ATLAS_PATH)
    atlas = np.round(atlas_values).astype(np.int32)
    del atlas_values

    _, background = load_image(
        BACKGROUND_PATH,
        atlas_image,
    )

    _, mask_values = load_image(
        MASK_PATH,
        atlas_image,
    )

    mask = mask_values.astype(bool)
    del mask_values

    if not mask.any():
        raise ValueError("Analysis mask is empty.")

    legend = pd.read_csv(ATLAS_LEGEND)
    legend = legend[["index2", "Level_4"]].dropna().copy()
    legend["index2"] = legend["index2"].astype(int)

    if legend["index2"].duplicated().any():
        raise ValueError("Duplicate atlas indices in legend.")

    unknown = (
        set(np.unique(atlas))
        - set(legend["index2"])
        - {0}
    )

    if unknown:
        raise ValueError(
            f"Unmapped atlas labels: {sorted(unknown)}"
        )

    region_labels = {
        region: group["index2"].tolist()
        for region, group in legend.groupby(
            "Level_4",
            sort=False,
        )
        if np.isin(atlas, group["index2"]).any()
    }

    display = load_display_key(list(region_labels))

    # These dictionaries hold brain-map paths, not complete volumes.
    main_maps = {}
    interaction_maps = {}

    main_summaries = {}
    interaction_summaries = {}

    records = {
        "main": [],
        "interactions": [],
    }

    inputs = {
        "main": [],
        "interactions": [],
    }

    # Validate and summarize each map separately.
    # Missing required results stop the selected section explicitly.
    if make_main:
        for modality in MODALITIES:
            for effect in MAIN_EFFECTS:
                print(
                    f"Reading main effect: {modality} | {effect}",
                    flush=True,
                )

                zmap, path = read_result(
                    main_spec(modality, effect),
                    cohort_ids,
                    atlas_image,
                )

                key = (modality, effect)

                if modality in ["fa", "jac"]:
                    main_maps[key] = path

                summary = summarize_regions(
                    zmap,
                    atlas,
                    region_labels,
                )

                del zmap

                main_summaries[key] = summary

                records["main"].append(
                    summary.reset_index().assign(
                        analysis="main_effect",
                        modality=modality,
                        effect=effect,
                    )
                )

                inputs["main"].append({
                    "modality": modality,
                    "effect": effect,
                    "path": path,
                })

    if make_interactions:
        for modality in ["fa", "jac"]:
            for label, variables in INTERACTIONS:
                print(
                    f"Reading interaction: {modality} | {label}",
                    flush=True,
                )

                zmap, path = read_result(
                    interaction_spec(
                        modality,
                        label,
                        variables,
                    ),
                    cohort_ids,
                    atlas_image,
                )

                key = (modality, label)

                if label in BRAIN_INTERACTIONS:
                    interaction_maps[key] = path

                summary = summarize_regions(
                    zmap,
                    atlas,
                    region_labels,
                )

                del zmap

                interaction_summaries[key] = summary

                records["interactions"].append(
                    summary.reset_index().assign(
                        analysis="interaction",
                        modality=modality,
                        effect=label,
                    )
                )

                inputs["interactions"].append({
                    "modality": modality,
                    "effect": label,
                    "path": path,
                })

    OUTPUT.mkdir(parents=True, exist_ok=True)

    display.to_csv(
        OUTPUT / "displayed_region_order.csv",
        index=False,
    )

    # Separate provenance files allow either section to be rerun
    # without overwriting the other section's numeric records.
    for section, collected in records.items():
        if not collected:
            continue

        numeric = pd.concat(
            collected,
            ignore_index=True,
        ).merge(
            display[
                [
                    "atlas_region",
                    "display_name",
                    "anatomical_group",
                ]
            ],
            on="atlas_region",
            how="left",
            validate="many_to_one",
        )

        numeric.to_csv(
            OUTPUT / f"regional_numeric_values_{section}.csv",
            index=False,
        )

        pd.DataFrame(inputs[section]).to_csv(
            OUTPUT / f"figure_input_maps_{section}.csv",
            index=False,
        )

    if make_main:
        matrices = []

        for index, effect in enumerate(MAIN_EFFECTS):
            columns = [
                (modality, effect)
                for modality in MODALITIES
            ]

            values = display_matrix(
                main_summaries,
                columns,
                display,
            )

            values.columns = MODALITY_LABELS

            values.to_csv(
                OUTPUT / f"main_effect_{effect}_heatmap_values.csv",
                index_label="Region",
            )

            matrices.append(values)

            calculations = display_matrix(
                main_summaries,
                columns,
                display,
                formatted=True,
            )

            calculations.columns = MODALITY_LABELS

            appendix_table(
                calculations,
                (
                    f"Table S1{chr(65 + index)}. "
                    f"{effect} univariate map"
                ),
                f"appendix_S1{chr(65 + index)}_{effect}",
            )

        heatmap_panel(
            matrices,
            display,
            list(MAIN_EFFECTS),
            MODALITY_LABELS,
            "univariate_main_effect_heatmap",
        )

        settings = main_brain_panel(
            main_maps,
            background,
            mask,
            atlas,
            region_labels,
        )

        (
            OUTPUT / "brain_display_settings_main.json"
        ).write_text(
            json.dumps(settings, indent=2) + "\n"
        )

    if make_interactions:
        matrices = []

        labels = [
            label for label, _ in INTERACTIONS
        ]

        for index, modality in enumerate(["fa", "jac"]):
            columns = [
                (modality, label)
                for label in labels
            ]

            values = display_matrix(
                interaction_summaries,
                columns,
                display,
            )

            values.columns = labels

            values.to_csv(
                OUTPUT / f"interaction_{modality}_heatmap_values.csv",
                index_label="Region",
            )

            matrices.append(values)

            calculations = display_matrix(
                interaction_summaries,
                columns,
                display,
                formatted=True,
            )

            calculations.columns = labels

            appendix_table(
                calculations,
                (
                    f"Table S2{chr(65 + index)}. "
                    f"{modality.upper()} interactions"
                ),
                f"appendix_S2{chr(65 + index)}_{modality}",
            )

        heatmap_panel(
            matrices,
            display,
            ["Fractional Anisotropy", "Jacobian"],
            labels,
            "univariate_interaction_heatmap",
        )

        settings = interaction_brain_panel(
            interaction_maps,
            background,
            mask,
            atlas,
            region_labels,
        )

        (
            OUTPUT / "brain_display_settings_interactions.json"
        ).write_text(
            json.dumps(settings, indent=2) + "\n"
        )

    print(
        f"Figures and appendix tables saved to: {OUTPUT}",
        flush=True,
    )


if __name__ == "__main__":
    main()