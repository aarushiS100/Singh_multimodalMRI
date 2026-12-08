#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Generate the FA/Jacobian multivariate manuscript figure and Table S3.

No model fitting is performed.

Panel A displays FWE-significant voxelwise Pillai traces for five effects.
Panel B summarizes signed modality-specific beta coefficients within the
omnibus significance mask.

Each regional score is:
    mean positive beta * positive voxel percentage
    + mean negative beta * negative voxel percentage

Percentages use the full atlas-region volume on a 0–100 scale.
These summaries are descriptive, not separate coefficient significance tests.

Region names and anatomical groups come from region_display_key.csv.
Relative LV1/LV2 weights organize groups and rows only; they do not supply
multivariate effect values.

Appendix calculations and numeric exports use the same regional values
as the manuscript heatmaps. Calculations retain full precision internally;
appendix text is rounded for display.
"""

import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
import nibabel as nib

import matplotlib.pyplot as plt
import matplotlib as mpl
import seaborn as sns


# =====================================================
# 1. INPUTS AND OUTPUTS
# =====================================================

HERE = Path(__file__).resolve().parent
PROJECT = Path("/mnt/newStor/paros/paros_WORK/aarushi")

RESULTS_ROOT = PROJECT / "results/final_mouse_scripts/MVA_OPT"
OUTPUT_DIR = RESULTS_ROOT / "fa_jac/summary_figures"

COHORT_CSV = HERE / "cohort_164.csv"
EXPECTED_N = 164
REGION_KEY = HERE / "region_display_key.csv"

ATLAS_PATH = (
    "/mnt/newStor/paros/paros_WORK/aarushi/data/median_images/"
    "labels_MDT/MDT_chass_symmetric3_labels.nii.gz"
)

ATLAS_CSV = (
    "/mnt/newStor/paros/paros_WORK/aarushi/data/median_images/"
    "labels_MDT/CHASSSYMM3AtlasLegends021826.csv"
)

BACKGROUND_PATH = (
    "/mnt/newStor/paros/paros_WORK/aarushi/data/median_images/"
    "MDT_fa.nii.gz"
)

# These CSVs organize the regional display only.
# Replace both paths to use alternative organizing files.
# Required columns: region_name and consensus_abs_weight.
DISPLAYED_LV1_CSV = (
    "/mnt/newStor/paros/paros_WORK/aarushi/results/"
    "PLS_LV1_LV2/validation/figures/shared_lv_regions/"
    "LV1_all_regions_ranked.csv"
)

DISPLAYED_LV2_CSV = (
    "/mnt/newStor/paros/paros_WORK/aarushi/results/"
    "PLS_LV1_LV2/validation/figures/shared_lv_regions/"
    "LV2_all_regions_ranked.csv"
)

LEVEL_COL = "Level_4"
USE_THRESHOLDED_PILLAI = True
DPI = 600

# Only the FA/Jacobian analyses represented in Figure 3 are displayed.
MODALITIES = ["fa", "jac"]

PILLAI_FACTORS = [
    "Weight",
    "APOE",
    "Age",
    "HN",
    "Sex",
]

BETA_FACTORS = [
    "Weight",
    "APOE2",
    "APOE4",
    "Age",
    "HN",
    "Sex",
]

DISPLAY_NAMES = {
    "Age": "Age",
    "Sex": "Sex",
    "Weight": "Weight",
    "HN": "HN",
    "APOE": "APOE",
    "APOE2": "APOE2",
    "APOE4": "APOE4",
}

# Display factor: (analysis effect directory, coefficient name).
# APOE has one omnibus Pillai map and two coefficient maps per modality.
FACTOR_LOOKUP = {
    "Age": ("Age_Years", "Age_Years"),
    "Sex": ("Sex", "Sex"),
    "Weight": ("Weight", "Weight"),
    "HN": ("HN", "HN_effect"),
    "APOE": ("APOE", None),
    "APOE2": ("APOE", "APOE2"),
    "APOE4": ("APOE", "APOE4"),
}

REGION_DISPLAY = None
ANATOMY_GROUPS = None
NUMERIC_ROWS = []

GAP_ROWS = 2
N_SLICES = 5

PILLAI_CMAP = "plasma"
HEATMAP_CMAP = "coolwarm"

BETA_THRESHOLD = 0.0
ANNOTATE_VALUES = False
VALUE_FORMAT = ".2f"


# =====================================================
# 2. FIGURE STYLE
# =====================================================

sns.set_theme(
    style="white",
    context="paper",
    font_scale=0.9,
)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "savefig.dpi": DPI,
    "figure.dpi": 150,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def log(message):
    print(f"[MVA SUMMARY] {message}")


# =====================================================
# 3. REGION KEYS AND RESULT DISCOVERY
# =====================================================

def normalize_region_name(name):
    """Normalize formatting while retaining numeric atlas identifiers."""
    name = str(name).strip().lower()
    name = name.replace("acustic", "acoustic")
    name = re.sub(r"[^a-z0-9]+", "_", name)
    return re.sub(r"_+", "_", name).strip("_")


def prettify_region_name(name):
    """Look up the display label without changing the internal atlas key."""
    key = normalize_region_name(name)

    if REGION_DISPLAY is None or key not in REGION_DISPLAY.index:
        raise ValueError(f"Missing region-display key: {name}")

    return REGION_DISPLAY.loc[key, "display_name"]


def find_effect_directory(effect):
    effect_dir = RESULTS_ROOT / "fa_jac" / effect

    if not effect_dir.exists():
        raise FileNotFoundError(effect_dir)

    return effect_dir


def find_pillai_map(effect):
    effect_dir = find_effect_directory(effect)

    if USE_THRESHOLDED_PILLAI:
        path = effect_dir / "pillai_fwe05.nii.gz"
    else:
        path = effect_dir / "pillai.nii.gz"

    if not path.exists():
        raise FileNotFoundError(path)

    return path


def find_beta_map(factor, modality):
    effect, term = FACTOR_LOOKUP[factor]
    effect_dir = find_effect_directory(effect)

    path = (
        effect_dir
        / f"beta_{term}_{modality}_masked_fwe05.nii.gz"
    )

    if not path.exists():
        raise FileNotFoundError(path)

    return path


# =====================================================
# 4. IMAGE LOADING AND ANATOMICAL MASKS
# =====================================================

def load_atlas_and_background():
    atlas = np.round(
        nib.load(ATLAS_PATH).get_fdata()
    ).astype(int)

    background = nib.load(BACKGROUND_PATH).get_fdata()

    lookup = pd.read_csv(ATLAS_CSV)
    lookup.columns = [column.strip() for column in lookup.columns]
    lookup = lookup[["index2", LEVEL_COL]].dropna()
    lookup["index2"] = lookup["index2"].astype(int)

    if background.shape != atlas.shape:
        raise ValueError(
            "Background and atlas have different dimensions."
        )

    return atlas, background, lookup


def build_region_masks(atlas_data, lookup):
    """Combine atlas indices belonging to the same Level_4 region."""
    masks = {}

    for idx, region in zip(lookup["index2"], lookup[LEVEL_COL]):
        if region not in masks:
            masks[region] = np.zeros_like(
                atlas_data,
                dtype=bool,
            )

        masks[region] |= atlas_data == idx

    return masks


def load_image(path):
    """Require finite values and agreement with atlas geometry."""
    img = nib.load(str(path))
    reference = nib.load(ATLAS_PATH)

    if (
        img.shape != reference.shape
        or not np.allclose(img.affine, reference.affine)
    ):
        raise ValueError(f"Image/atlas geometry mismatch: {path}")

    data = img.get_fdata()

    if not np.isfinite(data).all():
        raise ValueError(f"Nonfinite image values: {path}")

    return data


def orient_slice(volume, sl, orientation="coronal"):
    if orientation == "coronal":
        return np.rot90(volume[sl, :, :], 3)

    if orientation == "sagittal":
        return volume[:, sl, :].T

    if orientation == "axial":
        return volume[:, :, sl].T

    raise ValueError("Unknown orientation.")


# =====================================================
# 5. ORDER REGIONS USING THE ORGANIZING CSVs
# =====================================================

def build_region_groups():
    """
    Order anatomical groups and their regions by relative LV weight bias.

    Bias = (LV2 weight - LV1 weight) / (LV2 weight + LV1 weight + epsilon).

    Anatomical membership and readable names come from the shared key.
    """

    def read_weights(path):
        frame = pd.read_csv(path)

        required = {"region_name", "consensus_abs_weight"}
        if not required.issubset(frame):
            raise ValueError(f"Missing ordering columns: {path}")

        if frame.empty or frame["region_name"].isna().any():
            raise ValueError(
                f"Empty ordering input or missing names: {path}"
            )

        frame["key"] = frame["region_name"].map(
            normalize_region_name
        )

        if (
            frame["key"].eq("").any()
            or frame["key"].duplicated().any()
        ):
            raise ValueError(
                f"Duplicate/empty ordering keys: {path}"
            )

        weights = pd.to_numeric(
            frame["consensus_abs_weight"],
            errors="coerce",
        )

        if not np.isfinite(weights).all() or (weights < 0).any():
            raise ValueError(f"Invalid ordering weights: {path}")

        return dict(zip(frame["key"], weights))

    lv1 = read_weights(DISPLAYED_LV1_CSV)
    lv2 = read_weights(DISPLAYED_LV2_CSV)

    candidates = sorted(
        region for region in set(lv1) | set(lv2)
        if "csf" not in region
        and "cerebrospinal_fluid" not in region
        and "unclassified" not in region
    )

    if not candidates:
        raise ValueError("No regions in ordering inputs.")

    missing = set(candidates) - set(REGION_DISPLAY.index)

    if missing:
        raise ValueError(
            "Ordering regions missing from shared key: "
            f"{sorted(missing)}"
        )

    grouped = {}

    for key in candidates:
        row = REGION_DISPLAY.loc[key]

        bias = (
            lv2.get(key, 0) - lv1.get(key, 0)
        ) / (
            lv2.get(key, 0) + lv1.get(key, 0) + 1e-8
        )

        grouped.setdefault(
            row["anatomical_group"], []
        ).append(
            (row["atlas_region"], bias)
        )

    groups = sorted(
        grouped,
        key=lambda group: np.mean([
            value for _, value in grouped[group]
        ]),
    )

    return {
        group: [
            region
            for region, _ in sorted(
                grouped[group],
                key=lambda item: item[1],
            )
        ]
        for group in groups
    }


def build_ordered_index(region_groups):
    ordered = []
    labels = []
    ranges = []

    for i, (group, regions) in enumerate(region_groups.items()):
        start = len(ordered)

        for region in regions:
            ordered.append(region)
            labels.append(prettify_region_name(region))

        ranges.append(
            (group, start, len(ordered) - 1)
        )

        if i < len(region_groups) - 1:
            for gap in range(GAP_ROWS):
                ordered.append(f"__gap_{i}_{gap}__")
                labels.append("")

    return ordered, labels, ranges


# =====================================================
# 6. PILLAI BRAIN-SLICE PANEL
# =====================================================

def get_display_slices(pillai_images):
    """
    Select a shared coronal slice set from the combined significant signal.

    The range uses the 10th–90th percentiles of slices exceeding 1% of
    the peak combined slice signal. If all maps are zero, use the
    corresponding range of the image extent.
    """
    combined = np.zeros_like(
        next(iter(pillai_images.values()))
    )

    for img in pillai_images.values():
        combined += img

    slice_signal = combined.sum(axis=(1, 2))
    threshold = 0.01 * slice_signal.max()
    valid = np.where(slice_signal > threshold)[0]

    if len(valid) == 0:
        valid = np.arange(combined.shape[0])

    start = int(np.percentile(valid, 10))
    end = int(np.percentile(valid, 90))

    log(f"Using slices {start}–{end}")

    return np.linspace(
        start, end, N_SLICES
    ).astype(int)[::-1]


def plot_pillai_factor(
    ax,
    background,
    pillai,
    region_masks,
    sl,
    vmax,
):
    bg = orient_slice(background, sl)
    stat = orient_slice(pillai, sl)

    ax.imshow(
        bg,
        cmap="gray",
        origin="lower",
        vmin=np.percentile(bg, 2),
        vmax=np.percentile(bg, 99),
        interpolation="nearest",
        alpha=1.0,
    )

    ax.imshow(
        stat,
        cmap=PILLAI_CMAP,
        origin="lower",
        interpolation="nearest",
        vmin=0,
        vmax=vmax,
        alpha=np.where(stat > 0, 0.9, 0.0),
        zorder=5,
    )

    for mask3d in region_masks.values():
        region_slice = orient_slice(mask3d, sl)

        if not np.any(region_slice):
            continue

        ax.contour(
            region_slice.astype(float),
            levels=[0.5],
            colors="white",
            linewidths=0.6,
            alpha=0.85,
            zorder=10,
        )

    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title("")
    ax.set_aspect("equal")

    for spine in ax.spines.values():
        spine.set_visible(False)


def draw_pillai_panel(
    fig,
    subplot_spec,
    atlas,
    background,
    lookup,
):
    region_masks = build_region_masks(atlas, lookup)

    pillai_images = {}
    all_values = []

    for factor in PILLAI_FACTORS:
        effect, _ = FACTOR_LOOKUP[factor]
        img = load_image(find_pillai_map(effect))
        pillai_images[factor] = img

        values = img[
            np.isfinite(img) & (img > 0)
        ]

        if len(values):
            all_values.append(values)

    vmax = np.percentile(
        np.concatenate(all_values)
        if all_values
        else np.array([1.0]),
        99,
    )

    slices = get_display_slices(pillai_images)

    outer = subplot_spec.subgridspec(
        len(PILLAI_FACTORS),
        2,
        width_ratios=[0.55, 14],
        hspace=0.04,
        wspace=0.01,
    )

    for row, factor in enumerate(PILLAI_FACTORS):
        label_ax = fig.add_subplot(outer[row, 0])
        label_ax.axis("off")

        label_ax.text(
            0.98,
            0.5,
            DISPLAY_NAMES[factor],
            ha="right",
            va="center",
            fontsize=22,
            fontweight="bold",
            transform=label_ax.transAxes,
        )

        slice_grid = outer[row, 1].subgridspec(
            1,
            len(slices),
            wspace=0.01,
        )

        for column, sl in enumerate(slices):
            ax = fig.add_subplot(slice_grid[0, column])

            plot_pillai_factor(
                ax,
                background,
                pillai_images[factor],
                region_masks,
                sl,
                vmax,
            )

    return vmax


# =====================================================
# 7. REGIONAL BETA CALCULATIONS
# =====================================================

def compute_region_metric(
    beta_image,
    atlas_data,
    index_to_region,
    region_volume,
):
    """
    Summarize positive and negative masked coefficients by atlas region.

    The input beta map is already masked by omnibus FWE significance.
    Positive/negative percentages use the full atlas-region voxel count.
    """
    mask = (
        (atlas_data != 0)
        & np.isfinite(beta_image)
    )

    atlas_vals = atlas_data[mask]
    beta_vals = beta_image[mask]

    pos_counts = {}
    neg_counts = {}
    pos_sum = {}
    neg_sum = {}

    for atlas_label, beta in zip(atlas_vals, beta_vals):
        region = index_to_region[int(atlas_label)]

        if beta > BETA_THRESHOLD:
            pos_counts[region] = (
                pos_counts.get(region, 0) + 1
            )
            pos_sum[region] = (
                pos_sum.get(region, 0.0) + beta
            )

        elif beta < -BETA_THRESHOLD:
            neg_counts[region] = (
                neg_counts.get(region, 0) + 1
            )
            neg_sum[region] = (
                neg_sum.get(region, 0.0) + beta
            )

    rows = {}
    calc_rows = []

    for region in region_volume:
        n_pos = pos_counts.get(region, 0)
        n_neg = neg_counts.get(region, 0)

        mean_pos = (
            pos_sum.get(region, 0) / n_pos
            if n_pos else 0
        )
        mean_neg = (
            neg_sum.get(region, 0) / n_neg
            if n_neg else 0
        )

        volume = region_volume[region]

        pct_pos = n_pos / volume * 100
        pct_neg = n_neg / volume * 100

        impact = (
            mean_pos * pct_pos
            + mean_neg * pct_neg
        )

        calc_rows.append({
            "Region": region,
            "mean_pos_beta": mean_pos,
            "pct_pos": pct_pos,
            "mean_neg_beta": mean_neg,
            "pct_neg": pct_neg,
            "impact": impact,
        })

        rows[region] = impact

    impact_series = pd.Series(rows)

    calc_series = (
        pd.DataFrame(calc_rows)
        .assign(
            Calculation=lambda table:
                "(+"
                + table["mean_pos_beta"].map("{:.2f}".format)
                + " × "
                + table["pct_pos"].map("{:.2f}".format)
                + "%) + ("
                + table["mean_neg_beta"].map("{:.2f}".format)
                + " × "
                + table["pct_neg"].map("{:.2f}".format)
                + "%) = "
                + table["impact"].map("{:.2f}".format)
        )
        .set_index("Region")["Calculation"]
    )

    NUMERIC_ROWS.append(
        pd.DataFrame(calc_rows).rename(
            columns={"Region": "atlas_region"}
        )
    )

    return impact_series, calc_series


def build_beta_vector(
    factor,
    modality,
    atlas_data,
    index_to_region,
    region_volume,
    ordered_regions,
):
    beta = load_image(
        find_beta_map(factor, modality)
    )

    metric, calculations = compute_region_metric(
        beta,
        atlas_data,
        index_to_region,
        region_volume,
    )

    NUMERIC_ROWS[-1]["factor"] = factor
    NUMERIC_ROWS[-1]["modality"] = modality

    value_vector = []
    calc_vector = []

    available = {
        normalize_region_name(region): region
        for region in metric.index
    }

    for region in ordered_regions:
        if region.startswith("__gap_"):
            value_vector.append(np.nan)
            calc_vector.append("")
            continue

        key = normalize_region_name(region)

        if key not in available:
            raise ValueError(
                "Display region missing from atlas summary: "
                f"{region}"
            )

        matched = available[key]
        value_vector.append(metric[matched])
        calc_vector.append(calculations[matched])

    return value_vector, calc_vector


def build_beta_matrix(
    modality,
    atlas_data,
    index_to_region,
    region_volume,
    ordered_regions,
):
    matrix = pd.DataFrame(
        index=ordered_regions,
        columns=BETA_FACTORS,
        dtype=float,
    )

    calc_matrix = pd.DataFrame(
        index=ordered_regions,
        columns=BETA_FACTORS,
        dtype=object,
    )

    for factor in BETA_FACTORS:
        values, calculations = build_beta_vector(
            factor,
            modality,
            atlas_data,
            index_to_region,
            region_volume,
            ordered_regions,
        )

        matrix[factor] = values
        calc_matrix[factor] = calculations

    return matrix, calc_matrix


def compute_beta_limits(matrices):
    """Use a shared symmetric display scale across both beta heatmaps."""
    values = []

    for matrix in matrices:
        array = matrix.to_numpy()
        values.append(array[np.isfinite(array)])

    values = np.concatenate(values)

    vmax = np.nanpercentile(
        np.abs(values),
        98,
    )

    # A nonzero display range allows valid all-zero maps to be plotted.
    vmax = max(float(vmax), 1e-8)

    return -vmax, vmax


# =====================================================
# 8. APPENDIX TABLES AND NUMERIC HEATMAP EXPORTS
# =====================================================

def save_beta_tables(
    fa_matrix,
    jac_matrix,
    ytick_labels,
):
    """Export calculations in the same region order as Panel B."""
    combined = []

    for modality, matrix, panel in [
        ("FA", fa_matrix, "A"),
        ("Jacobian", jac_matrix, "B"),
    ]:
        table = matrix.copy()
        atlas_keys = table.index.tolist()
        table.index = ytick_labels

        table.to_csv(
            OUTPUT_DIR
            / f"appendix_S3{panel}_{modality}_calculations.csv",
            index_label="Region",
        )

        fig, ax = plt.subplots(
            figsize=(
                16,
                max(12, len(table) * 0.42),
            )
        )

        ax.axis("off")
        ax.set_title(
            f"Table S3{panel}. {modality} beta coefficient contributions",
            loc="left",
            pad=16,
        )

        cells = table.fillna("").to_numpy()

        # Line breaks improve readability without changing cell values.
        cells = [
            [
                str(value)
                .replace(") + (", ")\n+ (")
                .replace("%) = ", "%)\n= ")
                for value in row
            ]
            for row in cells
        ]

        artist = ax.table(
            cellText=cells,
            colLabels=table.columns,
            rowLabels=table.index,
            cellLoc="left",
            rowLoc="left",
            bbox=[0.20, 0, 0.80, 0.96],
        )

        artist.auto_set_font_size(False)
        artist.set_fontsize(7)

        for (row, column), cell in artist.get_celld().items():
            cell.set_edgecolor("0.65")
            cell.set_linewidth(0.4)

            if row == 0:
                cell.set_text_props(weight="bold")

        for extension in ["png", "pdf"]:
            fig.savefig(
                OUTPUT_DIR
                / f"appendix_S3{panel}_{modality}.{extension}",
                dpi=300,
                bbox_inches="tight",
            )

        plt.close(fig)

        table.columns = [
            f"{modality}_{column}"
            for column in table.columns
        ]
        combined.append(table)

    pd.concat(
        combined,
        axis=1,
    ).to_csv(
        OUTPUT_DIR / "beta_heatmap_summary.csv",
        index_label="Region",
    )

    pd.DataFrame({
        "atlas_region": atlas_keys,
        "display_name": ytick_labels,
    }).to_csv(
        OUTPUT_DIR / "heatmap_region_order.csv",
        index=False,
    )


def prepare_beta_summaries(atlas, lookup):
    log("Computing regional beta summaries")

    index_to_region = dict(zip(
        lookup["index2"],
        lookup[LEVEL_COL],
    ))

    region_volume = {}

    for idx, region in zip(
        lookup["index2"],
        lookup[LEVEL_COL],
    ):
        region_volume[region] = (
            region_volume.get(region, 0)
            + np.sum(atlas == idx)
        )

    region_groups = build_region_groups()

    ordered_regions, ytick_labels, group_ranges = (
        build_ordered_index(region_groups)
    )

    fa_matrix, fa_calc = build_beta_matrix(
        "fa",
        atlas,
        index_to_region,
        region_volume,
        ordered_regions,
    )

    jac_matrix, jac_calc = build_beta_matrix(
        "jac",
        atlas,
        index_to_region,
        region_volume,
        ordered_regions,
    )

    for modality, matrix in [
        ("fa", fa_matrix),
        ("jac", jac_matrix),
    ]:
        exported = matrix.copy()
        exported.index = ytick_labels

        exported.to_csv(
            OUTPUT_DIR
            / f"{modality}_beta_heatmap_values.csv",
            index_label="Region",
        )

    save_beta_tables(
        fa_calc,
        jac_calc,
        ytick_labels,
    )

    return (
        fa_matrix,
        jac_matrix,
        ytick_labels,
        group_ranges,
    )


# =====================================================
# 9. BETA HEATMAP DISPLAY
# =====================================================

def add_beta_colorbar(fig, cax, vmin, vmax):
    norm = mpl.colors.TwoSlopeNorm(
        vmin=vmin,
        vcenter=0,
        vmax=vmax,
    )

    scalar = mpl.cm.ScalarMappable(
        cmap=HEATMAP_CMAP,
        norm=norm,
    )
    scalar.set_array([])

    colorbar = fig.colorbar(
        scalar,
        cax=cax,
    )

    colorbar.set_label(
        "Regional β Score (mean β × % voxels)",
        fontsize=18,
    )
    colorbar.ax.tick_params(labelsize=16)


def draw_group_labels(ax, group_ranges):
    n_rows = ax.collections[0].get_array().shape[0]

    for group_name, start, end in group_ranges:
        y_center = (start - 1) / n_rows

        ax.text(
            -0.5,
            1 - y_center,
            group_name,
            transform=ax.transAxes,
            ha="center",
            va="center",
            rotation=0,
            multialignment="center",
            fontsize=20,
            fontweight="bold",
            clip_on=False,
        )


def plot_beta_heatmap(
    ax,
    matrix,
    title,
    ytick_labels,
    group_ranges,
    vmin,
    vmax,
    show_ylabels=True,
):
    cmap = mpl.colormaps[HEATMAP_CMAP].copy()
    cmap.set_bad("white")

    sns.heatmap(
        matrix,
        ax=ax,
        cmap=cmap,
        center=0,
        vmin=vmin,
        vmax=vmax,
        mask=matrix.isna(),
        linewidths=0.15,
        linecolor="white",
        cbar=False,
        annot=matrix.round(2) if ANNOTATE_VALUES else False,
        fmt=VALUE_FORMAT,
        xticklabels=[
            DISPLAY_NAMES[column]
            for column in matrix.columns
        ],
        yticklabels=ytick_labels if show_ylabels else False,
    )

    ax.set_title(
        title,
        fontsize=24,
        fontweight="normal",
        pad=10,
    )
    ax.set_xlabel("")
    ax.set_ylabel("")

    ax.tick_params(
        axis="x",
        labelrotation=45,
        labelsize=18,
    )

    for label in ax.get_xticklabels():
        label.set_ha("center")

    ax.tick_params(
        axis="y",
        left=False,
        labelleft=show_ylabels,
        length=0,
    )

    if show_ylabels:
        ax.set_yticks(
            np.arange(len(matrix.index)) + 0.5
        )
        ax.set_yticklabels(
            ytick_labels,
            fontsize=18,
            fontweight="normal",
        )

        for label in ax.get_yticklabels():
            label.set_horizontalalignment("right")

        draw_group_labels(ax, group_ranges)

    else:
        ax.set_yticks([])


# =====================================================
# 10. ASSEMBLE THE MANUSCRIPT FIGURE
# =====================================================

def plot_manuscript_summary(
    atlas,
    background,
    lookup,
):
    log("Creating manuscript summary figure")

    fa_matrix, jac_matrix, ytick_labels, group_ranges = (
        prepare_beta_summaries(atlas, lookup)
    )

    vmin, vmax = compute_beta_limits([
        fa_matrix,
        jac_matrix,
    ])

    fig = plt.figure(
        figsize=(43, 18),
        constrained_layout=False,
    )

    outer = fig.add_gridspec(
        1,
        5,
        width_ratios=[
            1.8,
            0.05,
            0.6,
            1.25,
            0.05,
        ],
        wspace=0.02,
    )

    fig.text(
        0.15,
        0.92,
        "A",
        fontsize=30,
        fontweight="bold",
        ha="left",
        va="top",
    )
    fig.text(
        0.64,
        0.92,
        "B",
        fontsize=30,
        fontweight="bold",
        ha="left",
        va="top",
    )

    pillai_vmax = draw_pillai_panel(
        fig,
        outer[0],
        atlas,
        background,
        lookup,
    )

    heatmap_grid = outer[3].subgridspec(
        1,
        2,
        wspace=0.05,
    )

    ax_fa = fig.add_subplot(heatmap_grid[0, 0])
    ax_jac = fig.add_subplot(heatmap_grid[0, 1])

    plot_beta_heatmap(
        ax_fa,
        fa_matrix,
        "Fractional\nAnisotropy",
        ytick_labels,
        group_ranges,
        vmin,
        vmax,
        show_ylabels=True,
    )

    plot_beta_heatmap(
        ax_jac,
        jac_matrix,
        "Jacobian",
        ytick_labels,
        group_ranges,
        vmin,
        vmax,
        show_ylabels=False,
    )

    beta_cax = fig.add_subplot(outer[4])
    add_beta_colorbar(
        fig,
        beta_cax,
        vmin,
        vmax,
    )

    scalar = mpl.cm.ScalarMappable(
        cmap=PILLAI_CMAP,
        norm=mpl.colors.Normalize(
            vmin=0,
            vmax=pillai_vmax,
        ),
    )
    scalar.set_array([])

    pillai_cax = fig.add_subplot(outer[1])
    colorbar = fig.colorbar(
        scalar,
        cax=pillai_cax,
    )
    colorbar.set_label(
        "Pillai Trace",
        fontsize=18,
    )
    colorbar.ax.tick_params(labelsize=16)

    for extension in ["png", "pdf"]:
        fig.savefig(
            OUTPUT_DIR / f"manuscript_summary.{extension}",
            dpi=DPI,
            bbox_inches="tight",
        )

    plt.close(fig)
    log("Finished manuscript summary")


# =====================================================
# 11. VALIDATE COHORT AND REQUIRED ANALYSIS OUTPUTS
# =====================================================

def validate_inputs():
    """Check cohort, atlas keys and all required FA/Jacobian outputs."""
    global REGION_DISPLAY, ANATOMY_GROUPS

    cohort = pd.read_csv(
        COHORT_CSV,
        dtype={"ID": str},
    )

    ids = cohort["ID"].str.strip().tolist()

    if (
        len(ids) != EXPECTED_N
        or len(set(ids)) != EXPECTED_N
        or any(
            not re.fullmatch(r"N\d+", sid)
            for sid in ids
        )
    ):
        raise ValueError("Invalid cohort identifiers/count.")

    key = pd.read_csv(REGION_KEY, dtype=str)

    for column in [
        "atlas_region",
        "display_name",
        "anatomical_group",
    ]:
        if column not in key:
            raise ValueError(
                f"Missing region-key column: {column}"
            )

        key[column] = key[column].str.strip()

        if (
            key[column].isna().any()
            or key[column].eq("").any()
        ):
            raise ValueError(
                f"Missing region-key values: {column}"
            )

    key["key"] = key["atlas_region"].map(
        normalize_region_name
    )

    if key["key"].duplicated().any():
        raise ValueError("Duplicate normalized region keys.")

    REGION_DISPLAY = key.set_index("key")

    ANATOMY_GROUPS = (
        key.groupby("anatomical_group", sort=False)
        ["atlas_region"]
        .apply(list)
        .to_dict()
    )

    atlas_img = nib.load(ATLAS_PATH)
    load_image(BACKGROUND_PATH)

    lookup = pd.read_csv(ATLAS_CSV)
    lookup = lookup[
        ["index2", LEVEL_COL]
    ].dropna().copy()

    if lookup["index2"].duplicated().any():
        raise ValueError("Duplicate atlas indices.")

    unknown = (
        set(np.unique(
            np.round(
                atlas_img.get_fdata()
            ).astype(int)
        ))
        - set(lookup["index2"].astype(int))
        - {0}
    )

    if unknown:
        raise ValueError(
            f"Unmapped atlas indices: {sorted(unknown)}"
        )

    available = {
        normalize_region_name(region)
        for region in lookup[LEVEL_COL]
    }

    for group in build_region_groups().values():
        for region in group:
            if normalize_region_name(region) not in available:
                raise ValueError(
                    f"Display region missing from atlas: {region}"
                )

    for effect in [
        "Age_Years",
        "Sex",
        "Weight",
        "APOE",
        "HN",
    ]:
        folder = find_effect_directory(effect)

        subjects = pd.read_csv(
            folder / "subjects_and_centered_covariates.csv",
            dtype={"ID": str},
        )

        if subjects["ID"].str.strip().tolist() != ids:
            raise ValueError(
                f"Cohort/order mismatch: {effect}"
            )

        load_image(
            folder / "pillai_fwe05.nii.gz"
        )

    for factor in BETA_FACTORS:
        for modality in MODALITIES:
            load_image(
                find_beta_map(factor, modality)
            )


# =====================================================
# 12. GENERATE FIGURE, APPENDIX TABLES AND SOURCE VALUES
# =====================================================

def main():
    validate_inputs()

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    atlas, background, lookup = (
        load_atlas_and_background()
    )

    NUMERIC_ROWS.clear()

    plot_manuscript_summary(
        atlas,
        background,
        lookup,
    )

    numeric = pd.concat(
        NUMERIC_ROWS,
        ignore_index=True,
    )

    numeric = numeric.merge(
        REGION_DISPLAY[[
            "atlas_region",
            "display_name",
            "anatomical_group",
        ]],
        on="atlas_region",
        how="left",
        validate="many_to_one",
    )

    numeric.to_csv(
        OUTPUT_DIR / "regional_beta_numeric_values.csv",
        index=False,
    )

    log(f"Done. Outputs saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()