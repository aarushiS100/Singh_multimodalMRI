#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Voxelwise univariate GLM analysis for a predefined mouse cohort.

Cohort
------
The cohort CSV defines both inclusion and mouse order. Every selected
mouse must have complete required metadata and exactly one matching
image for the requested modality. Invalid inputs stop execution;
mice are never silently excluded.

Models
------
Continuous age and weight are mean-centered within the selected cohort.
Sex is coded male=-1 and female=+1.
HN background is coded absent=-1 and present=+1.
APOE22 and APOE44 indicator variables use APOE33 as the reference.

Each model includes the requested main effect(s), an intercept, and
age, sex and weight unless already included as requested effects.
Interaction models additionally include the constituent main effects
and their product terms.

Inference
---------
Nilearn SecondLevelModel fits the voxelwise GLM.
Signed z scores are converted to two-sided uncorrected P values.
Benjamini-Hochberg FDR correction is applied separately within the
analysis mask for each contrast at q=0.05.

Outputs
-------
Results are saved under results/final_mouse_scripts/<modality>/...
and include:
    - model summary
    - animals used, in model order
    - design matrix
    - uncorrected P map
    - FDR-adjusted P map
    - FDR significance mask
    - FDR-thresholded signed z map
    - completion marker written only after all contrasts finish

No cluster visualization map is generated.

Examples
--------
python3 -u AS_univariate_VBA_main.py fa Sex
python3 -u AS_univariate_VBA_main.py QSM pos APOE
python3 -u AS_univariate_VBA_main.py jac APOE Age_Years interaction
"""

import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

from nilearn import image
from nilearn.glm.second_level import SecondLevelModel
from nilearn.image import new_img_like
from scipy.stats import norm
from statsmodels.stats.multitest import fdrcorrection


# ============================================================
# 1. Configuration
# ============================================================

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = Path("/mnt/newStor/paros/paros_WORK/aarushi")

DATA_DIR = PROJECT_DIR / "data"
RESULTS_DIR = PROJECT_DIR / "results/final_mouse_scripts"

# Change this filename to use another explicitly defined cohort.
# Change EXPECTED_N as well if that cohort has a different size.
COHORT_CSV = SCRIPT_DIR / "cohort_164.csv"
EXPECTED_N = 164

SMOOTHING = 0.2
FDR_ALPHA = 0.05

MASK_PATH = DATA_DIR / "median_images/MDT_mask_e3.nii"

MANDATORY_COVARIATES = [
    "Age_Years",
    "Sex",
    "Weight",
]

SUPPORTED_VARIABLES = {
    "Age_Years",
    "Weight",
    "Sex",
    "APOE",
    "HN",
    "Diet",
}


def log(message):
    """Print progress immediately to the job log."""
    print(
        f"[{time.strftime('%H:%M:%S')}] {message}",
        flush=True,
    )


def sha256_file(path):
    digest = hashlib.sha256()

    with Path(path).open("rb") as handle:
        for block in iter(
            lambda: handle.read(1024 * 1024),
            b"",
        ):
            digest.update(block)

    return digest.hexdigest()


# ============================================================
# 2. Command-line arguments and modality paths
# ============================================================

def parse_arguments():
    args = sys.argv[1:]

    if not args:
        raise ValueError(
            "Specify a modality and effect, for example:\n"
            "python3 -u AS_univariate_VBA_main.py fa Sex"
        )

    method = args.pop(0).lower()
    qsm_sign = None

    # Accept the established QSM pos/neg invocation and explicit aliases.
    if method in {"qsmpos", "qsmneg", "qsm_pos", "qsm_neg"}:
        qsm_sign = "pos" if method.endswith("pos") else "neg"
        method = "qsm"

    elif method == "qsm":
        if not args or args[0] not in {"pos", "neg"}:
            raise ValueError(
                "QSM requires a sign: QSM pos or QSM neg."
            )

        qsm_sign = args.pop(0)

    if method not in {"fa", "jac", "qsm", "ad", "rd", "md"}:
        raise ValueError(
            f"Unsupported modality: {method}. "
            "Use fa, jac, QSM pos, QSM neg, ad, rd or md."
        )

    interaction_flag = "interaction" in args

    if interaction_flag:
        if args.count("interaction") != 1 or args[-1] != "interaction":
            raise ValueError(
                "'interaction' must appear once, at the end."
            )

        args = args[:-1]

    variables = tuple(args)

    expected_variables = 2 if interaction_flag else 1

    if len(variables) != expected_variables:
        raise ValueError(
            "Specify one main effect, or two variables followed "
            "by 'interaction'."
        )

    if len(set(variables)) != len(variables):
        raise ValueError("Interaction variables must be distinct.")

    unknown = set(variables) - SUPPORTED_VARIABLES

    if unknown:
        raise ValueError(
            f"Unsupported variables: {sorted(unknown)}"
        )

    return method, qsm_sign, variables, interaction_flag


def analysis_paths(method, qsm_sign, variables, interaction_flag):
    smoothing_string = f"{SMOOTHING}mm"

    if method == "qsm":
        method_tag = f"QSM{qsm_sign}"
        image_directory = (
            DATA_DIR
            / f"QSM_smoothed_{smoothing_string}_{qsm_sign}"
        )
        filename_tag = method_tag

    else:
        method_tag = method
        image_directory = (
            DATA_DIR / f"{method}_smoothed_{smoothing_string}"
        )
        filename_tag = method

    prefix = f"{method_tag}_{'_'.join(variables)}"

    if interaction_flag:
        variable_folder = (
            "_".join(variable.lower() for variable in variables)
            + "_interac"
        )
    else:
        variable_folder = "main_effects"

    output_directory = (
        RESULTS_DIR / method_tag / variable_folder
    )

    return (
        method_tag,
        image_directory,
        filename_tag,
        prefix,
        output_directory,
    )


# ============================================================
# 3. Validate the specified cohort and metadata
# ============================================================

def load_cohort(variables):
    if not COHORT_CSV.is_file():
        raise FileNotFoundError(
            f"Cohort CSV not found: {COHORT_CSV}"
        )

    metadata = pd.read_csv(COHORT_CSV, dtype=str)

    required_columns = [
        "ID",
        "DWI",
        "Age_Years",
        "Weight",
        "Sex",
        "Genotype",
    ]

    if "Diet" in variables:
        required_columns.append("Diet")

    absent = [
        column
        for column in required_columns
        if column not in metadata.columns
    ]

    if absent:
        raise ValueError(
            f"Missing cohort metadata columns: {absent}"
        )

    if len(metadata) != EXPECTED_N:
        raise ValueError(
            f"Expected {EXPECTED_N} selected mice, "
            f"but the cohort CSV contains {len(metadata)} rows."
        )

    for column in required_columns:
        metadata[column] = metadata[column].str.strip()

        missing = (
            metadata[column].isna()
            | metadata[column].eq("")
        )

        if missing.any():
            raise ValueError(
                f"Missing {column} for cohort CSV rows "
                f"{(metadata.index[missing] + 2).tolist()}."
            )

    if not metadata["ID"].str.fullmatch(r"N\d+").all():
        raise ValueError(
            "All cohort IDs must have the form N followed by digits."
        )

    if metadata["ID"].duplicated().any():
        duplicates = metadata.loc[
            metadata["ID"].duplicated(keep=False),
            "ID",
        ].tolist()

        raise ValueError(
            f"Duplicate cohort IDs: {duplicates}"
        )

    # Require the image identifier to agree with the biological ID.
    dwi_ids = metadata["DWI"].str.extract(
        r"^(N\d+)(?:$|_|-|\.)",
        expand=False,
    )

    mismatch = ~dwi_ids.eq(metadata["ID"])

    if mismatch.any():
        raise ValueError(
            "DWI identifiers disagree with cohort IDs:\n"
            + metadata.loc[
                mismatch,
                ["ID", "DWI"],
            ].to_string(index=False)
        )

    for column in ["Age_Years", "Weight"]:
        values = pd.to_numeric(
            metadata[column],
            errors="coerce",
        )

        invalid = (
            ~np.isfinite(values.to_numpy(dtype=float))
            | (values.to_numpy(dtype=float) <= 0)
        )

        if invalid.any():
            raise ValueError(
                f"Invalid {column} for mice: "
                f"{metadata.loc[invalid, 'ID'].tolist()}"
            )

        metadata[column] = values

    metadata["Sex"] = (
        metadata["Sex"]
        .str.lower()
        .replace({"m": "male", "f": "female"})
    )

    invalid_sex = ~metadata["Sex"].isin(["male", "female"])

    if invalid_sex.any():
        raise ValueError(
            "Invalid Sex values for mice: "
            f"{metadata.loc[invalid_sex, 'ID'].tolist()}"
        )

    # Genotype must explicitly identify the APOE allele.
    # HN-only entries are rejected rather than assigned an APOE allele.
    valid_genotype = metadata["Genotype"].str.fullmatch(
        r"APOE(22|33|44)(HN)?"
    )

    if not valid_genotype.all():
        raise ValueError(
            "Explicit APOE22/APOE33/APOE44 genotype is required, "
            "optionally followed by HN:\n"
            + metadata.loc[
                ~valid_genotype,
                ["ID", "Genotype"],
            ].to_string(index=False)
        )

    log(
        f"Cohort metadata validated: "
        f"{len(metadata)}/{EXPECTED_N} mice."
    )

    return metadata.reset_index(drop=True)


# ============================================================
# 4. Match one image per selected mouse
# ============================================================

def validate_images(metadata, image_directory, filename_tag):
    if not image_directory.is_dir():
        raise FileNotFoundError(image_directory)

    if not MASK_PATH.is_file():
        raise FileNotFoundError(MASK_PATH)

    mask_image = image.load_img(str(MASK_PATH))
    mask_values = mask_image.get_fdata()

    if mask_values.ndim != 3:
        raise ValueError("The analysis mask must be three-dimensional.")

    if not np.isfinite(mask_values).all():
        raise ValueError("The analysis mask contains nonfinite values.")

    mask_data = mask_values.astype(bool)
    del mask_values

    if not mask_data.any():
        raise ValueError("The analysis mask is empty.")

    candidates = {
        identifier: []
        for identifier in metadata["ID"]
    }

    for path in sorted(image_directory.glob("*.nii.gz")):
        if f"_{filename_tag}_" not in path.name:
            continue

        # Match the complete mouse identifier, avoiding prefix collisions
        # such as N123 being treated as a match for N1234.
        match = re.match(r"^(N\d+)_", path.name)

        if match and match.group(1) in candidates:
            candidates[match.group(1)].append(path)

    image_paths = []

    for index, identifier in enumerate(metadata["ID"], start=1):
        matches = candidates[identifier]

        if len(matches) != 1:
            raise ValueError(
                f"{identifier}: expected exactly one "
                f"{filename_tag} image, found {len(matches)}.\n"
                f"Matches: {[str(path) for path in matches]}"
            )

        path = matches[0]
        img = nib.load(str(path))

        if (
            img.shape != mask_image.shape
            or not np.allclose(img.affine, mask_image.affine)
        ):
            raise ValueError(
                f"Image/mask geometry mismatch: {path}"
            )

        # Inspect one image at a time. Do not retain full image arrays.
        values = img.get_fdata(caching="unchanged")

        if not np.isfinite(values).all():
            raise ValueError(
                f"Nonfinite image values: {path}"
            )

        if not np.any(values[mask_data] != 0):
            raise ValueError(
                f"Image is entirely zero within the mask: {path}"
            )

        del values, img

        image_paths.append(str(path))

        log(
            f"Validated image {index}/{EXPECTED_N}: "
            f"{identifier}"
        )

    if len(image_paths) != EXPECTED_N:
        raise ValueError(
            "Image count does not match the specified cohort."
        )

    return image_paths, mask_image, mask_data


# ============================================================
# 5. Construct the GLM design matrix
# ============================================================

def build_design(metadata, variables, interaction_flag):
    df = metadata.copy()

    # Center continuous predictors within the selected cohort.
    df["Age_Years"] -= df["Age_Years"].mean()
    df["Weight"] -= df["Weight"].mean()

    df["Sex"] = df["Sex"].map({
        "male": -1,
        "female": 1,
    })

    df["APOE_type"] = df["Genotype"].str.extract(
        r"APOE(\d{2})",
        expand=False,
    )

    df["APOE2"] = (df["APOE_type"] == "22").astype(int)
    df["APOE4"] = (df["APOE_type"] == "44").astype(int)

    df["HN_effect"] = (
        df["Genotype"]
        .str.contains("HN", regex=False)
        .map({True: 1, False: -1})
    )

    variable_map = {
        "Age_Years": ["Age_Years"],
        "Weight": ["Weight"],
        "Sex": ["Sex"],
        "APOE": ["APOE2", "APOE4"],
        "HN": ["HN_effect"],
    }

    # Diet is encoded only when explicitly requested.
    # Lifestyle is not included in these model specifications.
    if "Diet" in variables:
        diet_dummies = pd.get_dummies(
            df["Diet"],
            prefix="Diet",
            drop_first=True,
        )

        if diet_dummies.shape[1] == 0:
            raise ValueError(
                "Diet analysis requires more than one diet category."
            )

        df = pd.concat([df, diet_dummies], axis=1)
        variable_map["Diet"] = list(diet_dummies.columns)

    interaction_columns = []

    if interaction_flag:
        variable_a, variable_b = sorted(variables)

        for column_a in variable_map[variable_a]:
            for column_b in variable_map[variable_b]:
                interaction_name = "_x_".join(
                    sorted([column_a, column_b])
                )

                df[interaction_name] = (
                    df[column_a] * df[column_b]
                )

                interaction_columns.append(interaction_name)

    design_columns = []

    # Include each requested effect's constituent columns.
    for variable in variables:
        design_columns.extend(variable_map[variable])

    # Interaction models retain both constituent main effects.
    if interaction_flag:
        design_columns.extend(interaction_columns)

    # A tested age/sex/weight term is included once as the tested term,
    # rather than being added again as a duplicate nuisance column.
    for covariate in MANDATORY_COVARIATES:
        if covariate not in variables:
            design_columns.extend(variable_map[covariate])

    design_columns = list(dict.fromkeys(design_columns))

    design = df[design_columns].astype(float).copy()
    design.insert(0, "intercept", 1.0)

    if len(design) != EXPECTED_N:
        raise ValueError(
            "Design matrix does not contain the complete selected cohort."
        )

    if not np.isfinite(design.to_numpy()).all():
        raise ValueError(
            "Design matrix contains missing or nonfinite values. "
            "No mice have been dropped."
        )

    rank = np.linalg.matrix_rank(design.to_numpy())

    if rank != design.shape[1]:
        raise ValueError(
            f"Rank-deficient design: rank {rank}, "
            f"{design.shape[1]} columns. "
            "Check the cohort and requested model."
        )

    if design.shape[0] <= design.shape[1]:
        raise ValueError(
            "The model has no positive residual degrees of freedom."
        )

    return design, variable_map, interaction_columns


# ============================================================
# 6. Define the requested contrasts
# ============================================================

def build_contrasts(
    design,
    variables,
    interaction_flag,
    variable_map,
    interaction_columns,
):
    columns = list(design.columns)

    def make_contrast(weights):
        vector = np.zeros(len(columns))

        for name, value in weights.items():
            vector[columns.index(name)] = value

        return vector

    contrasts = {}

    if interaction_flag:
        for column in interaction_columns:
            contrasts[column] = make_contrast({column: 1})

    else:
        for variable in variables:
            if variable == "APOE":
                contrasts["APOE4_vs_3"] = make_contrast({
                    "APOE4": 1,
                })

                contrasts["APOE2_vs_3"] = make_contrast({
                    "APOE2": 1,
                })

            else:
                for column in variable_map[variable]:
                    contrasts[column] = make_contrast({
                        column: 1,
                    })

    return contrasts


# ============================================================
# 7. Fit the model and save contrast maps
# ============================================================

def main():
    method, qsm_sign, variables, interaction_flag = parse_arguments()

    (
        method_tag,
        image_directory,
        filename_tag,
        prefix,
        output_directory,
    ) = analysis_paths(
        method,
        qsm_sign,
        variables,
        interaction_flag,
    )

    log(f"Script: {Path(__file__).resolve()}")
    log(f"Cohort CSV: {COHORT_CSV}")
    log(f"Required cohort size: {EXPECTED_N}")
    log(f"Analysis: {method_tag} | {variables}")
    log(f"Interaction model: {interaction_flag}")
    log(f"Output directory: {output_directory}")

    metadata = load_cohort(variables)

    design, variable_map, interaction_columns = build_design(
        metadata,
        variables,
        interaction_flag,
    )

    contrasts = build_contrasts(
        design,
        variables,
        interaction_flag,
        variable_map,
        interaction_columns,
    )

    image_paths, mask_image, mask_data = validate_images(
        metadata,
        image_directory,
        filename_tag,
    )

    output_directory.mkdir(parents=True, exist_ok=True)

    completion_path = (
        output_directory / f"{prefix}_complete.json"
    )

    # A new attempt is not considered complete until all maps are saved.
    completion_path.unlink(missing_ok=True)

    animals_path = (
        output_directory / f"{prefix}_animals_used.csv"
    )

    # Preserve biological IDs, raw metadata and exact image/model order.
    animals_used = metadata[
        [
            "ID",
            "DWI",
            "Genotype",
            "Sex",
            "Age_Years",
            "Weight",
        ]
    ].copy()

    if "Diet" in variables:
        animals_used["Diet"] = metadata["Diet"]

    animals_used["img_path"] = image_paths
    animals_used.to_csv(animals_path, index=False)

    design_path = (
        output_directory / f"{prefix}_design_matrix.csv"
    )

    design_export = design.copy()
    design_export.insert(0, "ID", metadata["ID"].to_numpy())
    design_export.to_csv(design_path, index=False)

    summary_path = (
        output_directory / f"{prefix}_model_summary.txt"
    )

    summary_lines = [
        "VOXELWISE GLM MODEL SUMMARY",
        "==========================",
        f"Script: {Path(__file__).resolve()}",
        f"Cohort CSV: {COHORT_CSV}",
        f"Cohort SHA256: {sha256_file(COHORT_CSV)}",
        f"Modality: {method_tag}",
        f"Variables: {variables}",
        f"Interaction: {interaction_flag}",
        f"Selected mice: {EXPECTED_N}",
        f"Validated images: {len(image_paths)}",
        f"Design shape: {design.shape}",
        f"Design rank: {np.linalg.matrix_rank(design.to_numpy())}",
        f"Mask voxels: {int(mask_data.sum())}",
        f"FDR q: {FDR_ALPHA}",
        "FDR correction: separately within mask for each contrast",
        "",
        "DESIGN COLUMNS",
        *list(design.columns),
        "",
        "CONTRASTS",
        *[
            f"{name}: {vector.tolist()}"
            for name, vector in contrasts.items()
        ],
        "",
        "This summary records validated inputs and model specification.",
        "Successful completion is recorded separately in _complete.json.",
    ]

    summary_path.write_text(
        "\n".join(summary_lines) + "\n"
    )

    log(f"Final design matrix: {design.shape}")
    log(f"Design columns: {list(design.columns)}")
    log(f"Contrasts: {list(contrasts)}")
    log("Starting Nilearn model fitting.")

    # Passing paths avoids constructing and retaining a separate list
    # of full floating-point image arrays before model fitting.
    #
    # No additional spatial smoothing is requested here. Inputs come
    # from the selected pre-smoothed image directory.
    model = SecondLevelModel(
        mask_img=mask_image,
    ).fit(
        image_paths,
        design_matrix=design,
    )

    log("Model fit returned; starting contrast calculations.")

    output_maps = []

    for contrast_name, contrast_vector in contrasts.items():
        log(f"Computing contrast: {contrast_name}")

        z_map = model.compute_contrast(
            contrast_vector,
            output_type="z_score",
        )

        z_data = z_map.get_fdata()

        if not np.isfinite(z_data[mask_data]).all():
            raise ValueError(
                f"Nonfinite in-mask z scores: {contrast_name}"
            )

        # Retain the established two-sided z-to-P calculation.
        p_data = np.ones_like(z_data)

        p_data[mask_data] = 2 * (
            1 - norm.cdf(np.abs(z_data[mask_data]))
        )

        raw_p_path = output_directory / (
            f"{contrast_name}_{prefix}_uncorrected_p.nii.gz"
        )

        new_img_like(z_map, p_data).to_filename(
            str(raw_p_path)
        )
        output_maps.append(str(raw_p_path))

        log(f"Applying BH FDR: {contrast_name}")

        reject, p_fdr_flat = fdrcorrection(
            p_data[mask_data],
            alpha=FDR_ALPHA,
        )

        p_fdr_full = np.ones_like(z_data)
        significance_mask = np.zeros_like(z_data)

        p_fdr_full[mask_data] = p_fdr_flat
        significance_mask[mask_data] = reject.astype(int)

        fdr_p_path = output_directory / (
            f"{contrast_name}_{prefix}_fdr_q05_p.nii.gz"
        )

        fdr_mask_path = output_directory / (
            f"{contrast_name}_{prefix}_fdr_q05_mask.nii.gz"
        )

        fdr_z_path = output_directory / (
            f"{contrast_name}_{prefix}_fdr_q05_zmap.nii.gz"
        )

        new_img_like(z_map, p_fdr_full).to_filename(
            str(fdr_p_path)
        )

        new_img_like(z_map, significance_mask).to_filename(
            str(fdr_mask_path)
        )

        new_img_like(
            z_map,
            z_data * significance_mask,
        ).to_filename(str(fdr_z_path))

        output_maps.extend([
            str(fdr_p_path),
            str(fdr_mask_path),
            str(fdr_z_path),
        ])

        log(
            f"Saved contrast {contrast_name}: "
            f"{int(reject.sum())} FDR-significant voxels."
        )

        del (
            z_map,
            z_data,
            p_data,
            p_fdr_flat,
            p_fdr_full,
            significance_mask,
            reject,
        )

    completion_record = {
        "status": "complete",
        "prefix": prefix,
        "cohort_csv": str(COHORT_CSV),
        "cohort_sha256": sha256_file(COHORT_CSV),
        "n_mice": len(metadata),
        "design_columns": list(design.columns),
        "contrasts": list(contrasts),
        "output_maps": output_maps,
        "completed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }

    temporary_path = completion_path.with_suffix(".temporary")

    temporary_path.write_text(
        json.dumps(completion_record, indent=2) + "\n"
    )

    os.replace(temporary_path, completion_path)

    log(f"COMPLETE: {prefix}")
    log(f"Results: {output_directory}")


if __name__ == "__main__":
    main()