#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Voxelwise multivariate analysis of a predefined mouse cohort.

At each masked voxel, the requested MRI modalities form a multivariate
response. A full model containing the tested effect is compared with
a reduced model containing the nuisance covariates.

Age and weight are mean-centered within the selected cohort.
Sex is coded male=-1, female=+1. HN is coded absent=0, present=1.
APOE22 and APOE44 use indicator variables with APOE33 as reference.

Pillai's trace summarizes the multivariate effect. Freedman-Lane
permutations add permuted reduced-model residuals to the reduced-model
fitted values. Each permutation uses the same mouse ordering across
modalities and voxel batches.

The maximum Pillai statistic across masked voxels provides voxelwise
family-wise-error-corrected p values for each effect run. Correction
is not pooled across separate effects or modality combinations.

Modality-specific beta maps describe fitted coefficients. Their
significance-masked versions use the omnibus multivariate significance
mask; individual coefficients are not separately significance-tested.

Examples:
    python3 AS_multivariate_VBA_main.py fa,jac Age_Years
    python3 AS_multivariate_VBA_main.py fa,jac APOE
"""

import os

# Limit numerical-library threading within each permutation worker.
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import sys
import re
import time
import gc
import json
from pathlib import Path

import numpy as np
import pandas as pd
import nibabel as nib

from nilearn import image
from joblib import Parallel, delayed


# =====================================================
# 1. COHORT, PATH AND EXECUTION CONFIGURATION
# =====================================================

SCRIPT_DIR = Path(__file__).resolve().parent

BASE_DIR = Path(
    "/mnt/newStor/paros/paros_WORK/aarushi/data"
)

RESULTS_DIR = Path(
    "/mnt/newStor/paros/paros_WORK/aarushi/"
    "results/final_mouse_scripts/MVA_OPT"
)

# The CSV supplies both cohort membership and model metadata.
# Change the filename and expected count together for another cohort.
COHORT_CSV = SCRIPT_DIR / "cohort_164.csv"
EXPECTED_N = 164

N_PERM = 500
N_JOBS = 4
BATCH_SIZE = 100000

CACHE_REDUCED_MODEL = True

# Large disk-backed arrays are computational intermediates.
# Retain them only when needed for troubleshooting.
KEEP_CACHE = False

if len(sys.argv) != 3:
    raise ValueError(
        "Usage: python3 AS_multivariate_VBA_main.py "
        "fa,jac EFFECT"
    )

modalities = sys.argv[1].split(",")
effect = sys.argv[2]

allowed_modalities = {
    "fa", "jac", "ad", "rd", "md", "QSM_pos", "QSM_neg"
}
allowed_effects = {
    "Age_Years", "Sex", "Weight", "APOE", "HN"
}

if (
    len(modalities) < 2
    or len(set(modalities)) != len(modalities)
    or not set(modalities).issubset(allowed_modalities)
):
    raise ValueError(
        "Specify at least two distinct supported modalities."
    )

if effect not in allowed_effects:
    raise ValueError(f"Unsupported effect: {effect}")

if N_PERM < 1 or BATCH_SIZE < 1:
    raise ValueError("N_PERM and BATCH_SIZE must be positive.")

OUT_DIR = RESULTS_DIR / "_".join(modalities) / effect


def log(message):
    print(
        f"[{time.strftime('%H:%M:%S')}] {message}",
        flush=True,
    )


# =====================================================
# 2. LOAD AND VALIDATE THE SELECTED COHORT
# =====================================================

df = pd.read_csv(COHORT_CSV, dtype=str)

required_columns = [
    "ID", "DWI", "Age_Years", "Weight", "Sex", "Genotype"
]

missing_columns = [
    column for column in required_columns
    if column not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing metadata columns: {missing_columns}"
    )

for column in required_columns:
    df[column] = df[column].str.strip()

    missing = (
        df[column].isna()
        | df[column].eq("")
    )

    if missing.any():
        raise ValueError(
            f"Missing {column} in CSV rows "
            f"{(df.index[missing] + 2).tolist()}"
        )

if len(df) != EXPECTED_N:
    raise ValueError(
        f"Expected {EXPECTED_N} mice, found {len(df)} "
        f"in {COHORT_CSV}"
    )

if df["ID"].duplicated().any():
    raise ValueError("Duplicate mouse IDs in cohort CSV.")

if not df["ID"].str.fullmatch(r"N\d+").all():
    raise ValueError(
        "ID must contain complete mouse identifiers."
    )

cohort_ids = df["ID"].tolist()


def normalize_dwi(value):
    match = re.match(r"^(N\d+)(?=$|_|-|\.)", value)
    return match.group(1) if match else None


df["DWI_ID"] = df["DWI"].apply(normalize_dwi)

if df["DWI_ID"].tolist() != cohort_ids:
    raise ValueError(
        "DWI identifiers do not match the cohort ID column."
    )

for column in ["Age_Years", "Weight"]:
    df[column] = pd.to_numeric(
        df[column], errors="coerce"
    )

    invalid = (
        ~np.isfinite(df[column])
        | (df[column] <= 0)
    )

    if invalid.any():
        raise ValueError(
            f"Invalid {column} for mice: "
            f"{df.loc[invalid, 'ID'].tolist()}"
        )

df["Sex"] = (
    df["Sex"]
    .str.lower()
    .replace({"m": "male", "f": "female"})
)

if not df["Sex"].isin(["male", "female"]).all():
    raise ValueError(
        "Sex must identify male or female for every mouse."
    )

valid_genotype = df["Genotype"].str.fullmatch(
    r"APOE(22|33|44)(HN)?"
)

if not valid_genotype.all():
    raise ValueError(
        "Each genotype must explicitly specify APOE22, "
        "APOE33 or APOE44, optionally followed by HN. "
        f"Invalid mice: {df.loc[~valid_genotype, 'ID'].tolist()}"
    )

# Preserve the CSV inclusion order throughout the analysis.
df = df.reset_index(drop=True)

df["Sex"] = df["Sex"].map({
    "male": -1,
    "female": 1,
})

df["APOE_type"] = df["Genotype"].str.extract(
    r"APOE(\d{2})"
)

df["APOE2"] = (
    df["APOE_type"] == "22"
).astype(np.float32)

df["APOE4"] = (
    df["APOE_type"] == "44"
).astype(np.float32)

# HN uses 0/1 coding in this multivariate model.
df["HN_effect"] = (
    df["Genotype"]
    .str.contains("HN", na=False)
    .astype(np.float32)
)

df["Age_Years"] -= df["Age_Years"].mean()
df["Weight"] -= df["Weight"].mean()

n = len(df)
id_index = {
    sid: index for index, sid in enumerate(df["ID"])
}


# =====================================================
# 3. LOAD THE ANALYSIS MASK
# =====================================================

mask_path = BASE_DIR / "median_images/MDT_mask_e3.nii"
mask_img = image.load_img(str(mask_path))
mask_values = mask_img.get_fdata()

if not np.isfinite(mask_values).all():
    raise ValueError("Mask contains nonfinite values.")

mask = mask_values.astype(bool)
n_vox = int(mask.sum())

if n_vox == 0:
    raise ValueError("Analysis mask is empty.")


# =====================================================
# 4. REQUIRE COMPLETE MULTIMODAL IMAGE COVERAGE
# =====================================================

def modality_folder(modality):
    if modality in ["QSM_pos", "QSM_neg"]:
        polarity = modality.split("_")[1]
        return BASE_DIR / f"QSM_smoothed_0.2mm_{polarity}"

    return BASE_DIR / f"{modality}_smoothed_0.2mm"


def get_file_map(modality):
    """
    Require exactly one valid image per selected mouse.

    Files for mice outside the CSV cohort are not included.
    Missing, duplicate or invalid selected images stop execution.
    """
    folder = modality_folder(modality)

    if not folder.is_dir():
        raise FileNotFoundError(folder)

    candidates = {sid: [] for sid in cohort_ids}

    for path in sorted(folder.glob("*.nii.gz")):
        match = re.match(
            r"^(N\d+)(?=$|_|-|\.)", path.name
        )

        if match and match.group(1) in candidates:
            candidates[match.group(1)].append(path)

    file_map = {}

    for sid in cohort_ids:
        matches = candidates[sid]

        if len(matches) != 1:
            raise ValueError(
                f"{modality}/{sid}: expected exactly one image, "
                f"found {len(matches)}: "
                f"{[path.name for path in matches]}"
            )

        path = matches[0]
        img = nib.load(str(path))

        if img.shape != mask_img.shape:
            raise ValueError(
                f"Image/mask shape mismatch: {path}"
            )

        if not np.allclose(img.affine, mask_img.affine):
            raise ValueError(
                f"Image/mask affine mismatch: {path}"
            )

        values = np.asarray(
            img.dataobj, dtype=np.float32
        )[mask]

        if not np.isfinite(values).all():
            raise ValueError(
                f"Nonfinite masked image values: {path}"
            )

        if not np.any(values != 0):
            raise ValueError(
                f"All-zero masked image: {path}"
            )

        file_map[sid] = path

    log(
        f"{modality}: verified {len(file_map)} "
        "selected mouse images"
    )

    return file_map


file_maps = {
    modality: get_file_map(modality)
    for modality in modalities
}

if df["ID"].tolist() != cohort_ids:
    raise ValueError("Cohort membership/order changed.")


# =====================================================
# 5. CONSTRUCT REDUCED AND FULL DESIGN MATRICES
# =====================================================

def build_design(effect):
    covariates = ["Age_Years", "Sex", "Weight"]

    if effect == "Age_Years":
        test_terms = ["Age_Years"]
        covariates.remove("Age_Years")

    elif effect == "Sex":
        test_terms = ["Sex"]
        covariates.remove("Sex")

    elif effect == "Weight":
        test_terms = ["Weight"]
        covariates.remove("Weight")

    elif effect == "APOE":
        # Joint test of both genotype indicators.
        test_terms = ["APOE2", "APOE4"]

    elif effect == "HN":
        test_terms = ["HN_effect"]

    Xr = np.column_stack([
        np.ones(n),
        df[covariates].to_numpy(np.float32),
    ])

    Xf = np.column_stack([
        np.ones(n),
        df[covariates + test_terms].to_numpy(np.float32),
    ])

    return (
        Xr.astype(np.float32),
        Xf.astype(np.float32),
        len(test_terms),
        test_terms,
        covariates,
    )


Xr, Xf, df1, test, cov = build_design(effect)

if not np.isfinite(Xr).all() or not np.isfinite(Xf).all():
    raise ValueError(
        "Design matrices contain nonfinite values."
    )

rank_r = np.linalg.matrix_rank(Xr)
rank_f = np.linalg.matrix_rank(Xf)

if rank_r != Xr.shape[1]:
    raise ValueError("Reduced design is rank deficient.")

if rank_f != Xf.shape[1]:
    raise ValueError("Full design is rank deficient.")

if rank_f <= rank_r:
    raise ValueError(
        "Full model is not higher rank than reduced model."
    )

if rank_f >= n:
    raise ValueError(
        "Full model is saturated or nearly saturated."
    )

# Least-squares projection operators for the two nested models.
Pr = np.linalg.solve(Xr.T @ Xr, Xr.T).astype(np.float32)
Pf = np.linalg.solve(Xf.T @ Xf, Xf.T).astype(np.float32)


# =====================================================
# 6. RECORD COHORT AND MODEL SPECIFICATION
# =====================================================

OUT_DIR.mkdir(parents=True, exist_ok=True)

df[
    [
        "ID", "DWI", "Genotype", "Age_Years", "Weight",
        "Sex", "APOE2", "APOE4", "HN_effect",
    ]
].to_csv(
    OUT_DIR / "subjects_and_centered_covariates.csv",
    index=False,
)

# Subject IDs accompany the matrices so row alignment is explicit.
reduced_export = pd.DataFrame(
    Xr, columns=["intercept"] + cov
)
reduced_export.insert(0, "ID", cohort_ids)
reduced_export.to_csv(
    OUT_DIR / "design_reduced.csv", index=False
)

full_export = pd.DataFrame(
    Xf, columns=["intercept"] + cov + test
)
full_export.insert(0, "ID", cohort_ids)
full_export.to_csv(
    OUT_DIR / "design_full.csv", index=False
)

with (OUT_DIR / "design_columns.json").open("w") as handle:
    json.dump(
        {
            "metadata_source": str(COHORT_CSV),
            "test_terms": test,
            "covariates": cov,
            "sex_coding": {"male": -1, "female": 1},
            "HN_coding": {"absent": 0, "present": 1},
            "APOE_reference": "APOE33",
            "continuous_covariates": "cohort mean-centered",
        },
        handle,
        indent=2,
    )
    handle.write("\n")

log("START MULTIVARIATE VOXELWISE MANOVA")
log(f"Modalities: {modalities}")
log(f"Effect: {effect}")
log(f"Subjects: {n}")
log(f"Masked voxels: {n_vox:,}")
log(f"Permutations: {N_PERM}")
log(f"Reduced covariates: {cov}")
log(f"Test terms: {test}")
log(f"Reduced rank: {rank_r}")
log(f"Full rank: {rank_f}")


# =====================================================
# 7. LOAD AND STANDARDIZE MULTIVARIATE RESPONSES
# =====================================================

n_modalities = len(modalities)

Y_path = OUT_DIR / "Y_memmap.dat"

Y = np.memmap(
    Y_path,
    dtype=np.float32,
    mode="w+",
    shape=(n, n_vox, n_modalities),
)

for k, modality in enumerate(modalities):
    log(f"Loading modality: {modality}")

    block = np.zeros(
        (n, n_vox), dtype=np.float32
    )

    for sid in cohort_ids:
        img = nib.load(str(file_maps[modality][sid]))
        block[id_index[sid]] = np.asarray(
            img.dataobj, dtype=np.float32
        )[mask]

    # Standardize each modality at each voxel across the cohort.
    # Retain the small denominator offset used by this pipeline.
    block -= block.mean(axis=0)
    block /= block.std(axis=0) + 1e-8

    Y[:, :, k] = block
    Y.flush()

    del block
    gc.collect()

log(f"Response array shape: {Y.shape}")


# =====================================================
# 8. CALCULATE PILLAI'S TRACE IN VOXEL BATCHES
# =====================================================

def pillai_from_batch(Yb):
    Br = np.einsum(
        "rn,nbp->rbp", Pr, Yb, optimize=True
    )
    Bf = np.einsum(
        "fn,nbp->fbp", Pf, Yb, optimize=True
    )

    fit_r = np.einsum(
        "nr,rbp->nbp", Xr, Br, optimize=True
    )
    fit_f = np.einsum(
        "nf,fbp->nbp", Xf, Bf, optimize=True
    )

    diff = fit_f - fit_r
    resid = Yb - fit_f

    H = np.einsum(
        "nbp,nbq->bpq", diff, diff, optimize=True
    )
    E = np.einsum(
        "nbp,nbq->bpq", resid, resid, optimize=True
    )

    HE_inv = np.linalg.pinv(H + E)

    stat = np.einsum(
        "bij,bji->b", H, HE_inv, optimize=True
    )

    # Tested coefficients are the final rows of the full design.
    betas = np.transpose(
        Bf[-df1:, :, :], (1, 0, 2)
    )

    return (
        stat.astype(np.float32),
        betas.astype(np.float32),
    )


log("Computing observed Pillai statistics and beta maps")

stat_obs = np.zeros(n_vox, dtype=np.float32)
beta_maps = np.zeros(
    (n_vox, df1, n_modalities),
    dtype=np.float32,
)

for start in range(0, n_vox, BATCH_SIZE):
    end = min(start + BATCH_SIZE, n_vox)

    Yb = np.asarray(
        Y[:, start:end, :], dtype=np.float32
    )

    stat_obs[start:end], beta_maps[start:end] = (
        pillai_from_batch(Yb)
    )

    del Yb

if (
    not np.isfinite(stat_obs).all()
    or not np.isfinite(beta_maps).all()
):
    raise ValueError(
        "Observed statistics or coefficients are nonfinite."
    )


# =====================================================
# 9. CACHE REDUCED-MODEL FITS AND RESIDUALS
# =====================================================

fit_r_path = OUT_DIR / "Y_reduced_fit_memmap.dat"
resid_r_path = OUT_DIR / "Y_reduced_resid_memmap.dat"

if CACHE_REDUCED_MODEL:
    log("Caching reduced-model fits and residuals")

    Y_fit_r = np.memmap(
        fit_r_path,
        dtype=np.float32,
        mode="w+",
        shape=(n, n_vox, n_modalities),
    )

    Y_resid_r = np.memmap(
        resid_r_path,
        dtype=np.float32,
        mode="w+",
        shape=(n, n_vox, n_modalities),
    )

    for start in range(0, n_vox, BATCH_SIZE):
        end = min(start + BATCH_SIZE, n_vox)

        Yb = np.asarray(
            Y[:, start:end, :], dtype=np.float32
        )

        Br = np.einsum(
            "rn,nbp->rbp", Pr, Yb, optimize=True
        )
        fit_r = np.einsum(
            "nr,rbp->nbp", Xr, Br, optimize=True
        )

        Y_fit_r[:, start:end, :] = fit_r
        Y_resid_r[:, start:end, :] = Yb - fit_r

        del Yb, Br, fit_r
        gc.collect()

    Y_fit_r.flush()
    Y_resid_r.flush()

else:
    Y_fit_r = None
    Y_resid_r = None


# =====================================================
# 10. FREEDMAN-LANE MAXIMUM-STATISTIC PERMUTATIONS
# =====================================================

log("Running Freedman-Lane permutations")

start_time = time.time()


def perm_one(seed):
    rng = np.random.default_rng(seed)

    # One permutation of mice is shared across all voxels
    # and modalities, preserving their joint response structure.
    idx = rng.permutation(n)
    max_stat = -np.inf

    for start in range(0, n_vox, BATCH_SIZE):
        end = min(start + BATCH_SIZE, n_vox)

        if CACHE_REDUCED_MODEL:
            fitted_r = np.asarray(
                Y_fit_r[:, start:end, :],
                dtype=np.float32,
            )
            resid_r = np.asarray(
                Y_resid_r[:, start:end, :],
                dtype=np.float32,
            )

        else:
            Yb0 = np.asarray(
                Y[:, start:end, :],
                dtype=np.float32,
            )

            Br = np.einsum(
                "rn,nbp->rbp", Pr, Yb0, optimize=True
            )
            fitted_r = np.einsum(
                "nr,rbp->nbp", Xr, Br, optimize=True
            )
            resid_r = Yb0 - fitted_r

        Yp = fitted_r + resid_r[idx, :]
        stat, _ = pillai_from_batch(Yp)

        if not np.isfinite(stat).all():
            raise ValueError(
                f"Nonfinite statistic in permutation seed {seed}."
            )

        batch_max = float(np.max(stat))
        if batch_max > max_stat:
            max_stat = batch_max

        del fitted_r, resid_r, Yp, stat

    if seed % 5 == 0:
        elapsed = (time.time() - start_time) / 60
        log(
            f"Finished permutation {seed + 1}/{N_PERM} "
            f"| elapsed {elapsed:.1f} min"
        )

    return max_stat


seeds = np.arange(N_PERM)

max_perm = Parallel(n_jobs=N_JOBS)(
    delayed(perm_one)(int(seed))
    for seed in seeds
)

max_perm = np.asarray(
    max_perm, dtype=np.float32
)

if not np.isfinite(max_perm).all():
    raise ValueError("Permutation maxima contain nonfinite values.")


# =====================================================
# 11. VOXELWISE FWE-CORRECTED P VALUES
# =====================================================

log("Computing FWE-corrected p values")

pvals = np.zeros(n_vox, dtype=np.float32)

for start in range(0, n_vox, BATCH_SIZE):
    end = min(start + BATCH_SIZE, n_vox)

    pvals[start:end] = (
        np.sum(
            max_perm[:, None]
            >= stat_obs[None, start:end],
            axis=0,
        ) + 1
    ) / (N_PERM + 1)

sig = pvals < 0.05

pillai_thr = np.zeros_like(stat_obs)
pillai_thr[sig] = stat_obs[sig]

sig_map = sig.astype(np.float32)

log(
    "Significant voxels at FWE p < 0.05: "
    f"{int(sig.sum()):,}"
)


# =====================================================
# 12. SAVE INFERENCE AND COEFFICIENT MAPS
# =====================================================

def save(vec, name):
    # Background values remain zero for all exported maps.
    # Therefore p_fwe must be interpreted within the analysis mask.
    data = np.zeros(mask.shape, dtype=np.float32)
    data[mask] = vec.astype(np.float32)

    nib.save(
        nib.Nifti1Image(data, mask_img.affine),
        str(OUT_DIR / f"{name}.nii.gz"),
    )


save(stat_obs, "pillai")
save(pvals, "p_fwe")
save(pillai_thr, "pillai_fwe05")
save(sig_map, "sig_fwe05")

# Coefficients are exported for each tested term and modality.
# Masked coefficients use the omnibus multivariate significance mask.
for j, term in enumerate(test):
    for k, modality in enumerate(modalities):
        beta = beta_maps[:, j, k]

        beta_masked = np.zeros_like(beta)
        beta_masked[sig] = beta[sig]

        save(
            beta,
            f"beta_{term}_{modality}",
        )
        save(
            beta_masked,
            f"beta_{term}_{modality}_masked_fwe05",
        )

np.save(OUT_DIR / "max_perm.npy", max_perm)


# =====================================================
# 13. SAVE THE ANALYSIS SUMMARY
# =====================================================

with (OUT_DIR / "summary.txt").open("w") as handle:
    handle.write("Voxelwise multivariate MANOVA\n")
    handle.write("Statistic: Pillai trace\n")
    handle.write(
        "Inference: Freedman-Lane maximum-statistic "
        "permutation FWE\n\n"
    )

    handle.write(f"Metadata source: {COHORT_CSV}\n")
    handle.write(f"Effect: {effect}\n")
    handle.write(f"Modalities: {','.join(modalities)}\n")
    handle.write(f"Subjects: {n}\n")
    handle.write("No selected mice were dropped.\n")
    handle.write(f"Mask: {mask_path}\n")
    handle.write(f"Masked voxels: {n_vox}\n")
    handle.write(f"Permutations: {N_PERM}\n")
    handle.write(
        "Permutation seeds: integers 0 through "
        f"{N_PERM - 1}\n"
    )
    handle.write(f"Batch size: {BATCH_SIZE}\n")
    handle.write(f"Permutation workers: {N_JOBS}\n")
    handle.write(f"Reduced covariates: {cov}\n")
    handle.write(f"Test terms: {test}\n")
    handle.write(f"Reduced rank: {rank_r}\n")
    handle.write(f"Full rank: {rank_f}\n")
    handle.write(
        f"Significant voxels FWE p < 0.05: {int(sig.sum())}\n\n"
    )

    handle.write(
        "Correction is across masked voxels within this effect run.\n"
    )
    handle.write(
        "Masked beta maps reflect omnibus significance, "
        "not separate coefficient tests.\n"
    )
    handle.write(
        "p_fwe is zero outside the mask; "
        "interpret p values only within the mask.\n\n"
    )

    handle.write("Primary inference maps:\n")
    for name in [
        "pillai", "p_fwe", "pillai_fwe05", "sig_fwe05"
    ]:
        handle.write(f"  {name}.nii.gz\n")

    handle.write("\nCoefficient maps:\n")
    for term in test:
        for modality in modalities:
            handle.write(
                f"  beta_{term}_{modality}.nii.gz\n"
            )
            handle.write(
                f"  beta_{term}_{modality}_masked_fwe05.nii.gz\n"
            )

    handle.write(
        "\nPermutation maxima: max_perm.npy\n"
    )


# =====================================================
# 14. RELEASE WORKING ARRAYS AFTER SUCCESSFUL EXPORT
# =====================================================

# Exceptions before this point leave caches available for inspection.
Y.flush()

if CACHE_REDUCED_MODEL:
    Y_fit_r.flush()
    Y_resid_r.flush()
    del Y_fit_r, Y_resid_r

del Y
gc.collect()

if not KEEP_CACHE:
    cache_paths = [Y_path]

    if CACHE_REDUCED_MODEL:
        cache_paths.extend([
            fit_r_path,
            resid_r_path,
        ])

    for path in cache_paths:
        path.unlink(missing_ok=True)

log(f"DONE. Results saved to: {OUT_DIR}")