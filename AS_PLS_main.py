#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Multimodal voxelwise PLS prediction and matched component sensitivity.

COHORT
The selected CSV defines inclusion and mouse order. Every selected mouse
must have valid metadata and one image for every requested modality.
Missing selected inputs stop execution rather than remove mice.

PREDICTION
Separate single-response models predict age, weight, sex, APOE2, APOE4
and HN. Five-fold CV is repeated four times using target-independent
splits shared across factors, component counts and randomized datasets.

Within each training fold:
  1. Fit imaging and target nuisance regressions.
  2. Apply them to training and held-out mice.
  3. Screen residual imaging features by training-fold variance.
  4. Standardize imaging and residual targets using training values.
  5. Fit PLS and predict held-out residual targets.

Nuisance variables are age, sex and weight, excluding the tested target
when it is one of these variables.

Primary performance is partial Q² = 1 - sum((y_true_resid-y_pred_resid)**2)
/ sum(y_true_resid**2), pooling ALL held-out rows over five folds/four repeats.
The zero residual prediction is the training-fitted nuisance-only baseline.
Mouse-averaged R² remains a secondary descriptive ensemble measure. Repeated
predictions do not constitute independent mice.

COMPONENT SENSITIVITY
Matched 1/2/3-component predictions come from a common PLS fit per fold.
Two components remain the primary model. The comparison is descriptive,
not nested component selection.

REGIONAL INTERPRETATION
Normalized voxel weights are averaged within atlas Level_4 regions.
Regional profiles are sign-aligned to the first fold per component.
Whole-data latent scores are saved directly and are in-sample summaries.

PERMUTATIONS
The two-component test uses a Freedman-Lane-style imaging null:
    X* = fitted nuisance values + permuted imaging residual vectors.

One mouse permutation is shared across all imaging features. Targets
and nuisance variables remain fixed. Each randomized dataset undergoes
the same fold-specific prediction procedure.

This approximate conditional test requires an adequate linear imaging
nuisance model and exchangeable mouse-level residual vectors. It does
not automatically accommodate cage/litter dependence.

Observed and null statistics both use five folds and four repeats.
Raw P values are reported per factor. BH values are produced when all
six primary-factor tests are available.

COMPUTATION
Raw imaging and null nuisance coefficients are cached on disk.
Each worker still requires substantial memory for fitting arrays.

Launch after agreement on Q²:
    APPROVE_Q2=yes bash AS_PLS_main.sh

Use AS_PLS_main.sh to order preparation, fitting, pilot, arrays and merge.
Manual stages require the same --results-base throughout.

Array permutations use --start (inclusive) and --stop (exclusive); each range
writes separate checkpoint files. Only --mode merge produces canonical P values.
The launcher supplies these arguments. Fit mode runs all six factors.
The retained --permutations option is a legacy CLI field; array ranges determine
work, and --total-permutations controls complete-coverage verification at merge.
"""

import os

# Set these before importing numerical libraries.
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import argparse
import contextlib
import fcntl
import resource
import socket
import threading
import hashlib
import json
import re
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import sklearn

from joblib import Parallel, delayed
from sklearn.cross_decomposition import PLSRegression
from sklearn.metrics import r2_score
from sklearn.model_selection import RepeatedKFold
from threadpoolctl import threadpool_limits


# ============================================================
# 1. Configuration
# ============================================================

HERE = Path(__file__).resolve().parent
PROJECT = Path("/mnt/newStor/paros/paros_WORK/aarushi")
DATA_DIR = PROJECT / "data"
RESULTS_DIR = PROJECT / "results/final_mouse_scripts/PLS_Q2_final"

DEFAULT_COHORT = HERE / "cohort_164.csv"
DEFAULT_EXPECTED_N = 164

MODALITIES = [
    "fa", "jac", "QSM_pos", "QSM_neg", "ad", "rd", "md"
]

FACTORS = [
    "Age_Years", "Weight", "Sex", "APOE2", "APOE4", "HN_effect"
]

BINARY_FACTORS = {"Sex", "APOE2", "APOE4", "HN_effect"}

N_SPLITS = 5
N_REPEATS = 4
RANDOM_SEED = 0

# Applied to residual imaging in its input units, before standardization.
SD_THRESHOLD = 1e-3
FEATURE_BLOCK_SIZE = 25000

MASK_PATH = DATA_DIR / "median_images/MDT_mask_e3.nii"
ATLAS_PATH = (
    DATA_DIR
    / "median_images/labels_MDT/MDT_chass_symmetric3_labels.nii.gz"
)
ATLAS_LEGEND = (
    DATA_DIR
    / "median_images/labels_MDT/CHASSSYMM3AtlasLegends021826.csv"
)


def log(message):
    print(
        f"[{time.strftime('%H:%M:%S')}] {message}",
        flush=True,
    )


def write_json(path, value):
    """Replace JSON atomically after successful serialization."""
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".temporary")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    os.replace(temporary, path)


def atomic_csv(frame, path):
    path = Path(path)
    temporary = path.with_suffix(".temporary.csv")
    frame.to_csv(temporary, index=False)
    os.replace(temporary, path)


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def component_folder(components):
    if components == 2:
        return RESULTS_DIR / "PLS_LV1_LV2"
    return (
        RESULTS_DIR
        / "PLS_component_sensitivity"
        / f"components_{components}"
    )


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Matched PLS fits and nuisance-aware imaging randomization."
        )
    )
    parser.add_argument(
        "--mode", choices=["prepare", "fit", "permutations", "pilot-check", "merge"], default="fit"
    )
    parser.add_argument(
        "--cohort", type=Path, default=DEFAULT_COHORT
    )
    parser.add_argument(
        "--expected-n", type=int, default=DEFAULT_EXPECTED_N
    )
    parser.add_argument(
        "--components",
        type=int,
        nargs="+",
        choices=[1, 2, 3],
        default=[1, 2, 3],
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=1,
        help="Positive worker count; increase only if RAM permits.",
    )
    parser.add_argument("--factor", choices=FACTORS)
    parser.add_argument(
        "--permutations",
        type=int,
        default=50,
        help="Desired TOTAL null draws, including saved draws.",
    )
    parser.add_argument(
        "--perm-repeats", type=int, choices=[4], default=4
    )
    parser.add_argument(
        "--permutation-scope",
        choices=["nuisance-aware-imaging"],
    )
    parser.add_argument(
        "--remove-cache",
        action="store_true",
        help=(
            "Remove the raw imaging memmap after successful execution. "
            "Normally retain it between permutation batches."
        ),
    )

    parser.add_argument("--results-base", type=Path, default=RESULTS_DIR,
                        help="Use a new run directory; do not mix old R² nulls with Q².")
    parser.add_argument("--phase", choices=["pilot", "final"], default="final")
    parser.add_argument("--start", type=int, default=0, help="First permutation index, inclusive.")
    parser.add_argument("--stop", type=int, help="Last permutation index, exclusive.")
    parser.add_argument("--total-permutations", type=int, default=500)
    parser.add_argument("--memory-gb", type=float, default=96)
    parser.add_argument("--max-concurrent", type=int, default=2)
    parser.add_argument("--chunk-size", type=int, default=10)
    parser.add_argument("--task-hours", type=float, default=72)
    parser.add_argument("--max-total-hours", type=float, default=96)
    parser.add_argument("--run-start-epoch", type=float, default=None)
    parser.add_argument("--queue-reserve-hours", type=float, default=12)
    parser.add_argument("--approve-q2", action="store_true",
                        help="Records that Q² and the full permutation run have been approved.")
    args = parser.parse_args()

    if args.jobs < 1:
        parser.error("--jobs must be positive.")
    if args.expected_n < N_SPLITS:
        parser.error("Cohort is too small for the configured CV.")
    if len(args.components) != len(set(args.components)):
        parser.error("Component counts must not be duplicated.")

    if args.total_permutations < 1 or args.chunk_size < 1 or args.max_concurrent < 1:
        parser.error("Permutation total, chunk size and concurrency must be positive.")
    if args.mode == "permutations":
        if (
            not args.factor
            or args.permutation_scope != "nuisance-aware-imaging"
        ):
            parser.error(
                "Permutation mode requires --factor and "
                "--permutation-scope nuisance-aware-imaging."
            )
        if args.components != [2]:
            parser.error(
                "Permutation inference is implemented for the "
                "two-component primary model. Use --components 2."
            )
        if args.permutations < 1:
            parser.error("--permutations must be positive.")

    if args.mode == "permutations":
        if args.jobs != 1 or args.stop is None or not (0 <= args.start < args.stop):
            parser.error("Array tasks require --jobs 1 and 0 <= --start < --stop.")
        if args.phase == "final" and not args.approve_q2:
            parser.error("Final permutations require --approve-q2 after statistic review.")
    if args.remove_cache:
        parser.error("Keep the imaging cache throughout this dependent workflow.")
    return args


# ============================================================
# 2. Cohort validation and target coding
# ============================================================

def load_cohort(path, expected_n):
    meta = pd.read_csv(path, dtype=str)
    required = [
        "ID", "DWI", "Age_Years", "Weight", "Sex", "Genotype"
    ]

    absent = [column for column in required if column not in meta]
    if absent:
        raise ValueError(f"Missing metadata columns: {absent}")

    for column in required:
        meta[column] = meta[column].str.strip()
        missing = meta[column].isna() | meta[column].eq("")
        if missing.any():
            raise ValueError(
                f"Missing {column} in CSV rows "
                f"{(meta.index[missing] + 2).tolist()}"
            )

    if len(meta) != expected_n:
        raise ValueError(
            f"Expected {expected_n} mice, found {len(meta)}."
        )

    if (
        meta["ID"].duplicated().any()
        or not meta["ID"].str.fullmatch(r"N\d+").all()
    ):
        raise ValueError("Invalid or duplicate cohort IDs.")

    dwi_id = meta["DWI"].str.extract(
        r"^(N\d+)(?:$|_|-|\.)", expand=False
    )
    if not dwi_id.eq(meta["ID"]).all():
        raise ValueError(
            "DWI identifiers disagree with mouse IDs."
        )

    for column in ["Age_Years", "Weight"]:
        values = pd.to_numeric(meta[column], errors="coerce")
        if not np.isfinite(values).all() or (values <= 0).any():
            raise ValueError(f"Invalid {column} values.")
        meta[column] = values

    meta["Sex"] = (
        meta["Sex"]
        .str.lower()
        .replace({"m": "male", "f": "female"})
    )
    if not meta["Sex"].isin(["male", "female"]).all():
        raise ValueError("Invalid sex values.")

    if not meta["Genotype"].str.fullmatch(
        r"APOE(22|33|44)(HN)?"
    ).all():
        raise ValueError(
            "Explicit APOE22/APOE33/APOE44 genotype is required, "
            "optionally followed by HN."
        )

    meta["Sex"] = meta["Sex"].map({"male": -1, "female": 1})

    apoe = meta["Genotype"].str.extract(
        r"APOE(\d{2})", expand=False
    )
    meta["APOE2"] = (apoe == "22").astype(np.int8)
    meta["APOE4"] = (apoe == "44").astype(np.int8)

    meta["HN_effect"] = np.where(
        meta["Genotype"].str.contains("HN"), 1, -1
    )

    for factor in BINARY_FACTORS:
        counts = meta[factor].value_counts()
        if len(counts) != 2 or counts.min() < N_SPLITS:
            raise ValueError(
                f"{factor}: both groups require at least "
                f"{N_SPLITS} mice."
            )

    return meta.reset_index(drop=True)


# ============================================================
# 3. Validate images and prepare reusable raw imaging cache
# ============================================================

def modality_folder(modality):
    if modality.startswith("QSM_"):
        sign = modality.split("_")[1]
        return DATA_DIR / f"QSM_smoothed_0.2mm_{sign}"
    return DATA_DIR / f"{modality}_smoothed_0.2mm"


def check_geometry(img, reference, path):
    if (
        img.shape != reference.shape
        or not np.allclose(img.affine, reference.affine)
    ):
        raise ValueError(f"Image geometry mismatch: {path}")


def prepare_data(meta, cohort_path, readonly=False):
    """
    Prepare a reusable raw imaging memmap.

    Imaging fingerprints use path, size and modification time.
    Metadata and atlas assets use content hashes.
    """
    mask_img = nib.load(str(MASK_PATH))
    mask_values = mask_img.get_fdata()

    if not np.isfinite(mask_values).all():
        raise ValueError("Nonfinite mask values.")

    mask = mask_values.astype(bool)
    if not mask.any():
        raise ValueError("Empty analysis mask.")

    atlas_img = nib.load(str(ATLAS_PATH))
    check_geometry(atlas_img, mask_img, ATLAS_PATH)
    atlas_values = atlas_img.get_fdata()

    if not np.isfinite(atlas_values).all():
        raise ValueError("Nonfinite atlas values.")

    atlas = atlas_values[mask].astype(np.int32)

    legend = pd.read_csv(ATLAS_LEGEND)
    if not {"index2", "Level_4"}.issubset(legend):
        raise ValueError(
            "Atlas legend requires index2 and Level_4."
        )

    legend = legend[["index2", "Level_4"]].dropna().copy()
    legend["index2"] = legend["index2"].astype(int)

    if legend["index2"].duplicated().any():
        raise ValueError("Duplicate atlas indices.")

    lookup = dict(zip(legend["index2"], legend["Level_4"]))
    unknown = set(np.unique(atlas)) - set(lookup) - {0}
    if unknown:
        raise ValueError(
            f"Unmapped atlas indices: {sorted(unknown)}"
        )

    level4 = np.array(
        [lookup.get(index, "unclassified") for index in atlas],
        dtype=object,
    )
    region_names = np.unique(level4)
    region_map = {
        name: index for index, name in enumerate(region_names)
    }
    region_ids = np.array(
        [region_map[name] for name in level4],
        dtype=np.int32,
    )

    image_paths = []
    inventory = []

    for modality in MODALITIES:
        folder = modality_folder(modality)
        if not folder.is_dir():
            raise FileNotFoundError(folder)

        candidates = {sid: [] for sid in meta["ID"]}

        for path in sorted(folder.glob("*.nii.gz")):
            match = re.match(
                r"^(N\d+)_.*\.nii\.gz$", path.name
            )
            if match and match.group(1) in candidates:
                candidates[match.group(1)].append(path)

        paths = []
        for sid in meta["ID"]:
            matches = candidates[sid]
            if len(matches) != 1:
                raise ValueError(
                    f"{modality}/{sid}: expected one image, "
                    f"found {len(matches)}."
                )

            path = matches[0]
            stat = path.stat()
            if stat.st_size == 0:
                raise ValueError(f"Zero-byte image: {path}")
            paths.append(path)
            inventory.append({
                "ID": sid,
                "modality": modality,
                "path": str(path),
                "bytes": stat.st_size,
                "mtime_ns": stat.st_mtime_ns,
            })

        image_paths.append(paths)

    contract = {
        "cohort_sha256": file_hash(cohort_path),
        "mask_sha256": file_hash(MASK_PATH),
        "atlas_sha256": file_hash(ATLAS_PATH),
        "legend_sha256": file_hash(ATLAS_LEGEND),
        "script_sha256": file_hash(__file__),
        "ids": meta["ID"].tolist(),
        "modalities": MODALITIES,
        "images": inventory,
        "folds": N_SPLITS,
        "repeats": N_REPEATS,
        "seed": RANDOM_SEED,
        "sd_threshold": SD_THRESHOLD,
        "preprocessing_version": "training-fold-screening-v2",
        "null_method": (
            "nuisance-aware-imaging-residual-randomization"
        ),
        "numpy_version": np.__version__,
        "sklearn_version": sklearn.__version__,
    }

    identity = hashlib.sha256(
        json.dumps(contract, sort_keys=True).encode()
    ).hexdigest()

    cache = RESULTS_DIR / "PLS_working_cache" / identity
    cache.mkdir(parents=True, exist_ok=True)

    n_vox = int(mask.sum())
    shape = (len(meta), n_vox * len(MODALITIES))
    data_path = cache / "X_memmap.dat"
    complete_path = cache / "complete.json"

    expected_bytes = (
        int(np.prod(shape)) * np.dtype(np.float32).itemsize
    )

    if complete_path.exists():
        saved = json.loads(complete_path.read_text())
        if (
            saved["identity"] != identity
            or saved["shape"] != list(shape)
            or not data_path.exists()
            or data_path.stat().st_size != expected_bytes
        ):
            raise ValueError(
                "Incomplete or damaged imaging cache."
            )
        log("Using validated imaging cache.")

    else:
        if readonly:
            raise RuntimeError("Prepared imaging cache missing; prepare stage must finish first.")
        X = np.memmap(
            data_path,
            dtype=np.float32,
            mode="w+",
            shape=shape,
        )

        for k, paths in enumerate(image_paths):
            log(f"Loading and validating {MODALITIES[k]}")

            for row, path in enumerate(paths):
                img = nib.load(str(path))
                check_geometry(img, mask_img, path)

                values = np.asarray(
                    img.dataobj, dtype=np.float32
                )[mask]

                if (
                    not np.isfinite(values).all()
                    or not np.any(values != 0)
                ):
                    raise ValueError(
                        f"Invalid masked data: {path}"
                    )

                X[row, k * n_vox:(k + 1) * n_vox] = values
                if (row + 1) % 20 == 0 or row + 1 == len(paths):
                    log(f"CACHE {MODALITIES[k]} {row+1}/{len(paths)} validated; peak_RSS={peak_gb():.2f} GiB")

            X.flush()

        del X
        write_json(
            complete_path,
            {"identity": identity, "shape": list(shape)},
        )

    X = np.memmap(
        data_path,
        dtype=np.float32,
        mode="r",
        shape=shape,
    )

    # Global inclusion includes all masked features. Screening is local
    # to each training fold.
    keep_idx = np.arange(shape[1], dtype=np.int64)
    feature_regions = np.tile(region_ids, len(MODALITIES))
    feature_modalities = np.repeat(
        np.arange(len(MODALITIES)), n_vox
    )

    return {
        "X": X,
        "keep_idx": keep_idx,
        "regions": feature_regions,
        "modalities": feature_modalities,
        "region_names": region_names,
        "identity": identity,
        "contract": contract,
        "cache_path": data_path,
    }


# ============================================================
# 4. Nuisance designs and matched CV splits
# ============================================================

def covariate_names(factor):
    return [
        name
        for name in ["Age_Years", "Sex", "Weight"]
        if name != factor
    ]


def covariate_design(training, testing=None):
    training = np.asarray(training, dtype=np.float64)
    mean = training.mean(axis=0)
    sd = training.std(axis=0)
    sd[sd == 0] = 1

    train_design = np.column_stack([
        np.ones(len(training)),
        (training - mean) / sd,
    ])

    if testing is None:
        return train_design

    testing = np.asarray(testing, dtype=np.float64)
    test_design = np.column_stack([
        np.ones(len(testing)),
        (testing - mean) / sd,
    ])

    return train_design, test_design


def make_splits(meta):
    """Target-independent splits shared by all analyses."""
    splitter = RepeatedKFold(
        n_splits=N_SPLITS,
        n_repeats=N_REPEATS,
        random_state=RANDOM_SEED,
    )
    return list(splitter.split(np.arange(len(meta))))


def make_fold_plans(meta, factor):
    """Cache target/nuisance calculations shared across model fits."""
    y = meta[factor].to_numpy(
        dtype=np.float64
    ).reshape(-1, 1)

    cov = meta[covariate_names(factor)].to_numpy(
        dtype=np.float64
    )

    plans = []

    for fold, (train, test) in enumerate(make_splits(meta)):
        Dtr, Dte = covariate_design(cov[train], cov[test])

        if np.linalg.matrix_rank(Dtr) != Dtr.shape[1]:
            raise ValueError(
                f"Rank-deficient nuisance design: "
                f"{factor}, fold {fold + 1}"
            )

        inverse = np.linalg.pinv(Dtr)
        beta_y = inverse @ y[train]
        ytr = y[train] - Dtr @ beta_y
        yte = y[test] - Dte @ beta_y

        y_mean = float(ytr.mean())
        y_sd = float(ytr.std())

        if not np.isfinite(y_sd) or y_sd <= 0:
            raise ValueError(
                f"Invalid training residual target: {factor}"
            )

        plans.append({
            "train": train,
            "test": test,
            "Dtr": Dtr,
            "Dte": Dte,
            "inverse": inverse,
            "ytr_z": (ytr - y_mean) / y_sd,
            "yte_z": (yte - y_mean) / y_sd,
            "y_mean": y_mean,
            "y_sd": y_sd,
            "fold": fold + 1,
            "repeat": fold // N_SPLITS + 1,
            "fold_within_repeat": fold % N_SPLITS + 1,
        })

    return plans


def subject_average(predictions):
    result = (
        predictions
        .groupby(
            ["subject_idx", "subject_id"],
            as_index=False,
        )[["y_true_resid", "y_pred_resid"]]
        .mean()
        .sort_values("subject_idx")
        .reset_index(drop=True)
    )

    result["residual_resid"] = (
        result["y_true_resid"] - result["y_pred_resid"]
    )
    return result


def partial_q2(frame):
    """Pooled held-out improvement over the fold-trained nuisance-only baseline.

    Use all n_mice * n_repeats rows, in residual target units. A zero residual
    prediction is the nuisance-only baseline. Never center the denominator,
    standardize across folds, or average repeats before calculating this score.
    """
    y = frame["y_true_resid"].to_numpy(dtype=float)
    p = frame["y_pred_resid"].to_numpy(dtype=float)
    denominator = float(y @ y)
    if not np.isfinite(y).all() or not np.isfinite(p).all() or denominator <= 0:
        raise ValueError("Undefined held-out partial Q².")
    return float(1 - np.sum((y-p)**2) / denominator)


def prediction_statistics(predictions):
    return {"cv_q2": partial_q2(predictions),
            **performance(subject_average(predictions))}


def peak_gb():
    # Linux getrusage reports peak resident memory in KiB. One process per task.
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2


def performance(frame):
    observed = frame["y_true_resid"].to_numpy()
    predicted = frame["y_pred_resid"].to_numpy()

    if (
        not np.isfinite(observed).all()
        or not np.isfinite(predicted).all()
        or np.var(observed) <= 0
    ):
        raise ValueError(
            "Invalid values for performance calculation."
        )

    return {
        "cv_r2": float(r2_score(observed, predicted)),
        "pearson_r": float(
            np.corrcoef(observed, predicted)[0, 1]
        ),
        "rmse": float(
            np.sqrt(np.mean((observed - predicted) ** 2))
        ),
        "mae": float(
            np.mean(np.abs(observed - predicted))
        ),
    }


# ============================================================
# 5. Null construction and fold-specific imaging preprocessing
# ============================================================

def prepare_null_nuisance_model(meta, data, factor, readonly=False):
    """
    Cache whole-cohort imaging nuisance coefficients for the null.

    The whole-cohort fit defines the randomization construction.
    Predictive preprocessing remains training-fold-specific.
    """
    cov = meta[covariate_names(factor)].to_numpy(
        dtype=np.float64
    )
    design = covariate_design(cov)

    if np.linalg.matrix_rank(design) != design.shape[1]:
        raise ValueError(
            "Rank-deficient null nuisance design."
        )

    inverse = np.linalg.pinv(design)
    names = "_".join(covariate_names(factor))
    cache = data["cache_path"].parent
    coefficient_path = cache / f"null_nuisance_{names}.npy"
    marker = coefficient_path.with_suffix(".complete.json")

    expected = {
        "identity": data["identity"],
        "covariates": covariate_names(factor),
        "shape": [design.shape[1], data["X"].shape[1]],
    }

    if marker.exists():
        if (
            json.loads(marker.read_text()) != expected
            or not coefficient_path.exists()
        ):
            raise ValueError(
                "Null nuisance cache contract mismatch."
            )

        cached = np.load(coefficient_path, mmap_mode="r")
        if list(cached.shape) != expected["shape"]:
            raise ValueError(
                "Null nuisance cache shape mismatch."
            )
        del cached

    else:
        if readonly:
            raise RuntimeError("Prepared nuisance cache missing; prepare stage must finish first.")
        coefficients = np.lib.format.open_memmap(
            coefficient_path,
            mode="w+",
            dtype=np.float64,
            shape=tuple(expected["shape"]),
        )

        for start in range(
            0, data["X"].shape[1], FEATURE_BLOCK_SIZE
        ):
            stop = min(
                start + FEATURE_BLOCK_SIZE,
                data["X"].shape[1],
            )
            block = np.asarray(
                data["X"][:, start:stop],
                dtype=np.float64,
            )
            coefficients[:, start:stop] = inverse @ block

        coefficients.flush()
        del coefficients
        write_json(marker, expected)

    prepared = dict(data)
    prepared["_null_design"] = design
    prepared["_null_coefficients"] = np.load(
        coefficient_path, mmap_mode="r"
    )
    return prepared


def prepare_fold_imaging(data, plan, permutation=None):
    """
    Residualize, screen and scale imaging using training mice.

    Feature blocks limit temporary allocations. Final train/test arrays
    still require substantial RAM per worker.
    """
    train = plan["train"]
    test = plan["test"]
    feature_count = len(data["keep_idx"])

    Xtr = np.empty(
        (len(train), feature_count), dtype=np.float64
    )
    Xte = np.empty(
        (len(test), feature_count), dtype=np.float64
    )

    retained_indices = []
    position = 0

    def read_rows(rows, columns):
        source_rows = (
            rows if permutation is None else permutation[rows]
        )

        block = np.asarray(
            data["X"][np.ix_(source_rows, columns)],
            dtype=np.float64,
        )

        if permutation is not None:
            D = data["_null_design"]
            B = data["_null_coefficients"][:, columns]

            # X* = DB + P(X - DB), generated without a second
            # full imaging matrix.
            block += (D[rows] - D[source_rows]) @ B

        return block

    for start in range(
        0, feature_count, FEATURE_BLOCK_SIZE
    ):
        columns = data["keep_idx"][
            start:start + FEATURE_BLOCK_SIZE
        ]

        training = read_rows(train, columns)
        testing = read_rows(test, columns)

        beta_X = plan["inverse"] @ training
        training -= plan["Dtr"] @ beta_X
        testing -= plan["Dte"] @ beta_X

        mean = training.mean(axis=0)
        sd = training.std(axis=0)

        keep = np.isfinite(sd) & (sd > SD_THRESHOLD)
        count = int(keep.sum())

        if count:
            Xtr[:, position:position + count] = (
                training[:, keep] - mean[keep]
            ) / sd[keep]

            Xte[:, position:position + count] = (
                testing[:, keep] - mean[keep]
            ) / sd[keep]

            retained_indices.append(
                np.arange(start, start + len(columns))[keep]
            )
            position += count

    if position < 3:
        raise ValueError(
            "Fewer than three stable training-fold features."
        )

    Xtr = Xtr[:, :position]
    Xte = Xte[:, :position]

    if (
        not np.isfinite(Xtr).all()
        or not np.isfinite(Xte).all()
    ):
        raise ValueError(
            "Nonfinite preprocessed imaging values."
        )

    return Xtr, Xte, np.concatenate(retained_indices)


# ============================================================
# 6. Matched component cross-validation
# ============================================================

def cross_validate_matched(
    meta,
    data,
    factor,
    component_counts,
    collect_weights=True,
    permutation=None,
    plans=None,
):
    """
    Evaluate component counts from one PLS fit per fold.

    For single-response PLS, prefix rotations/loadings yield the
    corresponding smaller-component predictions.
    """
    component_counts = sorted(component_counts)
    max_components = max(component_counts)

    if plans is None:
        plans = make_fold_plans(meta, factor)

    frames = {count: [] for count in component_counts}
    metrics = {count: [] for count in component_counts}
    weights = {
        count: {lv: [] for lv in range(count)}
        for count in component_counts
    }

    references = {}
    assignments = []

    cv_started = time.monotonic()
    for plan in plans:
        fold_started = time.monotonic()
        log(f"CV {factor} fold {plan['fold']}/{len(plans)} START; randomized={permutation is not None}")
        Xtr, Xte, retained = prepare_fold_imaging(
            data, plan, permutation
        )

        retained_counts = {f"n_features_{name}": int(np.sum(data["modalities"][retained] == i))
                           for i,name in enumerate(MODALITIES)}
        log(f"FEATURES {factor} fold={plan['fold']} {retained_counts}")
        model = PLSRegression(
            n_components=max_components,
            scale=False,
            copy=False,
        )

        # Xtr is not reused after fitting, permitting in-place deflation.
        model.fit(Xtr, plan["ytr_z"].copy())

        test = plan["test"]
        Xte -= model._x_mean
        centered_test = Xte  # held-out array is no longer needed uncentered
        prediction = np.full(
            len(test), float(model._y_mean[0])
        )

        predictions_by_count = {}

        for lv in range(max_components):
            prediction += (
                centered_test @ model.x_rotations_[:, lv]
            ) * model.y_loadings_[0, lv]

            if lv + 1 in component_counts:
                predictions_by_count[lv + 1] = prediction.copy()

        assignments.append({
            "fold": plan["fold"],
            "repeat": plan["repeat"],
            "fold_within_repeat": plan["fold_within_repeat"],
            "train_idx": plan["train"].tolist(),
            "test_idx": test.tolist(),
        })

        regional_by_lv = {}

        if collect_weights:
            region_ids = data["regions"][retained]

            for lv in range(max_components):
                w = model.x_weights_[:, lv].astype(np.float32)
                length = np.linalg.norm(w)

                if not np.isfinite(length) or length == 0:
                    raise ValueError(
                        "Undefined PLS component weight."
                    )

                w /= length

                regional = np.zeros(
                    len(data["region_names"]),
                    dtype=np.float32,
                )

                for region in range(len(regional)):
                    selected = region_ids == region
                    if selected.any():
                        regional[region] = w[selected].mean()

                if lv not in references:
                    references[lv] = regional.copy()
                else:
                    correlation = np.corrcoef(
                        regional, references[lv]
                    )[0, 1]

                    if (
                        np.isfinite(correlation)
                        and correlation < 0
                    ):
                        regional = -regional

                regional_by_lv[lv] = regional

        for count in component_counts:
            predicted_z = predictions_by_count[count]
            observed_z = plan["yte_z"].ravel()

            if not np.isfinite(predicted_z).all():
                raise ValueError(
                    "Nonfinite held-out predictions."
                )

            total = np.sum(
                (observed_z - observed_z.mean()) ** 2
            )
            if not np.isfinite(total) or total < 1e-8:
                raise ValueError(
                    "Invalid held-out target variance."
                )

            fold_r2 = (
                1 - np.sum((observed_z - predicted_z) ** 2)
                / total
            )

            frames[count].append(pd.DataFrame({
                "subject_idx": test,
                "subject_id": meta["ID"].iloc[test].to_numpy(),
                "repeat": plan["repeat"],
                "fold_within_repeat": (
                    plan["fold_within_repeat"]
                ),
                "fold": plan["fold"],
                "y_true_z": observed_z,
                "y_pred_z": predicted_z,
                "y_true_resid": (
                    observed_z * plan["y_sd"] + plan["y_mean"]
                ),
                "y_pred_resid": (
                    predicted_z * plan["y_sd"] + plan["y_mean"]
                ),
            }))

            metrics[count].append({
                "fold": plan["fold"],
                "repeat": plan["repeat"],
                "fold_within_repeat": (
                    plan["fold_within_repeat"]
                ),
                "r2": float(fold_r2),
                "n_test": len(test),
                "n_features": len(retained),
                **retained_counts,
            })

            if collect_weights:
                for lv in range(count):
                    weights[count][lv].append(
                        regional_by_lv[lv].copy()
                    )

        log(f"CV {factor} fold {plan['fold']}/{len(plans)} DONE "
            f"seconds={time.monotonic()-fold_started:.1f} retained={len(retained)} "
            f"peak_RSS_GiB={peak_gb():.2f} elapsed_min={(time.monotonic()-cv_started)/60:.1f}")
        if permutation is not None:
            elapsed = time.monotonic() - cv_started
            estimated = elapsed / plan["fold"] * len(plans)
            log(f"TIMING rough seconds_per_permutation={estimated:.1f} "
                f"based_on_folds={plan['fold']}/{len(plans)}; "
                "extrapolation only, not a completed-permutation measurement")
        del Xtr, Xte, centered_test, model

    results = {}

    for count in component_counts:
        predictions = pd.concat(
            frames[count], ignore_index=True
        )

        if (
            len(predictions) != len(meta) * N_REPEATS
            or predictions.groupby(
                ["repeat", "subject_id"]
            ).size().ne(1).any()
            or set(predictions["repeat"])
            != set(range(1, N_REPEATS + 1))
            or set(predictions["subject_id"])
            != set(meta["ID"])
        ):
            raise ValueError(
                "Incomplete prediction coverage."
            )

        predictions["residual_z"] = (
            predictions["y_true_z"]
            - predictions["y_pred_z"]
        )
        predictions["residual_resid"] = (
            predictions["y_true_resid"]
            - predictions["y_pred_resid"]
        )

        results[count] = (
            predictions,
            pd.DataFrame(metrics[count]),
            assignments,
            weights[count],
        )

    return results


# ============================================================
# 7. Whole-data descriptive scores and regional weights
# ============================================================

def whole_data_fit(meta, data, factor, components, folder):
    y = meta[factor].to_numpy(
        dtype=np.float64
    ).reshape(-1, 1)

    cov = meta[covariate_names(factor)].to_numpy(
        dtype=np.float64
    )
    design = covariate_design(cov)

    if np.linalg.matrix_rank(design) != design.shape[1]:
        raise ValueError(
            "Rank-deficient whole-data nuisance design."
        )

    inverse = np.linalg.pinv(design)

    X = np.asarray(
        data["X"][:, data["keep_idx"]],
        dtype=np.float64,
    )

    y_resid = (y - design @ (inverse @ y)).ravel()
    # Block the nuisance subtraction to avoid allocating a second full matrix.
    beta_X = inverse @ X
    for start in range(0, X.shape[1], FEATURE_BLOCK_SIZE):
        stop = min(start + FEATURE_BLOCK_SIZE, X.shape[1])
        X[:, start:stop] -= design @ beta_X[:, start:stop]
    del beta_X

    y_sd = y_resid.std()
    if not np.isfinite(y_sd) or y_sd <= 0:
        raise ValueError(
            f"Constant whole-data residual target: {factor}"
        )

    y_z = (y_resid - y_resid.mean()) / y_sd

    final_sd = X.std(axis=0)
    final_keep = (
        np.isfinite(final_sd)
        & (final_sd > SD_THRESHOLD)
    )

    if final_keep.sum() < components:
        raise ValueError(
            f"Insufficient whole-data features: {factor}"
        )

    X = X[:, final_keep]
    X -= X.mean(axis=0)
    X /= X.std(axis=0)

    model = PLSRegression(
        n_components=components,
        scale=False,
        copy=False,
    )
    model.fit(X, y_z.reshape(-1, 1).copy())

    np.save(folder / "final_keep.npy", final_keep)

    scores = pd.DataFrame({
        "ID": meta["ID"],
        "factor_value": y.ravel(),
        "factor_residual": y_resid,
    })

    alignment = []
    regional_rows = []

    region_ids = data["regions"][final_keep]
    modality_ids = data["modalities"][final_keep]

    for lv in range(components):
        weights = model.x_weights_[:, lv].copy()
        raw_scores = model.x_scores_[:, lv]

        raw_factor_r = float(
            np.corrcoef(y.ravel(), raw_scores)[0, 1]
        )

        if not np.isfinite(raw_factor_r):
            raise ValueError(
                f"Undefined score orientation: {factor}"
            )

        # Descriptive orientation: positive scores toward higher target.
        sign = -1 if raw_factor_r < 0 else 1
        weights *= sign

        norm = np.linalg.norm(weights)
        if not np.isfinite(norm) or norm == 0:
            raise ValueError(
                "Undefined whole-data component weight."
            )
        weights /= norm

        scores[f"LV{lv + 1}_brain_raw"] = raw_scores
        scores[f"LV{lv + 1}_brain"] = sign * raw_scores
        scores[f"LV{lv + 1}_factor"] = (
            sign * model.y_scores_[:, lv]
        )

        alignment.append({
            "LV": f"LV{lv + 1}",
            "flipped": bool(sign < 0),
            "raw_factor_score_r_before_orientation": (
                raw_factor_r
            ),
            "raw_factor_score_r_after_orientation": (
                abs(raw_factor_r)
            ),
            "positive_direction": "higher raw factor value",
            "score_type": "whole-data in-sample",
        })

        for region, name in enumerate(data["region_names"]):
            for modality, modality_name in enumerate(MODALITIES):
                selected = (
                    (region_ids == region)
                    & (modality_ids == modality)
                )

                regional_rows.append({
                    "LV": f"LV{lv + 1}",
                    "region_name": name,
                    "modality": modality_name,
                    "mean_weight": (
                        float(weights[selected].mean())
                        if selected.any()
                        else 0.0
                    ),
                    "retained_features": int(selected.sum()),
                })

    scores.to_csv(folder / "lv_scores.csv", index=False)
    pd.DataFrame(alignment).to_csv(
        folder / "lv_alignment_audit.csv", index=False
    )
    pd.DataFrame(regional_rows).to_csv(
        folder / "whole_data_regional_modality_weights.csv",
        index=False,
    )


# ============================================================
# 8. Save matched factor fits
# ============================================================

def initialize_result_folder(root, meta, data, components):
    # An early pilot creates only permutations/ before observed fitting.
    if root.exists() and any(p.name != "permutations" for p in root.iterdir()):
        raise ValueError(
            f"Result folder is not empty: {root}. "
            "Inspect existing outputs before restarting or replacing."
        )

    root.mkdir(parents=True, exist_ok=True)

    write_json(root / "analysis_contract.json", {
        "identity": data["identity"],
        "components": components,
        "configuration": data["contract"],
        "performance": "pooled-held-out-partial-q2-v1",
        "primary_statistic": "cv_q2",
        "secondary_performance": "mouse-averaged held-out residual units",
        "whole_data_scores": "in-sample descriptive scores",
        "global_variance_screen": False,
        "feature_screening": (
            "training-fold residual imaging variance"
        ),
        "component_comparison": "matched descriptive sensitivity",
        "primary_components": 2,
    })

    meta[["ID"]].to_csv(
        root / "subject_order.csv", index=False
    )
    meta[["ID"] + FACTORS].to_csv(
        root / "factor_values.csv", index=False
    )

    pd.DataFrame({
        "region_idx": np.arange(len(data["region_names"])),
        "region_name": data["region_names"],
    }).to_csv(root / "region_lookup.csv", index=False)

    np.save(root / "keep_idx.npy", data["keep_idx"])


def fit_matched_factor(
    meta, data, factor, component_counts
):
    with threadpool_limits(limits=1):
        log(
            f"Fitting {factor}: matched components "
            f"{component_counts}"
        )

        matched = cross_validate_matched(
            meta, data, factor, component_counts
        )
        results = {}

        for count in component_counts:
            root = component_folder(count)
            folder = root / factor
            folder.mkdir()

            predictions, folds, assignments, weights = (
                matched[count]
            )
            averaged = subject_average(predictions)

            predictions.to_csv(
                folder / "cv_predictions.csv", index=False
            )
            averaged.to_csv(
                folder / "cv_predictions_subject_averaged.csv",
                index=False,
            )
            folds.to_csv(
                folder / "fold_metrics.csv", index=False
            )
            write_json(
                folder / "fold_assignments.json", assignments
            )

            for lv in range(count):
                np.save(
                    folder / f"fold_weights_lv{lv + 1}.npy",
                    np.vstack(weights[lv]),
                )

            (folder / "covariates.txt").write_text(
                "\n".join(covariate_names(factor)) + "\n"
            )

            log(f"WHOLE-DATA {factor} components={count} START (descriptive)")
            whole_data_fit(meta, data, factor, count, folder)
            log(f"WHOLE-DATA {factor} components={count} DONE peak_RSS_GiB={peak_gb():.2f}")

            result = {
                "factor": factor,
                "components": count,
                "n": len(meta),
                "folds": N_SPLITS,
                "repeats": N_REPEATS,
                **prediction_statistics(predictions),
            }

            write_json(folder / "performance.json", result)
            write_json(folder / "complete.json", {
                "identity": data["identity"],
                "components": count,
            })

            results[count] = result

        return results


# ============================================================
# 9. Resumable nuisance-aware permutations
# ============================================================

def null_draw(meta, data, factor, plans, seed):
    with threadpool_limits(limits=1):
        permutation = np.random.default_rng(seed).permutation(len(meta))
        predictions = cross_validate_matched(
            meta, data, factor, [2], collect_weights=False,
            permutation=permutation, plans=plans)[2][0]
        return {"perm": seed, "factor": factor,
                "cv_q2": partial_q2(predictions)}


@contextlib.contextmanager
def execution_lock(path):
    """Kernel advisory lock: released even if SLURM kills the process.

    Independent ranges have independent locks. Only prepare/fit/merge take the
    global writer lock. Persistent empty lock files are harmless; do not unlink
    them, which could allow two processes to lock different inodes.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f"Another writer holds {path}")
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def null_contract(data, factor):
    return {"identity": data["identity"], "factor": factor, "components": 2,
            "folds": N_SPLITS, "repeats": N_REPEATS,
            "statistic": "pooled-held-out-partial-q2-v1",
            "scope": "nuisance-aware-imaging",
            "seed_rule": "numpy default_rng(permutation index), starting at zero",
            "null": "fitted imaging nuisance values plus permuted residual vectors",
            "assumptions": "adequate linear nuisance model; exchangeable mouse residual vectors"}


def validate_primary(data):
    root = component_folder(2)
    contract = json.loads((root / "analysis_contract.json").read_text())
    complete = json.loads((root / "complete.json").read_text())
    if (contract["identity"] != data["identity"] or
        complete["identity"] != data["identity"] or
        contract["performance"] != "pooled-held-out-partial-q2-v1"):
        raise ValueError("Primary fit is incomplete or incompatible with Q² inputs.")


def validate_draws(frame, factor, indices):
    if (frame.perm.tolist() != list(indices) or not frame.factor.eq(factor).all()
        or not np.isfinite(frame.cv_q2).all()):
        raise ValueError(f"Missing, duplicate, unordered or invalid draws: {factor}")


def run_permutations(meta, data, args):
    # Null datasets do not depend on the fitted observed model. Time them first.
    if args.phase == "final":
        validate_primary(data)
        gate = json.loads((component_folder(2) / "permutations/pilot_passed.json").read_text())
        if gate["identity"] != data["identity"] or gate["status"] != "passed":
            raise ValueError("Resource pilot has not passed for these inputs.")
    directory = component_folder(2) / "permutations" / args.phase / args.factor
    directory.mkdir(parents=True, exist_ok=True)
    stem = f"range_{args.start:06d}_{args.stop:06d}"
    path = directory / f"{stem}.csv"
    contract_path = directory / f"{stem}.json"
    marker = directory / f"{stem}.complete.json"
    expected = {**null_contract(data, args.factor), "start": args.start,
                "stop": args.stop, "phase": args.phase}
    with execution_lock(directory / f".{stem}.lock"):
        if contract_path.exists():
            if json.loads(contract_path.read_text()) != expected:
                raise ValueError("Permutation shard contract mismatch.")
        elif path.exists():
            raise ValueError("Permutation shard lacks contract.")
        else:
            write_json(contract_path, expected)
        rows = pd.read_csv(path).to_dict("records") if path.exists() else []
        if rows:
            validate_draws(pd.DataFrame(rows), args.factor,
                           range(args.start, args.start + len(rows)))
        if len(rows) > args.stop - args.start:
            raise ValueError("Shard exceeds its assigned range.")
        if marker.exists() and len(rows) == args.stop - args.start:
            saved = json.loads(marker.read_text())
            if (saved["identity"] != data["identity"] or saved["csv_sha256"] != file_hash(path)):
                raise ValueError("Completed shard identity/checksum mismatch.")
            log(f"SHARD already complete: {path}; preserving timing record")
            return
        plans = make_fold_plans(meta, args.factor)
        null_data = prepare_null_nuisance_model(meta, data, args.factor, readonly=True)
        started = time.monotonic()
        completed_now = 0
        for index in range(args.start + len(rows), args.stop):
            one_started = time.monotonic()
            rows.append(null_draw(meta, null_data, args.factor, plans, index))
            atomic_csv(pd.DataFrame(rows), path)
            completed_now += 1
            log(f"PERM {args.phase} {args.factor} index={index} DONE "
                f"saved={len(rows)}/{args.stop-args.start} "
                f"seconds={time.monotonic()-one_started:.1f} "
                f"peak_RSS_GiB={peak_gb():.2f}")
        write_json(marker, {**expected, "status": "complete", "n_perm": len(rows),
                   "seconds": time.monotonic()-started, "new_draws": completed_now,
                   "peak_rss_gib": peak_gb(), "csv_sha256": file_hash(path),
                   "host": socket.gethostname()})


def check_pilot(data, args):
    """Three five-draw single-worker tasks; never mix pilot shards into final nulls."""
    records = []
    for factor in FACTORS[:3]:
        directory = component_folder(2) / "permutations/pilot" / factor
        stem = "range_000000_000005"
        record = json.loads((directory / f"{stem}.complete.json").read_text())
        path = directory / f"{stem}.csv"
        if (record["identity"] != data["identity"] or record["status"] != "complete"
            or record["csv_sha256"] != file_hash(path)):
            raise ValueError("Pilot completion identity/checksum mismatch.")
        validate_draws(pd.read_csv(path), factor, range(5))
        if record["peak_rss_gib"] > 0.8 * args.memory_gb:
            raise RuntimeError("Pilot exceeded 80% of requested RAM; final array will not start.")
        seconds_per_draw = record["seconds"] / max(record["new_draws"], 1)
        if args.chunk_size * seconds_per_draw > 0.8 * args.task_hours * 3600:
            raise RuntimeError("Estimated shard runtime exceeds 80% of its walltime.")
        records.append(record)
    # Conservative planning estimate, not a proven runtime bound.
    seconds_per_draw = max(r["seconds"] / max(r["new_draws"], 1) for r in records)
    days = seconds_per_draw * args.total_permutations * len(FACTORS) / args.max_concurrent / 86400
    # Allow 25% overhead and reserve 12 permutation-equivalents for the observed
    # matched fits/descriptive whole-data fits, which have not yet run.
    estimate_hours = 1.25 * (days * 24 + 12 * seconds_per_draw / 3600)
    elapsed_hours = ((time.time()-args.run_start_epoch)/3600
                     if args.run_start_epoch is not None else 0)
    available = args.max_total_hours - elapsed_hours - args.queue_reserve_hours
    passed = available > 0 and estimate_hours <= available
    result = {"identity": data["identity"], "status": "passed" if passed else "blocked",
              "pilot": records, "seconds_per_permutation_worst_pilot": seconds_per_draw,
              "estimated_permutation_compute_days": days,
              "estimated_remaining_hours_with_allowance": estimate_hours,
              "remaining_hours_after_queue_reserve": available,
              "max_total_hours": args.max_total_hours,
              "concurrency": args.max_concurrent, "total_per_factor": args.total_permutations,
              "caveat": "only first three factors sampled; queue reserve is an allowance, not a guarantee"}
    directory = component_folder(2) / "permutations"
    write_json(directory / "pilot_feasibility.json", result)
    log(f"PILOT TIMING: worst measured seconds/perm={seconds_per_draw:.1f}; "
        f"projected remaining hours with allowance={estimate_hours:.2f}; "
        f"available after queue reserve={available:.2f}")
    if not passed:
        raise RuntimeError("Runtime budget failed: observed fits and final array will not start. See pilot_feasibility.json.")
    write_json(directory / "pilot_passed.json", result)
    log("PILOT PASS: observed fits and final nulls may proceed within the configured budget.")


def merge_permutations(meta, data, args):
    """Require every planned final shard, exact global coverage, checksums and contracts."""
    validate_primary(data)
    for count in [1,2,3]:
        folder = component_folder(count)
        complete = json.loads((folder / "complete.json").read_text())
        if complete["identity"] != data["identity"] or complete["components"] != count:
            raise ValueError("Matched component fit is missing or incompatible.")
        for factor in FACTORS:
            predictions = pd.read_csv(folder / factor / "cv_predictions.csv")
            validate_observed(predictions,meta,factor)
    root = component_folder(2)
    directory = root / "permutations"
    summaries = []
    for factor in FACTORS:
        parts = []
        shard_dir = directory / "final" / factor
        expected_paths = set()
        for start in range(0, args.total_permutations, args.chunk_size):
            stop = min(start + args.chunk_size, args.total_permutations)
            stem = f"range_{start:06d}_{stop:06d}"
            path = shard_dir / f"{stem}.csv"
            expected_paths.add(path.name)
            expected = {**null_contract(data, factor), "start": start,
                        "stop": stop, "phase": "final"}
            if json.loads((shard_dir / f"{stem}.json").read_text()) != expected:
                raise ValueError(f"Incompatible shard {path}")
            marker = json.loads((shard_dir / f"{stem}.complete.json").read_text())
            if (any(marker.get(k) != v for k,v in expected.items()) or
                marker["status"] != "complete" or marker["csv_sha256"] != file_hash(path)):
                raise ValueError(f"Incomplete or changed shard {path}")
            frame = pd.read_csv(path)
            validate_draws(frame, factor, range(start,stop))
            parts.append(frame)
        if {p.name for p in shard_dir.glob("range_*.csv")} != expected_paths:
            raise ValueError(f"Unexpected extra/overlapping shards for {factor}; do not mix run plans.")
        null = pd.concat(parts, ignore_index=True)
        validate_draws(null, factor, range(args.total_permutations))
        observed = pd.read_csv(root / factor / "cv_predictions.csv")
        validate_observed(observed, meta, factor)
        q2 = partial_q2(observed)
        p = float((1+(null.cv_q2 >= q2).sum())/(len(null)+1))
        # Canonical merged files are the only null inputs consumed by figures.
        atomic_csv(null, directory / f"{factor}_null_q2.csv")
        write_json(directory / f"{factor}_null_contract.json", null_contract(data,factor))
        summary = {"factor": factor,"components":2,"observed_q2":q2,
                   "observed_repeats":N_REPEATS,"null_repeats":N_REPEATS,
                   "null_mean_q2":float(null.cv_q2.mean()),
                   "null_sd_q2":float(null.cv_q2.to_numpy().std()),
                   "n_perm":len(null),"p_perm":p,"statistic":"pooled-held-out-partial-q2-v1"}
        summaries.append(summary)
    table = pd.DataFrame(summaries)
    order = np.argsort(table.p_perm.to_numpy())
    adj = table.p_perm.to_numpy()[order] * len(table) / np.arange(1,len(table)+1)
    q = np.empty(len(table)); q[order] = np.minimum(np.minimum.accumulate(adj[::-1])[::-1],1)
    table["q_six_factor"] = q
    for row in table.to_dict("records"):
        atomic_csv(pd.DataFrame([row]), directory / f"{row['factor']}_permutation_summary.csv")
    atomic_csv(table, directory / "primary_factor_permutation_summary.csv")
    summarize_components(meta,data)
    write_json(RESULTS_DIR / "WORKFLOW_COMPLETE.json", {
        "identity":data["identity"],"status":"complete", "statistic":"pooled-held-out-partial-q2-v1",
        "permutations_per_factor":args.total_permutations,"factors":FACTORS,
        "components":[1,2,3],"completed":time.strftime('%Y-%m-%d %H:%M:%S')})
    log("WORKFLOW COMPLETE: matched fits and all six Q² nulls verified; figures may now run.")


def validate_observed(frame, meta, factor):
    if (len(frame) != len(meta)*N_REPEATS or
        set(frame.subject_id) != set(meta.ID) or
        set(frame['repeat']) != set(range(1,N_REPEATS+1)) or
        frame.groupby(['repeat','subject_id']).size().ne(1).any()):
        raise ValueError(f"Invalid observed prediction coverage: {factor}")


# ============================================================
# 10. Matched component summary
# ============================================================

def summarize_components(meta, data):
    rows = []
    references = {}

    for components in [1, 2, 3]:
        root = component_folder(components)
        marker = root / "complete.json"

        if not marker.exists():
            continue

        saved = json.loads(marker.read_text())
        if saved["identity"] != data["identity"]:
            continue

        for factor in FACTORS:
            predictions = pd.read_csv(
                root / factor / "cv_predictions.csv"
            )

            if (
                len(predictions) != len(meta) * N_REPEATS
                or predictions.groupby(
                    ["repeat", "subject_id"]
                ).size().ne(1).any()
                or set(predictions["subject_id"])
                != set(meta["ID"])
                or set(predictions["repeat"])
                != set(range(1, N_REPEATS + 1))
            ):
                raise ValueError(
                    "Invalid component-sensitivity coverage."
                )

            comparison = (
                predictions[[
                    "subject_id",
                    "repeat",
                    "fold_within_repeat",
                    "y_true_resid",
                ]]
                .sort_values(["repeat", "subject_id"])
                .reset_index(drop=True)
            )

            if factor in references:
                reference = references[factor]

                if (
                    not comparison.iloc[:, :3].equals(
                        reference.iloc[:, :3]
                    )
                    or not np.allclose(
                        comparison["y_true_resid"],
                        reference["y_true_resid"],
                    )
                ):
                    raise ValueError(
                        f"Component comparison mismatch: {factor}"
                    )

            else:
                references[factor] = comparison

            rows.append({
                "factor": factor,
                "components": components,
                "n": len(meta),
                "repeats": N_REPEATS,
                **prediction_statistics(predictions),
            })

    if rows:
        atomic_csv(
            pd.DataFrame(rows),
            RESULTS_DIR / "PLS_matched_component_performance.csv",
        )


# ============================================================
# 11. Execution
# ============================================================

def preflight_figure_assets(data):
    """Fail before long inference if shared figure assets are unavailable."""
    key_path = HERE / "region_display_key.csv"
    key = pd.read_csv(key_path, dtype=str)
    for column in ["atlas_region", "display_name", "anatomical_group"]:
        if column not in key or key[column].isna().any() or key[column].str.strip().eq("").any():
            raise ValueError(f"Invalid shared figure key column: {column}")
    if "structures_encompassed" not in key or not key.structures_encompassed.fillna("").str.strip().ne("").any():
        raise ValueError("Table S6 requires the expanded region key with structures_encompassed.")
    def normalize(name):
        return re.sub("_+", "_", re.sub("[^a-z0-9]+", "_", str(name).strip().lower().replace("acustic","acoustic"))).strip("_")
    keys = key.atlas_region.map(normalize)
    if keys.duplicated().any():
        raise ValueError("Duplicate normalized shared region names.")
    for name in data["region_names"]:
        name = normalize(name)
        if any(x in name for x in ["csf","cerebrospinal_fluid","unclassified"]):
            continue
        if name not in set(keys):
            raise ValueError(f"Atlas region absent from shared figure key: {name}")
    background = DATA_DIR / "median_images/MDT_fa.nii.gz"
    img = nib.load(str(background)); mask = nib.load(str(MASK_PATH))
    check_geometry(img,mask,background)
    if not np.isfinite(np.asarray(img.dataobj)).all():
        raise ValueError("Nonfinite figure background image.")
    log("FIGURE ASSET PREFLIGHT PASS: shared labels, Table S6 key and template geometry")


def main():
    global RESULTS_DIR
    args = parse_args()
    RESULTS_DIR = args.results_base.resolve()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    def heartbeat():
        started = time.monotonic()
        while True:
            time.sleep(60)
            log(f"HEARTBEAT mode={args.mode} elapsed_min={(time.monotonic()-started)/60:.1f} "
                f"peak_RSS_GiB={peak_gb():.2f}")
    threading.Thread(target=heartbeat,daemon=True).start()
    log(f"START mode={args.mode} host={socket.gethostname()} pid={os.getpid()} "
        f"results={RESULTS_DIR} statistic=partial_Q2 jobs={args.jobs}")
    # Readers require the prepare stage to finish. They never write shared caches.
    writer = args.mode in {"prepare", "fit", "merge", "pilot-check"}
    lock = execution_lock(RESULTS_DIR / ".AS_PLS_writer.lock") if writer else contextlib.nullcontext()
    with lock:
        meta = load_cohort(args.cohort, args.expected_n)
        log(f"COHORT PASS: {len(meta)} mice, all required metadata validated")
        data = prepare_data(meta,args.cohort, readonly=args.mode != "prepare")
        if args.mode == "prepare":
            preflight_figure_assets(data)
            for factor in FACTORS:
                log(f"PREPARE nuisance cache {factor} START")
                prepare_null_nuisance_model(meta,data,factor)
                log(f"PREPARE nuisance cache {factor} DONE")
            write_json(RESULTS_DIR / "PREPARED.json", {"identity":data["identity"],
                "statistic":"pooled-held-out-partial-q2-v1", "n":len(meta)})
        elif args.mode == "fit":
            # Sequential factors avoid competing full fitting matrices in RAM.
            if args.jobs != 1:
                raise ValueError("This workflow deliberately uses --jobs 1 per SLURM task.")
            for count in args.components:
                initialize_result_folder(component_folder(count),meta,data,count)
            all_results = []
            for index, factor in enumerate(FACTORS,1):
                all_results.append(fit_matched_factor(meta,data,factor,args.components))
                log(f"FIT FACTOR {index}/{len(FACTORS)} {factor} DONE peak_RSS_GiB={peak_gb():.2f}")
            for count in args.components:
                root = component_folder(count)
                atomic_csv(pd.DataFrame([r[count] for r in all_results]),root/"pls_results.csv")
                write_json(root/"complete.json", {"identity":data["identity"],
                    "components":count,"factors":FACTORS})
            summarize_components(meta,data)
        elif args.mode == "permutations":
            run_permutations(meta,data,args)
        elif args.mode == "pilot-check":
            check_pilot(data,args)
        elif args.mode == "merge":
            merge_permutations(meta,data,args)
    log(f"STAGE COMPLETE {args.mode}; peak_RSS_GiB={peak_gb():.2f}")


if __name__ == "__main__":
    main()
