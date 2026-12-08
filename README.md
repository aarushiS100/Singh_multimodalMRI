# Singh_multimodalMRI

This repository contains code for univariate voxel-based analysis (VBA), multivariate VBA, and partial least squares (PLS) regression of multimodal mouse MRI data.

The pipelines use a standardized cohort of 164 mice. Each pipeline has one statistical analysis script and one corresponding figure-generation script. Bash launchers submit the statistical analyses to a SLURM cluster.

## Repository contents

| Pipeline | Statistical analysis | Figure generation | Bash launcher |
|---|---|---|---|
| Univariate VBA | AS_univariate_VBA_main.py | AS_univariate_VBA_figures.py | AS_univariate_VBA_main.sh |
| Multivariate VBA | AS_multivariate_VBA_main.py | AS_multivariate_VBA_figures.py | AS_multivariate_VBA_main.sh |
| PLS | AS_PLS_main_gpu.py | AS_PLS_figures_gpu.py | AS_PLS_gpu.sh |

## Analysis overview

### Univariate VBA

Voxelwise general linear models evaluate biological main effects and interactions separately for each MRI-derived measure. Multiple comparisons are controlled using two-sided Benjamini–Hochberg false discovery rate correction.

The figure script generates voxelwise brain panels, regional heatmaps, composite manuscript figures, and supplementary calculation tables.

### Multivariate VBA

Multivariate models evaluate joint FA–Jacobian associations for each biological factor. Inference uses Pillai’s trace with Freedman–Lane maximum-statistic permutation testing.

The figure script generates the manuscript brain-map and regional-summary composite, together with supplementary coefficient tables. Regional coefficient summaries are descriptive and are restricted by the corresponding omnibus significance mask.

### PLS regression

Factor-specific PLS models relate multimodal imaging features to age, weight, sex, APOE2 status, APOE4 status, and HN background.

Preprocessing is fitted within training folds. Predictive performance is evaluated using matched five-fold cross-validation repeated four times. Two components form the primary representation, with matched one- and three-component models providing descriptive sensitivity comparisons.

The primary performance statistic is pooled held-out partial Q². The permutation workflow applies nuisance-aware randomization and uses the same performance statistic and cross-validation procedure for observed and randomized datasets.

Regional weights, cross-validation weight stability, anatomical similarities, and recurrence summaries are descriptive.

The GPU implementation accelerates the PLS computations.

## Required inputs

The scripts require:

- A cohort CSV containing mouse identifiers and required metadata.
- A regional display key containing anatomical labels, grouping, and display order.
- Registered MRI-derived images for the selected modalities.
- The masks, anatomical atlas, and reference template specified by the scripts.

The cohort CSV determines which mice are included. The intended analysis uses 164 mice, with checks for required metadata and imaging inputs.

## Computing environment

The Bash launchers are configured for a SLURM cluster. The PLS GPU implementation additionally requires a compatible NVIDIA GPU and CUDA-enabled PyTorch.

Input paths, output paths, Python executables, and cluster submission settings must be configured for the local computing environment before execution.

## Execution order

For each pipeline:

1. Configure the statistical script and Bash launcher.
2. Submit the statistical analyses.
3. Check that all required jobs completed successfully.
4. Run the corresponding figure-generation script.

Figure generation depends on completed statistical outputs. Running a figure script does not replace the statistical analysis.

### Univariate VBA

Submit the selected analyses:

    bash AS_univariate_VBA_main.sh

After the required analyses have completed:

    python3 -u AS_univariate_VBA_figures.py

Check the modality, effect, and interaction selections in the launcher before submission. Main-effect and interaction figures require their respective analyses to have completed.

### Multivariate VBA

Submit the selected analyses:

    bash AS_multivariate_VBA_main.sh

After the required analyses have completed:

    python3 -u AS_multivariate_VBA_figures.py

The manuscript summary uses the FA–Jacobian analysis. Other modality combinations supported by the statistical script are not automatically included in that summary.

### PLS

The Bash launcher controls submission of the GPU workflow:

    bash AS_PLS_gpu.sh

Review its run-mode, permutation-count, concurrency, and resource settings before submission. The stages submitted depend on these settings.

Run the corresponding figure script after the required model fits and permutation workflow have completed successfully. Supply the completed run directory through its `--results-base` argument.

## Manuscript outputs

| Pipeline | Main figures | Supplementary material |
|---|---|---|
| Univariate VBA | Figures 1–2 | Tables S1–S2 |
| Multivariate VBA | Figure 3 | Table S3 |
| PLS | Figures 4–7 | Figures S1–S7 and Tables S4–S6 |

Shared anatomical labels support comparison across the three pipelines. Regional display summaries do not constitute additional regional significance tests.

## Reproducibility

Retain the cohort file, anatomical display key, software versions, configuration, random seeds, and completion records associated with each analysis. 

Check logs and completion records before interpreting outputs or generating manuscript figures. For the complete PLS workflow, the final completion record is `WORKFLOW_COMPLETE.json`.
