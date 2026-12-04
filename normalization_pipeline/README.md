# Fixed-panel audit of MISS-style normalization

This pipeline tests which preprocessing step changes NNLS maps and whether apparently low reconstruction error exceeds a baseline given the same gene totals. It uses the historical 2,000-gene panel, the same 19 averaged AIBS subclass profiles, and the prepared AHBA DK86 and BN246 regional targets. The solver, panel and region set are fixed within each atlas. The four conditions are saved scale, target-only gene-sum normalization, reference-only gene-sum normalization, and both normalizations. The experiment isolates these transformations from MISS gene selection and other MISS pipeline choices.

## Run on CoreHPC

From the `raj_lab` directory in an existing Slurm allocation:

```bash
bash normalization_pipeline/run_on_slurm.sh --atlas both
```

Use `--atlas dk86` or `--atlas bn` for one atlas. The launcher runs the synthetic checks and then the scientific run. It uses the project MRx3 Python environment by default. Set `ANALYSIS_PYTHON` to a different executable if needed. For a separate environment, the supplied requirements file pins NumPy and SciPy for Python 3.11 or newer. The manifest records the actual Python and package versions. A standalone checkout takes `--source-root /path/to/raj_lab` or `--config /path/to/inputs.json` as needed. Config paths resolve relative to the source root.

The input contract begins with prepared regional expression and the archived AIBS averaged signature. It does not regenerate abagen outputs or single-cell signatures. The manifest snapshots the exact source files used, including atlas metadata and abagen settings. BN246 uses the completed 2 mm preparation artifact because that unnormalized target resides under the archived BN run. All copies, aligned and normalized matrices, and derived outputs go under this repository's ignored `runs/` directory. Original project inputs and results are read-only to the pipeline.

## Verification and interpretation

1. Open each atlas's `summary.csv` in the printed run directory. Compare the saved-scale row with the prior NNLS results. The prior relative errors were 0.4842954640 for DK86 and 0.4836755970 for BN246. The previous both-normalized RMSE values were 0.4138043657 and 0.3365217054 respectively. Small numerical differences can occur across environments. Investigate large discrepancies before interpreting the new runs.
2. Inspect near-zero fractions and all-near-zero subclasses. Near zero includes weights at or below 1e-10 among regions with positive total weight. Zero-total regions are counted separately and written as missing in normalized maps. A denser map can arise from rescaling alone.
3. Compare reconstruction with the **gene-mean control**. It predicts each gene's observed across-region mean in every parcel and has no cell-subclass signal. Both target-normalized model variants are multiplied by the observed gene totals to return to saved AHBA units. The gene-mean control receives the same totals. A `saved_scale_sse_over_gene_mean` value below 1 indicates lower summed squared error than that control. The separate `profile_sse_over_uniform` metric compares each gene's regional distribution after dividing observed and fitted values by their own totals. This measures regional patterns without giving high-expression genes more weight. A value below 1 beats a uniform regional distribution. Zero predicted profiles are scored as zero vectors and counted. Both diagnostics use the same 2,000 fitting genes.
4. Inspect `solver_checks.json`. Every fit checks nonnegative weights, scaled KKT dual feasibility and complementarity. Three fixed regions per atlas and condition also compare objective residuals with SciPy's independent BVLS solver. These checks verify numerical optimization. The expression data are log2-derived and reference processing is incompletely documented. The benchmark therefore evaluates sensitivity of expression fits and relative maps. Biological fraction calibration requires separate evidence.
5. Check integrity and rerun reproducibility. Repeat the launch in the same software environment. Verify a completed run or compare two runs with identical atlas choices:

```bash
PY=conda_envs/mrx3_env/bin/python
"$PY" -B normalization_pipeline/pipeline.py verify /path/to/first/run
"$PY" -B normalization_pipeline/pipeline.py verify /path/to/first/run --compare /path/to/second/run
```

`verify` checks the full saved artifact inventory against its hashes. With `--compare` it also requires byte-identical scientific outputs, excluding run metadata. Across different solver or BLAS builds, inspect numerical differences separately.

## Output layout

```
runs/run_UTC/
  inputs/                   snapshots of the inputs, configuration and launch code
  manifest.json             input hashes, versions and settings
  run_status.json           COMPLETE or failure traceback
  verification.json         output checksums
  {dk86,bn}/
    prepared/               aligned inputs, normalized inputs and gene totals
    gene_mean_control.csv
    summary.csv
    solver_checks.json
    {saved_scale,target_only,reference_only,both}/
      raw_weights.csv
      relative_weights.csv
      prediction_saved_scale.csv
```

Use a completed, verified run in the paper. Upload the source directory to GitHub with `runs/` ignored. Keep input data and output snapshots in approved lab storage and record the paper run IDs and hashes alongside the Git revision.
