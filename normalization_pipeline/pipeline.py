"""Reproduce and audit fixed-panel MISS-style normalization."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import sys
import traceback

import numpy as np
import scipy
from scipy.optimize import lsq_linear, nnls

HERE = Path(__file__).resolve().parent
VARIANTS = {
    "saved_scale": (False, False),
    "target_only": (True, False),
    "reference_only": (False, True),
    "both": (True, True),
}
ATLAS_SIZES = {"dk86": 86, "bn": 246}
MAXITER = 10_000
NEAR_ZERO = 1e-10
KKT_TOL = 1e-8


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1048576), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def write_rows(path, records):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def check_labels(labels, path):
    if not labels or any(not label.strip() for label in labels) or len(set(labels)) != len(labels):
        raise ValueError(f"Empty or duplicate identifiers: {path}")


def read_matrix(path):
    with path.open(newline="") as stream:
        reader = csv.reader(stream)
        columns = next(reader)[1:]
        records = list(reader)
    rows = [record[0] for record in records]
    check_labels(rows, path)
    check_labels(columns, path)
    if any(len(record) != len(columns) + 1 for record in records):
        raise ValueError(f"Ragged matrix: {path}")
    values = np.array([record[1:] for record in records], dtype=float)
    if not np.all(np.isfinite(values)) or np.any(values < 0):
        raise ValueError(f"Invalid nonnegative expression matrix: {path}")
    return rows, columns, values


def write_matrix(path, rows, columns, values, index_label):
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow([index_label, *columns])
        writer.writerows([label, *row] for label, row in zip(rows, values))


def aligned(path, expected_rows, expected_columns=None):
    rows, columns, values = read_matrix(path)
    if set(rows) != set(expected_rows):
        raise ValueError(f"Row identifiers differ from expected panel: {path}")
    positions = {label: i for i, label in enumerate(rows)}
    values = values[[positions[label] for label in expected_rows]]
    if expected_columns is None:
        return columns, values
    if set(columns) != set(expected_columns):
        raise ValueError(f"Column identifiers differ from atlas metadata: {path}")
    positions = {label: i for i, label in enumerate(columns)}
    return expected_columns, values[:, [positions[label] for label in expected_columns]]


def read_panel(path):
    with path.open(newline="") as stream:
        genes = [row["gene"] for row in csv.DictReader(stream)]
    check_labels(genes, path)
    if len(genes) != 2000:
        raise ValueError(f"Expected 2,000 historical genes: {path}")
    return genes


def read_regions(path, label_field, expected_count):
    with path.open(newline="") as stream:
        records = list(csv.DictReader(stream))
    labels = [row[label_field] for row in records]
    identifiers = [row["id"] for row in records]
    check_labels(labels, path)
    check_labels(identifiers, path)
    if len(labels) != expected_count:
        raise ValueError(f"Expected {expected_count} regions: {path}")
    return labels


def totals(matrix, genes, description):
    sums = matrix.sum(axis=1)
    if not np.all(np.isfinite(sums) & (sums > 0)):
        invalid = [gene for gene, s in zip(genes, sums) if not np.isfinite(s) or s <= 0]
        raise ValueError(f"{description} has invalid gene totals: {', '.join(invalid)}")
    return sums


def fit_checked(design, response):
    weights = np.column_stack([nnls(design, y, maxiter=MAXITER)[0] for y in response.T])
    residual = design @ weights - response
    gradient = design.T @ residual
    gradient_scale = np.maximum(np.max(np.abs(design.T @ response), axis=0), np.finfo(float).tiny)
    weight_scale = np.maximum(np.max(weights, axis=0), np.finfo(float).tiny)
    dual = np.maximum(0, -gradient.min(axis=0)) / gradient_scale
    comp = np.max(np.abs(gradient * (weights / weight_scale)), axis=0) / gradient_scale
    if not np.isfinite(weights).all() or (weights < 0).any() or np.max([dual, comp]) > KKT_TOL:
        raise RuntimeError("NNLS feasibility or optimality check failed")
    # Independent bounded least-squares solver on three fixed parcel positions.
    gaps = {}
    for i in sorted({0, response.shape[1] // 2, response.shape[1] - 1}):
        y = response[:, i]
        estimate = lsq_linear(design, y, bounds=(0, np.inf), method="bvls", tol=1e-12)
        ours = np.linalg.norm(residual[:, i])
        theirs = np.linalg.norm(design @ estimate.x - y)
        gap = abs(ours - theirs) / max(np.linalg.norm(y), np.finfo(float).tiny)
        if not estimate.success or not np.isfinite(gap) or gap > KKT_TOL:
            raise RuntimeError(f"Independent NNLS residual check failed at region index {i}")
        gaps[i] = float(gap)
    return weights, dual, comp, gaps


def score(observed, predicted):
    residual = predicted - observed
    gene_mean = observed.mean(axis=1, keepdims=True)
    sse = np.square(residual).sum()
    mean_sse = np.square(observed - gene_mean).sum()
    obs_profile = observed / observed.sum(axis=1, keepdims=True)
    pred_totals = predicted.sum(axis=1, keepdims=True)
    pred_profile = np.divide(
        predicted, pred_totals, out=np.zeros_like(predicted), where=pred_totals > 0,
    )
    uniform = 1.0 / observed.shape[1]
    uniform_profile_sse = np.square(obs_profile - uniform).sum()
    return {
        "rmse_saved_scale": float(np.sqrt(sse / observed.size)),
        "relative_error_saved_scale": float(np.linalg.norm(residual) / np.linalg.norm(observed)),
        "gene_mean_control_rmse": float(np.sqrt(mean_sse / observed.size)),
        "saved_scale_sse_over_gene_mean": float(sse / mean_sse) if mean_sse else None,
        "profile_sse_over_uniform": (
            float(np.square(pred_profile - obs_profile).sum() / uniform_profile_sse)
            if uniform_profile_sse else None
        ),
        "genes_with_zero_predicted_total": int(np.count_nonzero(pred_totals == 0)),
    }


def atlas_run(folder, genes, subclasses, regions, reference, target):
    ref_sums = totals(reference, genes, "Reference")
    target_sums = totals(target, genes, "Target")
    prepared = folder / "prepared"
    prepared.mkdir(parents=True)
    write_matrix(prepared / "reference.csv", genes, subclasses, reference, "gene")
    write_matrix(prepared / "target.csv", genes, regions, target, "gene")
    write_matrix(prepared / "reference_gene_sum_normalized.csv", genes, subclasses,
                 reference / ref_sums[:, None], "gene")
    write_matrix(prepared / "target_gene_sum_normalized.csv", genes, regions,
                 target / target_sums[:, None], "gene")
    write_matrix(prepared / "gene_totals.csv", genes, ["reference_total", "target_total"],
                 np.column_stack([ref_sums, target_sums]), "gene")

    # With both sides normalized, a flat signature can use the observed gene totals
    # to recover much of the saved-scale expression even without subclass information.
    uniform = np.broadcast_to(target.mean(axis=1, keepdims=True), target.shape)
    write_matrix(folder / "gene_mean_control.csv", genes, regions, uniform, "gene")
    summary = [{"condition": "gene_mean_control", **score(target, uniform),
                "near_zero_fraction": None, "all_near_zero_subclasses": None,
                "zero_sum_regions": None}]
    checks = {}
    for name, (normalize_target, normalize_reference) in VARIANTS.items():
        design = reference / ref_sums[:, None] if normalize_reference else reference
        response = target / target_sums[:, None] if normalize_target else target
        weights, dual, comp, gaps = fit_checked(design, response)
        predicted = design @ weights
        if normalize_target:
            predicted *= target_sums[:, None]
        method = folder / name
        method.mkdir()
        write_matrix(method / "prediction_saved_scale.csv", genes, regions, predicted, "gene")
        write_matrix(method / "raw_weights.csv", regions, subclasses, weights.T, "region")
        sums = weights.sum(axis=0)
        defined = sums > 0
        if not defined.any():
            raise RuntimeError(f"{name}: all regional coefficient totals are zero")
        mapping = weights[:, defined] / sums[defined]
        output_map = np.full_like(weights.T, np.nan)
        output_map[defined] = mapping.T
        write_matrix(method / "relative_weights.csv", regions, subclasses, output_map, "region")
        near = mapping <= NEAR_ZERO
        summary.append({
            "condition": name, **score(target, predicted),
            "near_zero_fraction": float(near.mean()),
            "all_near_zero_subclasses": "; ".join(label for label, flag in zip(subclasses, near.all(axis=1)) if flag),
            "zero_sum_regions": int(np.count_nonzero(~defined)),
        })
        checks[name] = {
            "max_scaled_dual_violation": float(dual.max()),
            "max_scaled_complementarity": float(comp.max()),
            "bvls_relative_residual_gaps": {regions[i]: gap for i, gap in gaps.items()},
        }
    write_rows(folder / "summary.csv", summary)
    write_json(folder / "solver_checks.json", checks)


def hash_tree(folder):
    return {
        str(path.relative_to(folder)): sha(path)
        for path in sorted(folder.rglob("*"))
        if path.is_file() and path.name not in {"verification.json", "run_status.json"}
    }


def verify(folder, compare=None):
    if json.loads((folder / "run_status.json").read_text())["status"] != "COMPLETE":
        raise ValueError(f"Run did not complete: {folder}")
    report = json.loads((folder / "verification.json").read_text())
    if report["output_sha256"] != hash_tree(folder):
        raise ValueError(f"Output integrity check failed: {folder}")
    if compare is not None:
        other = verify(compare)
        first = {k: v for k, v in report["output_sha256"].items() if k.split("/")[0] in ATLAS_SIZES}
        second = {k: v for k, v in other["output_sha256"].items() if k.split("/")[0] in ATLAS_SIZES}
        if not first or first != second:
            raise ValueError("Scientific artifacts differ. Compare with the same atlases and software environment.")
    return report


def run(args):
    if platform.system() != "Linux" or not os.environ.get("SLURM_JOB_ID"):
        raise SystemExit("Run the scientific pipeline inside a Linux Slurm allocation.")
    source_root = args.source_root.resolve()
    config_path = args.config.resolve()
    config = json.loads(config_path.read_text())
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = HERE / "runs" / f"run_{stamp}"
    output.mkdir(parents=True, exist_ok=False)
    print(f"RUN_DIRECTORY={output}", flush=True)
    status = output / "run_status.json"
    write_json(status, {"status": "RUNNING"})
    try:
        frozen = output / "inputs"
        frozen.mkdir()
        inputs = {}
        def snapshot(key, source):
            path = frozen / f"{key}_{source.name}"
            shutil.copyfile(source, path)
            inputs[key] = {"source": str(source), "snapshot": str(path.relative_to(output)),
                           "sha256": sha(path)}
            return path

        snapshot("config", config_path)
        snapshot("pipeline", Path(__file__))
        snapshot("launcher", HERE / "run_on_slurm.sh")
        genes = read_panel(snapshot("gene_panel", source_root / config["gene_panel"]))
        reference_path = snapshot("reference", source_root / config["reference"])
        subclasses, reference = aligned(reference_path, genes)
        if len(subclasses) != 19:
            raise ValueError("Expected 19 reference subclasses")
        atlases = list(ATLAS_SIZES) if args.atlas == "both" else [args.atlas]
        for atlas in atlases:
            spec = config["atlases"][atlas]
            target_path = snapshot(f"{atlas}_target", source_root / spec["target"])
            metadata = snapshot(f"{atlas}_metadata", source_root / spec["metadata"])
            snapshot(f"{atlas}_abagen_config", source_root / spec["abagen_config"])
            regions = read_regions(metadata, spec["label_field"], ATLAS_SIZES[atlas])
            _, target = aligned(target_path, genes, regions)
            atlas_run(output / atlas, genes, subclasses, regions, reference, target)
            print(f"{atlas}: {output / atlas / 'summary.csv'}", flush=True)
        write_json(output / "manifest.json", {
            "atlases": atlases, "inputs": inputs, "python": sys.version,
            "numpy": np.__version__, "scipy": scipy.__version__, "platform": platform.platform(),
            "slurm_job_id": os.environ["SLURM_JOB_ID"], "nnls_maxiter": MAXITER,
            "near_zero_threshold": NEAR_ZERO, "solver_check_tolerance": KKT_TOL,
        })
        write_json(output / "verification.json", {"output_sha256": hash_tree(output)})
        write_json(status, {"status": "COMPLETE"})
        verify(output)
    except Exception:
        write_json(status, {"status": "FAILED", "traceback": traceback.format_exc()})
        raise


def self_test():
    design = np.array([[2., 0.], [0., 3.], [1., 2.], [4., 1.]])
    known = np.array([[1., 0.], [0.25, 0.75]])
    target = design @ known
    weights, *_ = fit_checked(design, target)
    np.testing.assert_allclose(weights, known, atol=1e-12)
    assert score(target, design @ weights)["rmse_saved_scale"] < 1e-12
    flat = np.broadcast_to(target.mean(axis=1, keepdims=True), target.shape)
    result = score(target, flat)
    np.testing.assert_allclose([result["saved_scale_sse_over_gene_mean"],
                               result["profile_sse_over_uniform"]], [1, 1])
    target_total = target.sum(axis=1, keepdims=True)
    reference_total = design.sum(axis=1, keepdims=True)
    for normalize_target, normalize_reference in VARIANTS.values():
        x = design / reference_total if normalize_reference else design
        y = target / target_total if normalize_target else target
        fit, *_ = fit_checked(x, y)
        prediction = x @ fit
        if normalize_target:
            prediction *= target_total
        if normalize_target == normalize_reference:
            np.testing.assert_allclose(prediction, target, atol=1e-12)
    print("Synthetic solver, score and scale checks passed.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    launch = commands.add_parser("run")
    launch.add_argument("--source-root", type=Path, default=HERE.parent)
    launch.add_argument("--config", type=Path, default=HERE / "inputs.json")
    launch.add_argument("--atlas", choices=[*ATLAS_SIZES, "both"], default="both")
    check = commands.add_parser("verify")
    check.add_argument("run_directory", type=Path)
    check.add_argument("--compare", type=Path)
    commands.add_parser("self-test")
    args = parser.parse_args()
    if args.command == "run":
        run(args)
    elif args.command == "verify":
        verify(args.run_directory, args.compare)
        print("Verification passed.")
    else:
        self_test()


if __name__ == "__main__":
    main()
