"""Render all manuscript figures from a completed normalization audit.

Requires NumPy, Matplotlib, and NiBabel. Run with --help for input options.
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np

HERE = Path(__file__).resolve().parent
ATLAS_ROOT = HERE.parent / "data/raw/atlases"
ATLAS_NAMES = {"dk86": "DK86", "bn": "BN246"}
ATLAS_FILES = {"dk86": "DK86/DK86_MNI152.nii.gz", "bn": "BN/BN_Atlas_246_2mm.nii.gz"}
CONDITIONS = {
    "saved_scale": "Saved scale",
    "target_only": "Target only",
    "reference_only": "Reference only",
    "both": "Both",
}

# Edit these settings to restyle all figures together.
STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "font.weight": "bold",
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.labelweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.labelcolor": "#253247",
    "text.color": "#253247",
    "pdf.fonttype": 42,
    "savefig.dpi": 300,
}
COLORS = dict(zip(CONDITIONS, ("#536578", "#AD6636", "#576BB6", "#147D79")))
HEATMAP = "Blues"
BRAIN_CMAP = "viridis"
MISSING_COLOR = "#c9cdd3"
FIGURE_SIZES = {
    "design": (10, 5.2), "sparsity": (6.6, 4), "heatmaps": (9, 7),
    "maps": (6.5, 7), "supplement_maps": (11, 6), "reconstruction": (6.6, 4),
}
MAP_CONDITIONS = ("reference_only", "both")


def read_summary(run, atlas):
    with (run / atlas / "summary.csv").open(newline="") as stream:
        return {row["condition"]: row for row in csv.DictReader(stream)}


def read_weights(run, atlas):
    weights = {}
    for condition in CONDITIONS:
        path = run / atlas / condition / "relative_weights.csv"
        with path.open(newline="") as stream:
            reader = csv.reader(stream)
            header = next(reader)[1:]
            rows = list(reader)
        row_names = [row[0] for row in rows]
        if not weights:
            regions, subclasses = row_names, header
        if row_names != regions or header != subclasses:
            raise ValueError(f"Inconsistent region or subclass order in {path}")
        weights[condition] = np.array([row[1:] for row in rows], dtype=float)
    return regions, subclasses, weights


def design_figure(run):
    prepared = run / "dk86" / "prepared"
    excerpts = {}
    reference_totals = {}
    for normalized in (False, True):
        suffix = "_gene_sum_normalized" if normalized else ""
        with (prepared / f"target{suffix}.csv").open(newline="") as stream:
            reader = csv.reader(stream)
            next(reader)
            rows = [next(reader) for _ in range(3)]
        genes = [row[0] for row in rows]
        excerpts[normalized] = np.array([row[1:6] for row in rows], dtype=float)
        with (prepared / f"reference{suffix}.csv").open(newline="") as stream:
            reader = csv.reader(stream)
            next(reader)
            rows = [next(reader) for _ in genes]
        if [row[0] for row in rows] != genes:
            raise ValueError("The target and reference gene orders differ")
        reference_totals[normalized] = np.array([row[1:] for row in rows], dtype=float).sum(axis=1)

    fig = plt.figure(figsize=FIGURE_SIZES["design"], facecolor="#F5F7FA", layout="constrained")
    grid = fig.add_gridspec(2, 4, height_ratios=(0.75, 3.2))
    header = fig.add_subplot(grid[0, :])
    header.axis("off")
    header.text(0.02, 0.72, "Gene-sum normalization conditions",
                fontsize=22, fontweight="bold", va="center", color="black")
    header.text(0.02, 0.18, "DK86 excerpt from the first three genes in the fixed panel", color="black")

    for i, (condition, label) in enumerate(CONDITIONS.items()):
        card = fig.add_subplot(grid[1, i])
        card.set_facecolor("white")
        card.set(xlim=(0, 1), ylim=(0, 1), xticks=[], yticks=[])
        for spine in card.spines.values():
            spine.set_visible(False)
        card.axhspan(0.972, 1, color=COLORS[condition])
        card.text(0.08, 0.87, f"{chr(65 + i)}   {label}", transform=card.transAxes,
                  color="black", fontsize=14, fontweight="bold")
        target_on = condition in ("target_only", "both")
        reference_on = condition in ("reference_only", "both")
        card.text(0.08, 0.75, "AHBA regions", fontweight="bold", color="black")
        tiles = card.inset_axes([0.08, 0.55, 0.84, 0.17])
        values = excerpts[target_on]
        tiles.imshow(values, cmap="Blues", aspect="auto", vmin=0, vmax=values.max() or 1,
                     interpolation="nearest")
        tiles.set_xticks(np.arange(-0.5, values.shape[1], 1), minor=True)
        tiles.set_yticks(np.arange(-0.5, values.shape[0], 1), minor=True)
        tiles.grid(which="minor", color="white", linewidth=1.5)
        tiles.tick_params(which="both", left=False, bottom=False, labelleft=False, labelbottom=False)
        for spine in tiles.spines.values():
            spine.set_visible(False)
        card.text(0.08, 0.47, "Divide by row sum" if target_on else "Use saved scale",
                  fontsize=10, color="black")

        card.text(0.08, 0.33, "AIBS gene totals", fontweight="bold", color="black")
        bars = card.inset_axes([0.33, 0.09, 0.56, 0.19])
        totals = reference_totals[reference_on]
        bars.barh(np.arange(len(genes)), totals, color="#7456A1", height=0.65)
        bars.set_xlim(0, totals.max() * 1.42)
        bars.invert_yaxis()
        bars.axis("off")
        for row, (gene, total) in enumerate(zip(genes, totals)):
            bars.text(-0.06, row, gene, transform=bars.get_yaxis_transform(),
                      ha="right", va="center", fontsize=9, color="black")
            bars.text(total + totals.max() * 0.05, row, f"{total:.3g}",
                      va="center", fontsize=9, color="black")
    return fig


def condition_bars(ax, summaries, metric, multiplier=1):
    positions = np.arange(len(ATLAS_NAMES))
    width = 0.18
    for index, (condition, label) in enumerate(CONDITIONS.items()):
        values = [float(summaries[atlas][condition][metric]) * multiplier for atlas in ATLAS_NAMES]
        ax.bar(positions + (index - 1.5) * width, values, width, color=COLORS[condition], label=label)
    ax.set_xticks(positions, ATLAS_NAMES.values())


def atlas_slice(run, manifest, atlas, atlas_path, regions, z_mm):
    metadata = run / manifest["inputs"][f"{atlas}_metadata"]["snapshot"]
    # DK86's archived header has an unnamed first column with the parcel names.
    with metadata.open(newline="") as stream:
        rows = list(csv.reader(stream))
    label_to_id = ({row[0]: int(row[1]) for row in rows[1:]} if atlas == "dk86"
                   else {row[1]: int(row[0]) for row in rows[1:]})
    ids = [label_to_id[region] for region in regions]
    if len(ids) != len(set(ids)):
        raise ValueError(f"Duplicate parcel IDs for {atlas}")
    image = nib.as_closest_canonical(nib.load(atlas_path))
    affine = image.affine
    if not np.allclose(affine[:3, :3], np.diag(np.diag(affine[:3, :3])), atol=1e-4):
        raise ValueError(f"Expected an axis-aligned atlas: {atlas_path}")
    z_index = int(round((z_mm - affine[2, 3]) / affine[2, 2]))
    if not 0 <= z_index < image.shape[2]:
        raise ValueError(f"Requested axial coordinate is outside {atlas_path}")
    volume = np.asarray(image.dataobj)
    if set(np.unique(volume)) - {0} != set(ids):
        raise ValueError(f"Atlas voxel labels do not match the run metadata: {atlas_path}")
    labels = volume[:, :, z_index].astype(int).T
    if not np.any(labels):
        raise ValueError(f"No atlas parcels at the requested axial coordinate: {atlas_path}")
    y, x = np.nonzero(labels)
    return labels[y.min():y.max() + 1, x.min():x.max() + 1], ids, affine[2, 2] * z_index + affine[2, 3]


def sparsity_figure(summaries, fig=None):
    if fig is None:
        fig = plt.figure(figsize=FIGURE_SIZES["sparsity"], layout="constrained")
    ax = fig.subplots()
    condition_bars(ax, summaries, "near_zero_fraction", 100)
    ax.set(ylabel="Near-zero weights (%)", ylim=(0, 60))
    ax.set_title("A   Near-zero subclass weights", loc="left", fontweight="bold")
    ax.legend(frameon=False, ncols=2, loc="upper center")
    return fig


def heatmap_figure(atlas_data, threshold, fig=None, panel_labels=("A", "B")):
    if fig is None:
        fig = plt.figure(figsize=FIGURE_SIZES["heatmaps"], layout="constrained")
    axes = fig.subplots(1, 2)
    for ax, (atlas, name), panel in zip(axes, ATLAS_NAMES.items(), panel_labels):
        _, subclasses, weights = atlas_data[atlas]
        fractions = []
        for matrix in weights.values():
            defined = matrix[np.isfinite(matrix).all(axis=1)]
            fractions.append((defined <= threshold).mean(axis=0) * 100)
        heat = ax.imshow(np.array(fractions).T, cmap=HEATMAP, vmin=0, vmax=100, aspect="auto")
        ax.set_title(f"{panel}   {name}", loc="left", fontweight="bold")
        ax.set_yticks(range(len(subclasses)), subclasses)
        ax.set_xticks(range(len(CONDITIONS)), CONDITIONS.values(), rotation=35, ha="right")
    fig.colorbar(heat, ax=axes, label="Near-zero parcels (%)", shrink=0.85)
    return fig


def maps_figure(atlas_data, slices, subclass, conditions, fig=None, panel_label=None):
    size = "maps" if len(conditions) == 2 else "supplement_maps"
    if fig is None:
        fig = plt.figure(figsize=FIGURE_SIZES[size], layout="constrained")
    axes = fig.subplots(2, len(conditions))
    # Match the scale between the main and supplementary maps for a subclass.
    values_by_atlas = {
        atlas: {condition: matrix[:, subclasses.index(subclass)] for condition, matrix in weights.items()}
        for atlas, (_, subclasses, weights) in atlas_data.items()
    }
    vmax = max(np.nanmax(values) for arrays in values_by_atlas.values() for values in arrays.values())
    for row, (atlas, name) in enumerate(ATLAS_NAMES.items()):
        labels, ids, actual_z = slices[atlas]
        for col, condition in enumerate(conditions):
            ax = axes[row, col]
            lookup = np.full(max(ids) + 1, np.nan)
            lookup[ids] = values_by_atlas[atlas][condition]
            values = lookup[labels]
            missing = np.ma.masked_where((labels == 0) | np.isfinite(values), labels)
            ax.imshow(missing, cmap=mpl.colors.ListedColormap([MISSING_COLOR]),
                      origin="lower", interpolation="nearest")
            mapped = ax.imshow(np.ma.masked_invalid(values), cmap=BRAIN_CMAP,
                               vmin=0, vmax=vmax or 1, origin="lower", interpolation="nearest")
            if row == 0:
                ax.set_title(CONDITIONS[condition])
            if col == 0:
                ax.text(-0.04, 0.5, f"{name}\nz = {actual_z:g} mm", transform=ax.transAxes,
                        ha="right", va="center")
            ax.axis("off")
    fig.colorbar(mapped, ax=axes, label="Relative NNLS weight", shrink=0.78)
    heading = f"{subclass} relative weights"
    if panel_label is not None:
        heading = f"{panel_label}   {heading}"
    fig.suptitle(heading, x=0.02, ha="left", fontweight="bold")
    return fig


def reconstruction_figure(summaries, title, metric, ylabel, log_scale=False, fig=None):
    if fig is None:
        fig = plt.figure(figsize=FIGURE_SIZES["reconstruction"], layout="constrained")
    ax = fig.subplots()
    ax.axhline(1, color="#64748B", linestyle="--", linewidth=1, zorder=1)
    for index, (condition, label) in enumerate(CONDITIONS.items()):
        values = [float(summaries[atlas][condition][metric]) for atlas in ATLAS_NAMES]
        positions = np.arange(len(values)) + (index - 1.5) * 0.16
        ax.vlines(positions, 1, values, color=COLORS[condition], alpha=0.5)
        ax.scatter(positions, values, s=64, color=COLORS[condition], label=label,
                   edgecolors="white", linewidths=0.7, zorder=3)
    ax.set_xticks(range(len(ATLAS_NAMES)), ATLAS_NAMES.values())
    ax.set(xlim=(-0.45, 1.45), ylabel=ylabel)
    ax.set_title(title, loc="left", fontweight="bold")
    if log_scale:
        ax.set_yscale("log")
    ax.legend(frameon=False, ncols=2, loc="upper center", bbox_to_anchor=(0.5, -0.11))
    return fig


def save_figure(fig, path, extensions=("pdf", "png")):
    for extension in extensions:
        fig.savefig(path.with_suffix(f".{extension}"))
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=HERE / "runs/primary")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--atlas-root", type=Path, default=ATLAS_ROOT)
    parser.add_argument("--subclass", default="PVALB", help="First main-text map subclass")
    parser.add_argument("--comparison-subclass", default="Astrocyte", help="Second main-text map subclass")
    parser.add_argument("--axial-z", type=float, default=20, help="Axial coordinate in atlas-world mm")
    args = parser.parse_args()
    if args.out.resolve().is_relative_to(args.run.resolve()):
        parser.error("Choose an output directory outside the verified run.")
    status = json.loads((args.run / "run_status.json").read_text())["status"]
    if status != "COMPLETE":
        parser.error(f"The run must be complete: {args.run}")
    manifest = json.loads((args.run / "manifest.json").read_text())
    threshold = manifest["near_zero_threshold"]
    summaries = {atlas: read_summary(args.run, atlas) for atlas in ATLAS_NAMES}
    atlas_data = {atlas: read_weights(args.run, atlas) for atlas in ATLAS_NAMES}
    subclasses = atlas_data["dk86"][1]
    if set(subclasses) != set(atlas_data["bn"][1]):
        parser.error("The atlas results must include the same subclasses.")
    if {args.subclass, args.comparison_subclass} - set(subclasses):
        parser.error(f"Unknown map subclass. Available subclasses: {', '.join(subclasses)}")
    slices = {
        atlas: atlas_slice(args.run, manifest, atlas, args.atlas_root / ATLAS_FILES[atlas],
                           atlas_data[atlas][0], args.axial_z)
        for atlas in ATLAS_NAMES
    }
    coordinates = ", ".join(f"{name} z = {slices[atlas][2]:g} mm" for atlas, name in ATLAS_NAMES.items())
    map_scale_note = (
        f"Axial coordinates are {coordinates}. Within each subclass, all panels share a color scale "
        "based on the full parcel range across both atlases and all four fits. "
        "The colors represent relative nonnegative least-squares (NNLS) weights."
    )
    captions = [
        "Figure 1. Gene-sum normalization conditions. The four panels show the saved-scale, "
        "target-only, reference-only, and joint normalization conditions. AHBA tiles show expression "
        "for the first three genes in the fixed panel across the first five saved DK86 parcels. "
        "Target normalization uses each gene's total across all 86 parcels. AIBS bars show each gene's "
        "expression summed across all 19 reference subclasses. Reference normalization divides each "
        "gene's expression by that sum, yielding a total of 1. Saved values and normalized shares "
        "use separate display scales.",
        f"Figure 2. Near-zero subclass weights. Bars show the percentage of relative "
        f"subclass–parcel weights at or below {threshold:g} for each condition and atlas. "
        "Parcels with a zero total fitted weight are excluded.",
        f"Figure 3. {args.subclass} relative weights under reference-only and joint normalization. "
        "Each map shows fitted parcel weights for one atlas and condition. " + map_scale_note,
        f"Figure 4. {args.comparison_subclass} relative weights under reference-only and joint normalization. "
        "Each map shows fitted parcel weights for one atlas and condition. " + map_scale_note,
        "Figure 5. Saved-scale reconstruction error. Points show in-sample summed squared error (SSE) "
        "divided by the SSE of a control that predicts each gene's observed mean across parcels. "
        "Predictions from target-normalized fits were returned to saved expression units using "
        "observed target gene totals. The vertical axis is logarithmic. Values below the dashed "
        "line at 1 indicate lower error than the control.",
        "Figure 6. Regional-profile reconstruction error. Points show in-sample SSE between observed "
        "and fitted gene profiles, each scaled by its own across-parcel total when positive, divided "
        "by the SSE of a uniform profile. Fitted profiles with zero total were scored as zero vectors. "
        "Values below the dashed line at 1 indicate lower error than the control.",
    ]
    args.out.mkdir(parents=True, exist_ok=True)
    supplement = args.out / "supplement"
    supplement.mkdir(exist_ok=True)
    with mpl.rc_context(STYLE):
        save_figure(design_figure(args.run), args.out / "figure_1_design")
        sparsity = plt.figure(figsize=(13, 7), layout="constrained")
        bars, heatmaps = sparsity.subfigures(1, 2, width_ratios=(1, 2), wspace=0.06)
        sparsity_figure(summaries, bars)
        heatmap_figure(atlas_data, threshold, heatmaps, panel_labels=("B", "C"))
        save_figure(sparsity, args.out / "figure_2_sparsity")

        maps = plt.figure(figsize=(12, 6.5), layout="constrained")
        left, right = maps.subfigures(1, 2, wspace=0.07)
        maps_figure(atlas_data, slices, args.subclass, MAP_CONDITIONS, left, panel_label="A")
        maps_figure(atlas_data, slices, args.comparison_subclass, MAP_CONDITIONS, right, panel_label="B")
        save_figure(maps, args.out / "figure_3_subclass_maps")

        reconstruction = plt.figure(figsize=(11, 4.4), layout="constrained")
        saved, profiles = reconstruction.subfigures(1, 2, wspace=0.06)
        reconstruction_figure(
            summaries, "A   Saved-scale reconstruction error", "saved_scale_sse_over_gene_mean",
            "SSE / gene-mean control SSE", log_scale=True, fig=saved)
        reconstruction_figure(
            summaries, "B   Regional-profile reconstruction error", "profile_sse_over_uniform",
            "SSE / uniform-profile control SSE", fig=profiles)
        save_figure(reconstruction, args.out / "figure_4_reconstruction")

        captions = [
            captions[0],
            captions[1] + " Panels B and C show the corresponding percentage of eligible parcels "
            "for each subclass and condition.",
            f"Figure 3. {args.subclass} and {args.comparison_subclass} relative weights under "
            "reference-only and joint normalization. Each map shows fitted parcel weights "
            "for one atlas and condition. " + map_scale_note
            + (" PVALB was selected because its saved-scale weights were zero in both atlases."
               if args.subclass == "PVALB" else "")
            + (" Astrocyte was selected because its weights were positive in every parcel "
               "under all four conditions." if args.comparison_subclass == "Astrocyte" else ""),
            "Figure 4. Expression reconstruction against controls. (A) "
            + captions[4].split(". ", 2)[2] + " (B) " + captions[5].split(". ", 2)[2],
        ]
        for index, subclass in enumerate(subclasses, start=1):
            save_figure(maps_figure(atlas_data, slices, subclass, tuple(CONDITIONS)),
                        supplement / f"figure_S{index:02d}_subclass_maps")
            captions.append(
                f"Figure S{index}. {subclass} relative weights across all four conditions. "
                + map_scale_note
            )
    (args.out / "captions.txt").write_text("\n\n".join(captions) + "\n")


if __name__ == "__main__":
    main()
