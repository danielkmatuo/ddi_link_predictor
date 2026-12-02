"""Plot the DDI ablation and Pearson correlation CSVs without retraining.

Usage:
    python plot_results.py
    python plot_results.py --root /path/to/project --output figures
    python plot_results.py --compare-versions --format pdf

--root contains results/.
Dependencies: pandas, numpy, matplotlib, seaborn>=0.12.
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Save figures without requiring a graphical session.
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


VERSIONS = ["baseline", "markov", "kernel"]
SPLITS = ["test", "validation"]
MODELS = {"LR": "Logistic Regression", "RF": "Random Forest"}
GROUPS = [
    "TOPOLOGY", "MARKOV", "KERNEL", "TOPOLOGY + MARKOV",
    "TOPOLOGY + KERNEL", "MARKOV + KERNEL", "ALL",
]
METRICS = [
    "ROC-AUC", "Average Precision", "Precision", "Recall",
    "F1-Score", "Tuned F1-Score",
]
METRIC_LABELS = {
    "ROC-AUC": "ROC-AUC", "Average Precision": "AP",
    "Precision": "Precision", "Recall": "Recall",
    "F1-Score": "F1", "Tuned F1-Score": "Tuned F1",
}
VERSION_LABELS = {
    "baseline": "Baseline", "markov": "Markov expansion",
    "kernel": "Kernel expansion",
}
# Keep colors consistent across every figure.
GROUP_PALETTE = dict(zip(GROUPS, sns.color_palette("colorblind", len(GROUPS))))
VERSION_PALETTE = dict(zip(VERSIONS, sns.color_palette("colorblind", len(VERSIONS))))


def read_result(root, version, suffix):
    """Prefer extracted CSVs"""
    filename = f"{version}_{suffix}.csv"
    relative = Path("results") / version / filename
    for path in (root / relative, root / version / filename, root / filename):
        if path.is_file():
            return pd.read_csv(path, index_col=0)

    raise FileNotFoundError(f"Could not find {relative}")


def load_ablation(root, version, split):
    """Convert one wide metrics CSV into long format for Seaborn."""
    df = read_result(root, version, f"models_{split}")
    expected = {f"{model} {group}" for model in MODELS for group in GROUPS}
    if not df.index.is_unique or set(df.index) != expected:
        raise ValueError(f"Unexpected or duplicate experiment labels in {version}/{split}")
    df = df[METRICS].apply(pd.to_numeric, errors="raise")
    if not np.isfinite(df.to_numpy()).all() or not df.ge(0).all().all() or not df.le(1).all().all():
        raise ValueError(f"Invalid metric scores in {version}/{split}")
    df = df.rename_axis("Experiment").reset_index()
    df[["Model", "Feature group"]] = df["Experiment"].str.split(" ", n=1, expand=True)
    df["Version"] = version
    return df.melt(
        id_vars=["Model", "Feature group", "Version"],
        value_vars=METRICS, var_name="Metric", value_name="Score",
    )


def save_figure(fig, output, name, formats, dpi):
    for extension in formats:
        path = output / f"{name}.{extension}"
        fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
        print(f"Saved {path}")
    plt.close(fig)


def format_metric_axis(ax):
    ax.set_ylim(0, 1)
    ax.set_xlabel("")
    ax.set_ylabel("Score")
    ax.set_xticks(range(len(METRICS)), [METRIC_LABELS[m] for m in METRICS])
    ax.grid(axis="x", visible=False)
    ax.set_axisbelow(True)
    sns.despine(ax=ax)


def plot_ablation(df, version, split, output, formats, dpi):
    """One figure per version/split; one panel per classifier."""
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharey=True)
    for ax, (model, title) in zip(axes, MODELS.items()):
        sns.barplot(
            data=df[df["Model"] == model], x="Metric", y="Score",
            hue="Feature group", order=METRICS, hue_order=GROUPS,
            palette=GROUP_PALETTE, errorbar=None, ax=ax,
        )
        ax.set_title(title)
        format_metric_axis(ax)
        handles, labels = ax.get_legend_handles_labels()
        ax.get_legend().remove()

    fig.suptitle(f"{VERSION_LABELS[version]} — {split.capitalize()} set", fontsize=15)
    fig.legend(handles, labels, title="Feature group", loc="lower center",
               ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.015))
    fig.tight_layout(rect=(0, 0.13, 1, 0.95))
    save_figure(fig, output, f"{version}_ablation_{split}", formats, dpi)


def plot_correlation(root, version, output, formats, dpi, full_matrix=False):
    """Plot the already-computed Pearson matrix, not correlations of metrics."""
    corr = read_result(root, version, "pearson_corr")
    if set(corr.index) != set(corr.columns) or not corr.index.is_unique or not corr.columns.is_unique:
        raise ValueError(f"Unexpected correlation matrix labels for {version}")
    corr = corr.loc[corr.columns, corr.columns].apply(pd.to_numeric, errors="raise")
    if not np.allclose(corr, corr.T, equal_nan=True):
        raise ValueError(f"Non-symmetric Pearson matrix for {version}")

    mask = None if full_matrix else np.triu(np.ones(corr.shape, dtype=bool), k=1)
    # Keep feature names identical to the CSV, replacing underscores only.
    names = [name.replace("_", " ") for name in corr.columns]
    size = max(10, 0.58 * len(corr) + 3)
    fig, ax = plt.subplots(figsize=(size, size))
    sns.heatmap(
        corr, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r",
        vmin=-1, vmax=1, center=0, square=True, linewidths=0.4,
        xticklabels=names, yticklabels=names, annot_kws={"size": 9},
        cbar_kws={"label": "Pearson correlation (r)", "shrink": 0.8}, ax=ax,
    )
    ax.set_title(f"{VERSION_LABELS[version]} — Pearson correlation", pad=15)
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    plt.setp(ax.get_yticklabels(), rotation=0)
    fig.tight_layout()
    save_figure(fig, output, f"{version}_pearson_heatmap", formats, dpi)


def plot_version_comparison(df, split, model, output, formats, dpi):
    """Optional: compare the three versions for each feature group."""
    fig, axes = plt.subplots(4, 2, figsize=(14, 13), sharey=True)
    for ax, group in zip(axes.flat, GROUPS):
        subset = df[(df["Model"] == model) & (df["Feature group"] == group)]
        sns.barplot(
            data=subset, x="Metric", y="Score", hue="Version",
            order=METRICS, hue_order=VERSIONS, palette=VERSION_PALETTE,
            errorbar=None, ax=ax,
        )
        ax.set_title(group)
        format_metric_axis(ax)
        handles, labels = ax.get_legend_handles_labels()
        ax.get_legend().remove()
    axes.flat[-1].set_visible(False)
    fig.suptitle(f"{MODELS[model]} — {split.capitalize()} set: experiment comparison", fontsize=15)
    fig.legend(handles, [VERSION_LABELS[v] for v in labels], loc="lower center",
               ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.015))
    fig.tight_layout(rect=(0, 0.05, 1, 0.96))
    save_figure(fig, output, f"compare_{split}_{model.lower()}", formats, dpi)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="Project or archive directory (default: current directory)")
    parser.add_argument("--output", type=Path, default=None, help="Figure directory (default: ROOT/figures)")
    parser.add_argument("--format", choices=["png", "pdf", "both"], default="both", help="Output format")
    parser.add_argument("--dpi", type=int, default=300, help="PNG resolution")
    parser.add_argument("--full-matrix", action="store_true", help="Show both triangles of each correlation matrix")
    parser.add_argument("--compare-versions", action="store_true", help="Also compare baseline, Markov and kernel versions in four additional figures")
    args = parser.parse_args()
    output = args.output if args.output is not None else args.root / "figures"
    output.mkdir(parents=True, exist_ok=True)
    formats = ["png", "pdf"] if args.format == "both" else [args.format]
    sns.set_theme(context="paper", style="whitegrid", font_scale=1.15)
    data = {split: [] for split in SPLITS}

    for version in VERSIONS:
        for split in SPLITS:
            df = load_ablation(args.root, version, split)
            data[split].append(df)
            plot_ablation(df, version, split, output, formats, args.dpi)
        plot_correlation(args.root, version, output, formats, args.dpi, args.full_matrix)

    if args.compare_versions:
        for split in SPLITS:
            df = pd.concat(data[split], ignore_index=True)
            for model in MODELS:
                plot_version_comparison(df, split, model, output, formats, args.dpi)


if __name__ == "__main__":
    main()
