#!/usr/bin/env python3
"""Plot DDI ablation results in exactly three figures:
1) one figure with ALL test-set experiments,
2) one figure with ALL validation-set experiments,
3) one Pearson correlation heatmap for the kernel experiment only.

The script reads either extracted CSVs or the original translation_*.zip archives.

Usage:
    python plot_results_all_experiments.py
    python plot_results_all_experiments.py --root /path/to/project --output figures
    python plot_results_all_experiments.py --format pdf

Expected files (either extracted or inside the ZIPs):
    results/baseline/baseline_models_test.csv
    results/baseline/baseline_models_validation.csv
    results/markov/markov_models_test.csv
    results/markov/markov_models_validation.csv
    results/kernel/kernel_models_test.csv
    results/kernel/kernel_models_validation.csv
    results/kernel/kernel_pearson_corr.csv
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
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
    "ROC-AUC": "ROC-AUC",
    "Average Precision": "AP",
    "Precision": "Precision",
    "Recall": "Recall",
    "F1-Score": "F1",
    "Tuned F1-Score": "Tuned F1",
}
VERSION_LABELS = {
    "baseline": "Baseline",
    "markov": "Markov expansion",
    "kernel": "Kernel expansion",
}
GROUP_PALETTE = dict(zip(GROUPS, sns.color_palette("colorblind", len(GROUPS))))


def read_result(root: Path, version: str, suffix: str) -> pd.DataFrame:
    """Prefer extracted CSVs."""
    filename = f"{version}_{suffix}.csv"
    relative = Path("results") / version / filename

    for path in (root / relative, root / version / filename, root / filename):
        if path.is_file():
            return pd.read_csv(path, index_col=0)

    raise FileNotFoundError(f"Could not find {relative}")


def load_ablation(root: Path, version: str, split: str) -> pd.DataFrame:
    """Load one experiment file and convert it into long format for Seaborn."""
    df = read_result(root, version, f"models_{split}")
    expected = {f"{model} {group}" for model in MODELS for group in GROUPS}
    if not df.index.is_unique or set(df.index) != expected:
        raise ValueError(f"Unexpected experiment labels in {version}/{split}: {sorted(df.index)}")

    df = df[METRICS].apply(pd.to_numeric, errors="raise")
    if not np.isfinite(df.to_numpy()).all():
        raise ValueError(f"Non-finite metric values found in {version}/{split}")

    df = df.rename_axis("Experiment").reset_index()
    df[["Model", "Feature group"]] = df["Experiment"].str.split(" ", n=1, expand=True)
    df["Version"] = version
    df["Version label"] = df["Version"].map(VERSION_LABELS)
    df["Model label"] = df["Model"].map(MODELS)

    df_long = df.melt(
        id_vars=["Model", "Model label", "Feature group", "Version", "Version label"],
        value_vars=METRICS,
        var_name="Metric",
        value_name="Score",
    )
    return df_long


def save_figure(fig: plt.Figure, output: Path, name: str, formats: list[str], dpi: int) -> None:
    for extension in formats:
        path = output / f"{name}.{extension}"
        fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
        print(f"Saved {path}")
    plt.close(fig)


def style_metric_axes(ax: plt.Axes) -> None:
    ax.set_ylim(0, 1)
    ax.set_xlabel("")
    ax.set_ylabel("Score")
    ax.set_xticks(range(len(METRICS)))
    ax.set_xticklabels([METRIC_LABELS[m] for m in METRICS], rotation=25, ha="right")
    ax.grid(axis="x", visible=False)
    ax.set_axisbelow(True)
    sns.despine(ax=ax)


def plot_all_experiments_one_split(df: pd.DataFrame, split: str, output: Path, formats: list[str], dpi: int) -> None:
    """Create a single figure containing all versions and both classifiers for one split."""
    fig, axes = plt.subplots(3, 2, figsize=(18, 14), sharey=True)

    version_order = ["baseline", "markov", "kernel"]
    model_order = ["LR", "RF"]
    legend_handles = None
    legend_labels = None

    for i, version in enumerate(version_order):
        for j, model in enumerate(model_order):
            ax = axes[i, j]
            subset = df[(df["Version"] == version) & (df["Model"] == model)]
            sns.barplot(
                data=subset,
                x="Metric",
                y="Score",
                hue="Feature group",
                order=METRICS,
                hue_order=GROUPS,
                palette=GROUP_PALETTE,
                errorbar=None,
                ax=ax,
            )
            ax.set_title(f"{VERSION_LABELS[version]} — {MODELS[model]}")
            style_metric_axes(ax)

            if j > 0:
                ax.set_ylabel("")

            handles, labels = ax.get_legend_handles_labels()
            if legend_handles is None:
                legend_handles = handles
                legend_labels = labels
            if ax.get_legend() is not None:
                ax.get_legend().remove()

    fig.suptitle(f"Ablation study — {split.capitalize()} set", fontsize=18)
    fig.legend(
        legend_handles,
        legend_labels,
        title="Feature group",
        loc="lower center",
        ncol=4,
        frameon=False,
        bbox_to_anchor=(0.5, 0.02),
    )
    fig.tight_layout(rect=(0, 0.08, 1, 0.96))
    save_figure(fig, output, f"all_experiments_{split}", formats, dpi)


def plot_kernel_correlation(root: Path, output: Path, formats: list[str], dpi: int, full_matrix: bool = False) -> None:
    corr = read_result(root, "kernel", "pearson_corr")
    if set(corr.index) != set(corr.columns) or not corr.index.is_unique or not corr.columns.is_unique:
        raise ValueError("Unexpected labels in kernel Pearson correlation matrix")

    corr = corr.loc[corr.columns, corr.columns].apply(pd.to_numeric, errors="raise")
    if not np.allclose(corr, corr.T, equal_nan=True):
        raise ValueError("Kernel Pearson correlation matrix is not symmetric")

    mask = None if full_matrix else np.triu(np.ones(corr.shape, dtype=bool), k=1)
    feature_names = [name.replace("_", " ") for name in corr.columns]
    size = max(10, 0.58 * len(corr) + 3)

    fig, ax = plt.subplots(figsize=(size, size))
    sns.heatmap(
        corr,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        vmin=-1,
        vmax=1,
        center=0,
        square=True,
        linewidths=0.4,
        xticklabels=feature_names,
        yticklabels=feature_names,
        annot_kws={"size": 9},
        cbar_kws={"label": "Pearson correlation (r)", "shrink": 0.8},
        ax=ax,
    )
    ax.set_title("Kernel experiment — Pearson correlation", pad=15)
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    plt.setp(ax.get_yticklabels(), rotation=0)
    fig.tight_layout()
    save_figure(fig, output, "kernel_pearson_heatmap", formats, dpi)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="Project or archive directory (default: current directory)")
    parser.add_argument("--output", type=Path, default=None, help="Output directory for figures (default: ROOT/figures)")
    parser.add_argument("--format", choices=["png", "pdf", "both"], default="both", help="Figure export format")
    parser.add_argument("--dpi", type=int, default=300, help="PNG resolution")
    parser.add_argument("--full-matrix", action="store_true", help="Show the full kernel correlation matrix instead of only the lower triangle")
    args = parser.parse_args()

    output = args.output if args.output is not None else args.root / "figures"
    output.mkdir(parents=True, exist_ok=True)
    formats = ["png", "pdf"] if args.format == "both" else [args.format]

    sns.set_theme(context="paper", style="whitegrid", font_scale=1.15)

    split_data = {}
    for split in SPLITS:
        split_frames = [load_ablation(args.root, version, split) for version in VERSIONS]
        split_data[split] = pd.concat(split_frames, ignore_index=True)
        plot_all_experiments_one_split(split_data[split], split, output, formats, args.dpi)

    plot_kernel_correlation(args.root, output, formats, args.dpi, args.full_matrix)


if __name__ == "__main__":
    main()
