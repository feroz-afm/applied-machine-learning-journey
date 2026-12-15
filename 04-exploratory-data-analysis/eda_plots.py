"""Standard EDA figures saved to outputs/ (histograms, box plots, correlation heatmap)."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def histograms(df, out_dir):
    cols = df.select_dtypes("number").columns
    fig, axes = plt.subplots(1, len(cols), figsize=(4 * len(cols), 3))
    for ax, col in zip(np.atleast_1d(axes), cols, strict=True):
        ax.hist(df[col], bins=20, color="#4C72B0", edgecolor="white")
        ax.set_title(col)
    return _save(fig, out_dir, "histograms.png")


def correlation_heatmap(df, out_dir):
    corr = df.corr(numeric_only=True)
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)), corr.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(corr)), corr.columns)
    for i in range(len(corr)):
        for j in range(len(corr)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im)
    return _save(fig, out_dir, "correlation.png")


def boxplot_by_group(df, value, group, out_dir):
    groups = sorted(df[group].unique())
    fig, ax = plt.subplots(figsize=(5, 3))
    ax.boxplot([df.loc[df[group] == g, value] for g in groups])
    ax.set_xticks(range(1, len(groups) + 1), groups)
    ax.set_ylabel(value)
    return _save(fig, out_dir, f"box_{value}_by_{group}.png")


def _save(fig, out_dir, name):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out / name, dpi=120)
    plt.close(fig)
    return out / name


if __name__ == "__main__":
    from eda_summary import iris_frame

    df = iris_frame()
    for path in (histograms(df, "outputs"), correlation_heatmap(df, "outputs"),
                 boxplot_by_group(df, "petal length (cm)", "species", "outputs")):
        print("saved", path)
