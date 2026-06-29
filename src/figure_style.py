from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt


SECTOR_PALETTE = {
    "Communication Services": "#4E79A7",
    "Consumer Discretionary": "#F28E2B",
    "Consumer Staples": "#59A14F",
    "Energy": "#8CD17D",
    "Financials": "#B07AA1",
    "Health Care": "#E15759",
    "Industrials": "#76B7B2",
    "Information Technology": "#EDC948",
    "Materials": "#9C755F",
    "Real Estate": "#BAB0AC",
    "Utilities": "#FF9DA7",
    "Unknown": "#9CA3AF",
}

LAYER_COLORS = {
    "return": "#2F6B9A",
    "partial": "#D07C40",
}

METHOD_COLORS = {
    "leiden": "#2F6B9A",
    "louvain": "#D07C40",
    "greedy_modularity": "#5B8C5A",
    "label_propagation": "#8B6BB1",
}

CRISIS_SPANS = [
    ("Global financial crisis", "2007-12-01", "2009-06-30"),
    ("COVID shock", "2020-02-01", "2020-06-30"),
]


def apply_thesis_style() -> None:
    try:
        plt.style.use("seaborn-v0_8-whitegrid")
    except OSError:
        plt.style.use("default")

    plt.rcParams.update(
        {
            "figure.dpi": 120,
            "savefig.dpi": 350,
            "figure.figsize": (7.0, 4.2),
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 9,
            "axes.titlesize": 10.5,
            "axes.labelsize": 9,
            "axes.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#444444",
            "axes.linewidth": 0.8,
            "grid.color": "#D8DEE6",
            "grid.linewidth": 0.55,
            "grid.alpha": 0.65,
            "legend.frameon": False,
            "legend.fontsize": 8,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def shade_crises(ax, ymin: float | None = None, ymax: float | None = None) -> None:
    import pandas as pd

    for label, start, end in CRISIS_SPANS:
        ax.axvspan(pd.Timestamp(start), pd.Timestamp(end), color="#B8BEC8", alpha=0.22, lw=0)
        if ymin is not None and ymax is not None:
            ax.text(
                pd.Timestamp(start) + (pd.Timestamp(end) - pd.Timestamp(start)) / 2,
                ymax,
                label,
                ha="center",
                va="bottom",
                fontsize=7,
                color="#4B5563",
            )


def save_figure(fig, output_dir: str | Path, stem: str, png: bool = True) -> dict[str, Path]:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    paths = {
        "pdf": output_path / f"{stem}.pdf",
        "svg": output_path / f"{stem}.svg",
    }
    fig.savefig(paths["pdf"], bbox_inches="tight")
    fig.savefig(paths["svg"], bbox_inches="tight")
    if png:
        paths["png"] = output_path / f"{stem}.png"
        fig.savefig(paths["png"], bbox_inches="tight")
    return paths
