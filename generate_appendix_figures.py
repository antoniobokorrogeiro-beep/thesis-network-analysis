from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from matplotlib.path import Path as MplPath
from matplotlib.patches import PathPatch, Rectangle

from generate_thesis_figures import (
    build_snapshot_graph,
    canonical_window_from_config,
    choose_window,
    clean_label,
    filter_window,
    graph_layout,
    load_results,
)
from src.figure_style import SECTOR_PALETTE, apply_thesis_style, save_figure


LOGGER = logging.getLogger("generate_appendix_figures")
APPENDIX_CONTEXTS = (("2017Q4", "Calm quarter"), ("2020Q1", "Crisis quarter"))
APPENDIX_LAYERS = ("return", "partial")
COMMUNITY_METHOD = "leiden"
SECTOR_GRID_CONTEXTS = (
    ("2017Q4", "return", "Calm return\n2017Q4"),
    ("2020Q1", "return", "Crisis return\n2020Q1"),
    ("2017Q4", "partial", "Calm partial\n2017Q4"),
    ("2020Q1", "partial", "Crisis partial\n2020Q1"),
)


def configure_logging(verbose: bool = False) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    logging.getLogger("matplotlib").setLevel(logging.WARNING)
    logging.getLogger("fontTools").setLevel(logging.WARNING)


def sector_order(node_metrics: pd.DataFrame) -> list[str]:
    observed = [sector for sector in SECTOR_PALETTE if sector in set(node_metrics["gics_sector"].map(clean_label))]
    extras = sorted(
        sector
        for sector in node_metrics["gics_sector"].map(clean_label).dropna().unique()
        if sector and sector not in observed and sector != "Unknown"
    )
    return observed + extras


def context_window(results: dict[str, pd.DataFrame], quarter: str, layer: str, window_size: int) -> tuple[int, pd.Series]:
    window_id = choose_window(results["network_manifest"], quarter, layer=layer, window_size=window_size)
    manifest = results["network_manifest"]
    match = manifest[
        (manifest["layer"] == layer)
        & (manifest["window_size"] == window_size)
        & (manifest["window_id"] == window_id)
    ]
    if match.empty:
        raise ValueError(f"No manifest row for {layer} {quarter} window {window_size} id {window_id}.")
    return window_id, match.iloc[0]


def context_membership(
    node_communities: pd.DataFrame,
    layer: str,
    window_size: int,
    window_id: int,
    method: str = COMMUNITY_METHOD,
) -> pd.Series:
    membership = node_communities[
        (node_communities["layer"] == layer)
        & (node_communities["window_size"] == window_size)
        & (node_communities["window_id"] == window_id)
        & (node_communities["community_method"] == method)
    ].copy()
    if membership.empty:
        return pd.Series(dtype="object")
    return membership.assign(ticker=lambda frame: frame["ticker"].astype(str)).set_index("ticker")["community_id"]


def normalized_spatial_dispersion(nodes: list[str], positions: dict[str, tuple[float, float]]) -> float:
    if len(nodes) < 2:
        return np.nan
    coords = np.asarray([positions[node] for node in nodes if node in positions], dtype=float)
    all_coords = np.asarray(list(positions.values()), dtype=float)
    if len(coords) < 2 or len(all_coords) < 2:
        return np.nan
    sector_centroid = coords.mean(axis=0)
    graph_centroid = all_coords.mean(axis=0)
    sector_dispersion = np.linalg.norm(coords - sector_centroid, axis=1).mean()
    graph_dispersion = np.linalg.norm(all_coords - graph_centroid, axis=1).mean()
    return float(sector_dispersion / graph_dispersion) if graph_dispersion > 0 else np.nan


def sector_fragmentation(nodes: list[str], membership: pd.Series) -> tuple[int, float]:
    if not nodes or membership.empty:
        return 0, np.nan
    labels = membership.reindex(nodes).dropna().astype(str)
    if labels.empty:
        return 0, np.nan
    counts = labels.value_counts()
    return int(len(counts)), float(counts.iloc[0] / counts.sum())


def draw_sector_panel(
    ax,
    graph: nx.Graph,
    positions: dict[str, tuple[float, float]],
    sector: str,
    membership: pd.Series,
) -> dict[str, Any]:
    sector_nodes = [
        node
        for node, attrs in graph.nodes(data=True)
        if clean_label(attrs.get("gics_sector", "")) == sector
    ]
    sector_set = set(sector_nodes)
    color = SECTOR_PALETTE.get(sector, SECTOR_PALETTE["Unknown"])

    nx.draw_networkx_edges(graph, positions, ax=ax, width=0.18, alpha=0.045, edge_color="#64748B")
    incident_edges = [(u, v) for u, v in graph.edges() if u in sector_set or v in sector_set]
    internal_edges = [(u, v) for u, v in incident_edges if u in sector_set and v in sector_set]
    nx.draw_networkx_edges(graph, positions, edgelist=incident_edges, ax=ax, width=0.28, alpha=0.12, edge_color="#475569")
    nx.draw_networkx_edges(graph, positions, edgelist=internal_edges, ax=ax, width=0.75, alpha=0.78, edge_color=color)

    all_nodes = list(graph.nodes())
    nx.draw_networkx_nodes(
        graph,
        positions,
        nodelist=all_nodes,
        ax=ax,
        node_size=5,
        node_color="#94A3B8",
        alpha=0.11,
        linewidths=0,
    )
    degrees = dict(graph.degree())
    highlighted_sizes = [18 + 2.2 * np.sqrt(degrees.get(node, 0)) for node in sector_nodes]
    nx.draw_networkx_nodes(
        graph,
        positions,
        nodelist=sector_nodes,
        ax=ax,
        node_size=highlighted_sizes,
        node_color=color,
        alpha=0.94,
        linewidths=0.25,
        edgecolors="white",
    )

    dispersion = normalized_spatial_dispersion(sector_nodes, positions)
    community_count, dominant_share = sector_fragmentation(sector_nodes, membership)
    title = f"{sector}\nn={len(sector_nodes)} | D={dispersion:.2f} | k={community_count}"
    ax.set_title(title, fontsize=8.2)
    ax.axis("off")
    return {
        "gics_sector": sector,
        "n_nodes": len(sector_nodes),
        "spatial_dispersion": dispersion,
        "community_count": community_count,
        "dominant_community_share": dominant_share,
        "internal_edges": len(internal_edges),
        "incident_edges": len(incident_edges),
    }


def plot_sector_highlight_atlas(
    results: dict[str, pd.DataFrame],
    output_dir: Path,
    data_dir: Path,
    quarter: str,
    context_label: str,
    layer: str,
    window_size: int,
) -> pd.DataFrame:
    window_id, manifest_row = context_window(results, quarter, layer, window_size)
    graph = build_snapshot_graph(
        results["edge_list"],
        results["node_metrics"],
        layer,
        window_id,
        window_size=window_size,
    )
    positions = graph_layout(graph)
    membership = context_membership(results["node_communities"], layer, window_size, window_id)
    sectors = sector_order(results["node_metrics"])

    fig, axes = plt.subplots(4, 3, figsize=(11.0, 13.0))
    axes_flat = axes.ravel()
    rows: list[dict[str, Any]] = []
    for ax, sector in zip(axes_flat, sectors, strict=False):
        row = draw_sector_panel(ax, graph, positions, sector, membership)
        rows.append(
            {
                "target_quarter": quarter,
                "actual_quarter": manifest_row.quarter,
                "context_label": context_label,
                "layer": layer,
                "window_size": window_size,
                "window_id": window_id,
                "end_date": pd.Timestamp(manifest_row.end_date),
                **row,
            }
        )
    for ax in axes_flat[len(sectors) :]:
        ax.axis("off")
    fig.suptitle(
        f"Appendix sector-highlight atlas: {context_label}, {layer.title()} relation ({manifest_row.quarter})",
        y=0.995,
        fontsize=12,
    )
    fig.text(
        0.5,
        0.012,
        "D is layout dispersion normalised by whole-graph dispersion; k is the number of Leiden communities containing sector members.",
        ha="center",
        fontsize=8,
        color="#475569",
    )
    fig.tight_layout(rect=(0, 0.025, 1, 0.98))
    stem = f"appendix_sector_highlight_{quarter}_{layer}"
    save_figure(fig, output_dir, stem)
    plt.close(fig)
    frame = pd.DataFrame(rows)
    frame.to_csv(data_dir / f"{stem}.csv", index=False)
    return frame


def sector_slug(sector: str) -> str:
    slug = "".join(char.lower() if char.isalnum() else "_" for char in sector)
    while "__" in slug:
        slug = slug.replace("__", "_")
    return slug.strip("_")


def format_float(value: float) -> str:
    return "n/a" if pd.isna(value) else f"{value:.2f}"


def draw_sector_context_panel(
    ax,
    graph: nx.Graph,
    positions: dict[str, tuple[float, float]],
    sector: str,
    membership: pd.Series,
    panel_title: str,
) -> dict[str, Any]:
    sector_nodes = [
        node
        for node, attrs in graph.nodes(data=True)
        if clean_label(attrs.get("gics_sector", "")) == sector
    ]
    sector_set = set(sector_nodes)
    color = SECTOR_PALETTE.get(sector, SECTOR_PALETTE["Unknown"])

    nx.draw_networkx_edges(graph, positions, ax=ax, width=0.16, alpha=0.035, edge_color="#64748B")
    incident_edges = [(u, v) for u, v in graph.edges() if u in sector_set or v in sector_set]
    internal_edges = [(u, v) for u, v in incident_edges if u in sector_set and v in sector_set]
    nx.draw_networkx_edges(graph, positions, edgelist=incident_edges, ax=ax, width=0.24, alpha=0.10, edge_color="#475569")
    nx.draw_networkx_edges(graph, positions, edgelist=internal_edges, ax=ax, width=0.70, alpha=0.78, edge_color=color)
    nx.draw_networkx_nodes(
        graph,
        positions,
        nodelist=list(graph.nodes()),
        ax=ax,
        node_size=4.5,
        node_color="#94A3B8",
        alpha=0.10,
        linewidths=0,
    )
    degrees = dict(graph.degree())
    highlighted_sizes = [17 + 2.0 * np.sqrt(degrees.get(node, 0)) for node in sector_nodes]
    nx.draw_networkx_nodes(
        graph,
        positions,
        nodelist=sector_nodes,
        ax=ax,
        node_size=highlighted_sizes,
        node_color=color,
        alpha=0.95,
        linewidths=0.25,
        edgecolors="white",
    )

    dispersion = normalized_spatial_dispersion(sector_nodes, positions)
    community_count, dominant_share = sector_fragmentation(sector_nodes, membership)
    ax.set_title(
        f"{panel_title}\nn={len(sector_nodes)} | k={community_count}",
        fontsize=8.4,
    )
    ax.axis("off")
    return {
        "gics_sector": sector,
        "n_nodes": len(sector_nodes),
        "spatial_dispersion": dispersion,
        "community_count": community_count,
        "dominant_community_share": dominant_share,
        "internal_edges": len(internal_edges),
        "incident_edges": len(incident_edges),
    }


def plot_sector_comparison_grids(
    results: dict[str, pd.DataFrame],
    output_dir: Path,
    data_dir: Path,
    window_size: int,
) -> pd.DataFrame:
    sectors = sector_order(results["node_metrics"])
    context_graphs: dict[tuple[str, str], dict[str, Any]] = {}
    for quarter, layer, panel_title in SECTOR_GRID_CONTEXTS:
        window_id, manifest_row = context_window(results, quarter, layer, window_size)
        graph = build_snapshot_graph(
            results["edge_list"],
            results["node_metrics"],
            layer,
            window_id,
            window_size=window_size,
        )
        context_graphs[(quarter, layer)] = {
            "panel_title": panel_title,
            "window_id": window_id,
            "manifest_row": manifest_row,
            "graph": graph,
            "positions": graph_layout(graph),
            "membership": context_membership(results["node_communities"], layer, window_size, window_id),
        }

    rows: list[dict[str, Any]] = []
    for sector in sectors:
        LOGGER.info("Generating sector comparison grid for %s", sector)
        fig, axes = plt.subplots(2, 2, figsize=(9.2, 8.4))
        for ax, (quarter, layer, _panel_title) in zip(axes.ravel(), SECTOR_GRID_CONTEXTS, strict=True):
            context = context_graphs[(quarter, layer)]
            metrics = draw_sector_context_panel(
                ax,
                context["graph"],
                context["positions"],
                sector,
                context["membership"],
                context["panel_title"],
            )
            manifest_row = context["manifest_row"]
            rows.append(
                {
                    "target_quarter": quarter,
                    "actual_quarter": manifest_row.quarter,
                    "context_label": context["panel_title"].replace("\n", " "),
                    "layer": layer,
                    "window_size": window_size,
                    "window_id": context["window_id"],
                    "end_date": pd.Timestamp(manifest_row.end_date),
                    **metrics,
                }
            )
        fig.suptitle(f"Appendix sector comparison grid: {sector}", y=1.01, fontsize=12)
        fig.text(
            0.5,
            0.012,
            "Top row: return layer; bottom row: partial layer. Left column: 2017Q4 calm; right column: 2020Q1 crisis.",
            ha="center",
            fontsize=8,
            color="#475569",
        )
        fig.tight_layout(rect=(0, 0.03, 1, 0.98))
        stem = f"appendix_sector_grid_{sector_slug(sector)}"
        save_figure(fig, output_dir, stem)
        plt.close(fig)

    frame = pd.DataFrame(rows)
    frame.to_csv(data_dir / "appendix_sector_grid_summary.csv", index=False)
    return frame


def allocate_blocks(labels: list[Any], weights: pd.Series, gap: float = 0.006) -> dict[Any, tuple[float, float]]:
    total = float(weights.sum())
    if total <= 0:
        return {}
    available = 1.0 - gap * max(0, len(labels) - 1)
    cursor = 1.0
    blocks: dict[Any, tuple[float, float]] = {}
    for label in labels:
        height = available * float(weights.get(label, 0.0)) / total
        top = cursor
        bottom = top - height
        blocks[label] = (bottom, top)
        cursor = bottom - gap
    return blocks


def add_ribbon(ax, x0: float, x1: float, y0a: float, y0b: float, y1a: float, y1b: float, color: str) -> None:
    dx = (x1 - x0) * 0.48
    verts = [
        (x0, y0a),
        (x0 + dx, y0a),
        (x1 - dx, y1a),
        (x1, y1a),
        (x1, y1b),
        (x1 - dx, y1b),
        (x0 + dx, y0b),
        (x0, y0b),
        (x0, y0a),
    ]
    codes = [
        MplPath.MOVETO,
        MplPath.CURVE4,
        MplPath.CURVE4,
        MplPath.CURVE4,
        MplPath.LINETO,
        MplPath.CURVE4,
        MplPath.CURVE4,
        MplPath.CURVE4,
        MplPath.CLOSEPOLY,
    ]
    ax.add_patch(PathPatch(MplPath(verts, codes), facecolor=color, edgecolor="none", alpha=0.34))


def short_sector_name(sector: str) -> str:
    return {
        "Communication Services": "Comm. Services",
        "Consumer Discretionary": "Cons. Discr.",
        "Consumer Staples": "Cons. Staples",
        "Information Technology": "Info. Tech",
    }.get(sector, sector)


def community_labels(counts: pd.DataFrame, community_order: list[Any]) -> dict[Any, str]:
    labels: dict[Any, str] = {}
    for idx, community in enumerate(community_order, start=1):
        subset = counts[counts["community_id"] == community]
        dominant = subset.sort_values("n_nodes", ascending=False).iloc[0]["gics_sector"]
        total = int(subset["n_nodes"].sum())
        labels[community] = f"C{idx}: {short_sector_name(str(dominant))} ({total})"
    return labels


def plot_alluvial_panel(ax, counts: pd.DataFrame, title: str) -> pd.DataFrame:
    if counts.empty:
        ax.text(0.5, 0.5, "No community data", ha="center", va="center")
        ax.axis("off")
        return pd.DataFrame()

    sectors = [sector for sector in SECTOR_PALETTE if sector in set(counts["gics_sector"])]
    sectors.extend(sorted(sector for sector in counts["gics_sector"].unique() if sector not in sectors))
    community_sort = (
        counts.groupby("community_id")
        .agg(total=("n_nodes", "sum"), dominant_count=("n_nodes", "max"))
        .sort_values(["total", "dominant_count"], ascending=False)
        .index.tolist()
    )
    labels = community_labels(counts, community_sort)

    sector_totals = counts.groupby("gics_sector")["n_nodes"].sum()
    community_totals = counts.groupby("community_id")["n_nodes"].sum()
    left_blocks = allocate_blocks(sectors, sector_totals)
    right_blocks = allocate_blocks(community_sort, community_totals)

    left_cursor = {sector: left_blocks[sector][1] for sector in sectors}
    right_cursor = {community: right_blocks[community][1] for community in community_sort}
    rows: list[dict[str, Any]] = []
    for sector in sectors:
        sector_rows = counts[counts["gics_sector"] == sector].copy()
        sector_rows["community_rank"] = sector_rows["community_id"].map({community: i for i, community in enumerate(community_sort)})
        sector_rows = sector_rows.sort_values("community_rank")
        for row in sector_rows.itertuples(index=False):
            community = row.community_id
            value = int(row.n_nodes)
            left_height = (left_blocks[sector][1] - left_blocks[sector][0]) * value / sector_totals[sector]
            right_height = (right_blocks[community][1] - right_blocks[community][0]) * value / community_totals[community]
            y0_top = left_cursor[sector]
            y0_bottom = y0_top - left_height
            y1_top = right_cursor[community]
            y1_bottom = y1_top - right_height
            add_ribbon(
                ax,
                0.18,
                0.82,
                y0_bottom,
                y0_top,
                y1_bottom,
                y1_top,
                SECTOR_PALETTE.get(sector, SECTOR_PALETTE["Unknown"]),
            )
            left_cursor[sector] = y0_bottom
            right_cursor[community] = y1_bottom
            rows.append(
                {
                    "gics_sector": sector,
                    "community_id": community,
                    "community_label": labels[community],
                    "n_nodes": value,
                    "sector_total": int(sector_totals[sector]),
                    "community_total": int(community_totals[community]),
                }
            )

    for sector in sectors:
        bottom, top = left_blocks[sector]
        color = SECTOR_PALETTE.get(sector, SECTOR_PALETTE["Unknown"])
        ax.add_patch(Rectangle((0.10, bottom), 0.05, top - bottom, facecolor=color, edgecolor="white", linewidth=0.4))
        ax.text(0.085, (bottom + top) / 2, short_sector_name(sector), ha="right", va="center", fontsize=7)
    for community in community_sort:
        bottom, top = right_blocks[community]
        ax.add_patch(Rectangle((0.85, bottom), 0.05, top - bottom, facecolor="#CBD5E1", edgecolor="white", linewidth=0.4))
        ax.text(0.915, (bottom + top) / 2, labels[community], ha="left", va="center", fontsize=6.5)

    ax.text(0.125, 1.035, "GICS sector", ha="center", va="bottom", fontsize=8, fontweight="bold")
    ax.text(0.875, 1.035, "Leiden community", ha="center", va="bottom", fontsize=8, fontweight="bold")
    ax.set_title(title, fontsize=10)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.05)
    ax.axis("off")
    return pd.DataFrame(rows)


def alluvial_counts(
    node_metrics: pd.DataFrame,
    node_communities: pd.DataFrame,
    layer: str,
    window_size: int,
    window_id: int,
) -> pd.DataFrame:
    attrs = node_metrics[
        (node_metrics["layer"] == layer)
        & (node_metrics["window_size"] == window_size)
        & (node_metrics["window_id"] == window_id)
    ][["ticker", "gics_sector"]].copy()
    communities = node_communities[
        (node_communities["layer"] == layer)
        & (node_communities["window_size"] == window_size)
        & (node_communities["window_id"] == window_id)
        & (node_communities["community_method"] == COMMUNITY_METHOD)
    ][["ticker", "community_id"]].copy()
    merged = attrs.merge(communities, on="ticker", how="inner")
    merged["gics_sector"] = merged["gics_sector"].map(clean_label)
    merged = merged[merged["gics_sector"] != ""]
    return (
        merged.groupby(["gics_sector", "community_id"], dropna=False)
        .size()
        .reset_index(name="n_nodes")
        .sort_values(["gics_sector", "community_id"])
    )


def plot_sector_community_alluvial(
    results: dict[str, pd.DataFrame],
    output_dir: Path,
    data_dir: Path,
    quarter: str,
    context_label: str,
    window_size: int,
) -> pd.DataFrame:
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 7.4))
    all_rows: list[pd.DataFrame] = []
    for ax, layer in zip(axes, APPENDIX_LAYERS, strict=True):
        window_id, manifest_row = context_window(results, quarter, layer, window_size)
        counts = alluvial_counts(results["node_metrics"], results["node_communities"], layer, window_size, window_id)
        panel_rows = plot_alluvial_panel(ax, counts, f"{layer.title()} relation ({manifest_row.quarter})")
        if not panel_rows.empty:
            panel_rows.insert(0, "target_quarter", quarter)
            panel_rows.insert(1, "actual_quarter", manifest_row.quarter)
            panel_rows.insert(2, "context_label", context_label)
            panel_rows.insert(3, "layer", layer)
            panel_rows.insert(4, "window_size", window_size)
            panel_rows.insert(5, "window_id", window_id)
            panel_rows.insert(6, "end_date", pd.Timestamp(manifest_row.end_date))
            all_rows.append(panel_rows)
    fig.suptitle(
        f"Appendix sector-to-community alluvial map: {context_label} ({quarter})",
        y=0.995,
        fontsize=12,
    )
    fig.text(
        0.5,
        0.015,
        "Ribbons count firms flowing from GICS sectors to Leiden communities; sector-coloured splitting indicates fragmentation.",
        ha="center",
        fontsize=8,
        color="#475569",
    )
    fig.tight_layout(rect=(0, 0.035, 1, 0.96))
    stem = f"appendix_sector_community_alluvial_{quarter}"
    save_figure(fig, output_dir, stem)
    plt.close(fig)
    frame = pd.concat(all_rows, ignore_index=True) if all_rows else pd.DataFrame()
    frame.to_csv(data_dir / f"{stem}.csv", index=False)
    return frame


def run(root: Path, output_dir: Path) -> None:
    apply_thesis_style()
    output_dir.mkdir(parents=True, exist_ok=True)
    data_dir = output_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    results = load_results(root)
    window_size = canonical_window_from_config(root)
    canonical_results = {name: filter_window(frame, window_size) for name, frame in results.items()}

    atlas_rows: list[pd.DataFrame] = []
    alluvial_rows: list[pd.DataFrame] = []
    for quarter, label in APPENDIX_CONTEXTS:
        for layer in APPENDIX_LAYERS:
            LOGGER.info("Generating sector-highlight atlas for %s %s", quarter, layer)
            atlas_rows.append(
                plot_sector_highlight_atlas(canonical_results, output_dir, data_dir, quarter, label, layer, window_size)
            )
        LOGGER.info("Generating sector-community alluvial for %s", quarter)
        alluvial_rows.append(
            plot_sector_community_alluvial(canonical_results, output_dir, data_dir, quarter, label, window_size)
        )

    pd.concat(atlas_rows, ignore_index=True).to_csv(data_dir / "appendix_sector_highlight_summary.csv", index=False)
    pd.concat(alluvial_rows, ignore_index=True).to_csv(data_dir / "appendix_sector_community_alluvial_summary.csv", index=False)
    LOGGER.info("Generating per-sector appendix comparison grids")
    plot_sector_comparison_grids(canonical_results, output_dir, data_dir, window_size)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate appendix figures for sector dispersion and community maps.")
    parser.add_argument("--root", default=".", help="Project root containing data/processed.")
    parser.add_argument("--output-dir", default="outputs/figures", help="Figure output directory.")
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure_logging(args.verbose)
    root = Path(args.root).resolve()
    output_dir = (root / args.output_dir).resolve() if not Path(args.output_dir).is_absolute() else Path(args.output_dir)
    run(root, output_dir)


if __name__ == "__main__":
    main()
