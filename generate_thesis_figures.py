from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.stats import kruskal
from sklearn.metrics import adjusted_mutual_info_score

from src.figure_style import (
    LAYER_COLORS,
    METHOD_COLORS,
    SECTOR_PALETTE,
    apply_thesis_style,
    save_figure,
    shade_crises,
)
from temporal_sp500_tmfg import (
    correlation_to_similarity,
    detect_communities,
    prepare_measure_matrix,
)


LOGGER = logging.getLogger("generate_thesis_figures")
CANONICAL_WINDOW = 126
STRUCTURAL_METRICS = [
    ("degree", "Degree"),
    ("betweenness_centrality", "Betweenness"),
    ("closeness_centrality", "Closeness"),
    ("eigenvector_centrality", "Eigenvector"),
    ("clustering", "Clustering"),
    ("core_periphery_score", "Core/periphery"),
]
LEVERAGE_SCOPE_SECTORS = ("Financials", "Industrials", "Information Technology")
LEVERAGE_BANDS = ("Low", "Medium", "High")


def configure_logging(verbose: bool = False) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    logging.getLogger("matplotlib").setLevel(logging.WARNING)
    logging.getLogger("fontTools").setLevel(logging.WARNING)


def read_csv_safe(path: Path, parse_dates: list[str] | None = None) -> pd.DataFrame:
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()
    try:
        return pd.read_csv(path, parse_dates=parse_dates)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def load_results(root: Path) -> dict[str, pd.DataFrame]:
    processed = root / "data" / "processed"
    return {
        "edge_list": read_csv_safe(processed / "networks" / "edge_list_temporal.csv"),
        "network_manifest": read_csv_safe(
            processed / "networks" / "network_manifest.csv",
            parse_dates=["start_date", "end_date"],
        ),
        "node_metrics": read_csv_safe(
            processed / "network_metrics" / "node_metrics_temporal.csv",
            parse_dates=["start_date", "end_date"],
        ),
        "graph_metrics": read_csv_safe(
            processed / "network_metrics" / "graph_metrics_temporal.csv",
            parse_dates=["start_date", "end_date"],
        ),
        "industry_distribution": read_csv_safe(
            processed / "network_metrics" / "industry_metric_distribution.csv",
            parse_dates=["end_date"],
        ),
        "attribute_links": read_csv_safe(
            processed / "network_metrics" / "attribute_topology_links.csv",
            parse_dates=["end_date"],
        ),
        "network_stability": read_csv_safe(
            processed / "network_metrics" / "network_temporal_stability.csv",
            parse_dates=["previous_end_date", "current_end_date"],
        ),
        "node_communities": read_csv_safe(
            processed / "community_metrics" / "node_communities_temporal.csv",
            parse_dates=["start_date", "end_date"],
        ),
        "graph_community": read_csv_safe(
            processed / "community_metrics" / "graph_community_metrics.csv",
            parse_dates=["start_date", "end_date"],
        ),
        "community_stability": read_csv_safe(
            processed / "community_metrics" / "community_temporal_stability.csv",
            parse_dates=["previous_end_date", "current_end_date"],
        ),
        "community_gics_alignment": read_csv_safe(
            processed / "alignment_metrics" / "community_gics_alignment.csv",
            parse_dates=["start_date", "end_date"],
        ),
        "community_industry_composition": read_csv_safe(
            processed / "alignment_metrics" / "community_industry_composition.csv",
            parse_dates=["start_date", "end_date"],
        ),
    }


def canonical_window_from_config(root: Path) -> int:
    config = load_pipeline_config(root)
    return int(config.get("network", {}).get("canonical_window", CANONICAL_WINDOW))


def filter_window(frame: pd.DataFrame, window_size: int) -> pd.DataFrame:
    if frame.empty or "window_size" not in frame.columns:
        return frame.copy()
    return frame[frame["window_size"] == window_size].copy()


def clean_label(value: Any) -> str:
    if pd.isna(value):
        return ""
    return str(value).strip()


def ami_by_window(
    node_communities: pd.DataFrame,
    node_metrics: pd.DataFrame,
    layer: str = "return",
    method: str = "leiden",
    label_column: str = "gics_sector",
) -> pd.DataFrame:
    membership = node_communities[
        (node_communities["layer"] == layer) & (node_communities["community_method"] == method)
    ].copy()
    attrs = node_metrics[["layer", "window_size", "window_id", "ticker", label_column]].copy()
    merged = membership.merge(attrs, on=["layer", "window_size", "window_id", "ticker"], how="left")
    rows: list[dict[str, Any]] = []
    for keys, group in merged.groupby(["window_size", "window_id", "quarter", "end_date"], dropna=False):
        window_size, window_id, quarter, end_date = keys
        valid = group[group[label_column].map(clean_label) != ""].copy()
        if valid.empty:
            score = np.nan
        else:
            score = adjusted_mutual_info_score(valid[label_column].astype(str), valid["community_id"].astype(str))
        rows.append(
            {
                "layer": layer,
                "window_size": int(window_size),
                "window_id": int(window_id),
                "quarter": quarter,
                "end_date": pd.Timestamp(end_date),
                "community_gics_ami": score,
                "n_labelled": len(valid),
            }
        )
    return pd.DataFrame(rows).sort_values("end_date")


def partition_stability_ami(
    node_communities: pd.DataFrame,
    layer: str = "return",
    method: str = "leiden",
) -> pd.DataFrame:
    membership = node_communities[
        (node_communities["layer"] == layer) & (node_communities["community_method"] == method)
    ].copy()
    rows: list[dict[str, Any]] = []
    for window_size, size_group in membership.groupby("window_size", dropna=False):
        windows = sorted(size_group["window_id"].unique())
        date_by_window = size_group.drop_duplicates("window_id").set_index("window_id")["end_date"].to_dict()
        quarter_by_window = size_group.drop_duplicates("window_id").set_index("window_id")["quarter"].to_dict()
        labels = {
            window_id: size_group[size_group["window_id"] == window_id].set_index("ticker")["community_id"].astype(str)
            for window_id in windows
        }
        for previous_id, current_id in zip(windows[:-1], windows[1:], strict=False):
            joined = pd.concat(
                [labels[previous_id].rename("previous"), labels[current_id].rename("current")],
                axis=1,
                join="inner",
            ).dropna()
            score = (
                adjusted_mutual_info_score(joined["previous"], joined["current"])
                if len(joined) >= 2
                else np.nan
            )
            rows.append(
                {
                    "layer": layer,
                    "window_size": int(window_size),
                    "window_id": int(current_id),
                    "quarter": quarter_by_window.get(current_id),
                    "end_date": pd.Timestamp(date_by_window.get(current_id)),
                    "partition_stability_ami": score,
                    "n_common_nodes": len(joined),
                }
            )
    return pd.DataFrame(rows).sort_values("end_date")


def plot_ami_horizon(results: dict[str, pd.DataFrame], output_dir: Path, data_dir: Path) -> None:
    layers = [layer for layer in ("return", "partial") if layer in set(results["node_communities"]["layer"])]
    scores = pd.concat(
        [
            ami_by_window(results["node_communities"], results["node_metrics"], layer=layer, method="leiden")
            for layer in layers
        ],
        ignore_index=True,
    )
    scores.to_csv(data_dir / "fig01_ami_horizon_through_time.csv", index=False)
    if scores.empty:
        return

    window_sizes = sorted(scores["window_size"].dropna().astype(int).unique())
    ymax = pd.to_numeric(scores["community_gics_ami"], errors="coerce").max()
    ymax = 0.1 if pd.isna(ymax) else max(0.1, float(ymax) * 1.08)
    fig, axes = plt.subplots(len(window_sizes), 1, figsize=(7.4, 2.45 * len(window_sizes)), sharex=True, sharey=True)
    axes = np.atleast_1d(axes)
    for ax, window_size in zip(axes, window_sizes, strict=False):
        subset = scores[scores["window_size"] == window_size].copy()
        shade_crises(ax)
        for layer, layer_group in subset.groupby("layer"):
            layer_group = layer_group.sort_values("end_date")
            ax.plot(
                layer_group["end_date"],
                layer_group["community_gics_ami"],
                color=LAYER_COLORS.get(layer, "#4B5563"),
                linewidth=1.8,
                label=layer.title(),
            )
        ax.set_title(f"{window_size}-day window")
        ax.set_ylabel("AMI")
        ax.grid(True, alpha=0.32)
    for ax in axes:
        ax.set_ylim(0, ymax)
    axes[-1].set_xlabel("Quarter end")
    axes[-1].tick_params(axis="x", rotation=35)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=max(1, len(labels)), frameon=False, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle("Community-GICS AMI by relation and rolling horizon", y=1.01, fontsize=11)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    save_figure(fig, output_dir, "fig01_ami_horizon_through_time")
    plt.close(fig)


def load_pipeline_config(root: Path) -> dict[str, Any]:
    config_path = root / "configs" / "tmfg_pipeline.json"
    if not config_path.exists():
        raise FileNotFoundError(f"Missing pipeline config: {config_path}")
    with config_path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def prepare_return_matrix_for_baseline(root: Path, config: dict[str, Any]) -> pd.DataFrame:
    raw = config.get("raw", {})
    network = config.get("network", {})
    input_file = root / raw.get("return_input_file", "data/raw/all_price_chunks_and_rescue.csv")
    matrix, _report = prepare_measure_matrix(
        measure="return",
        input_file=input_file,
        input_dir=None,
        pattern="*.parquet",
        value_column=None,
        transform=network.get("return_transform", "none"),
        max_ticker_missing_fraction=float(network.get("max_ticker_missing_fraction", 0.2)),
        max_date_missing_fraction=float(network.get("max_date_missing_fraction", 0.2)),
        imputation_method=network.get("imputation_method", "ffill_then_ticker_median"),
        ffill_limit=int(network.get("ffill_limit", 5)),
        min_variance=float(network.get("min_variance", 1e-12)),
    )
    return matrix


def build_mst_from_window(
    window_values: pd.DataFrame,
    min_window_observations: int,
    min_variance: float,
) -> nx.Graph:
    observations = window_values.notna().sum(axis=0)
    variance = window_values.var(axis=0, skipna=True)
    keep = observations[observations >= min_window_observations].index.intersection(
        variance[variance > min_variance].index
    )
    window = window_values.loc[:, keep]
    if window.shape[1] < 4:
        raise ValueError("Fewer than four tickers have enough variation in this window.")

    corr = window.corr(method="pearson").replace([np.inf, -np.inf], np.nan).fillna(0.0).clip(-1.0, 1.0)
    np.fill_diagonal(corr.values, 1.0)
    similarity = correlation_to_similarity(corr)

    nodes = list(map(str, corr.columns))
    similarity_np = similarity.to_numpy(dtype=float)
    corr_np = corr.to_numpy(dtype=float)
    cost = 2.0 - similarity_np
    np.fill_diagonal(cost, 0.0)
    tree = minimum_spanning_tree(cost).tocoo()

    graph = nx.Graph()
    graph.add_nodes_from(nodes)
    for source_idx, target_idx in zip(tree.row, tree.col, strict=False):
        if source_idx == target_idx:
            continue
        source = nodes[int(source_idx)]
        target = nodes[int(target_idx)]
        sim = float(similarity_np[int(source_idx), int(target_idx)])
        graph.add_edge(
            source,
            target,
            similarity=sim,
            weight=sim,
            correlation=float(corr_np[int(source_idx), int(target_idx)]),
        )
    return graph


def community_gics_ami_for_graph(
    graph: nx.Graph,
    sector_by_ticker: pd.Series,
    method: str = "leiden",
    seed: int = 42,
) -> tuple[float, str, int]:
    try:
        mapping = detect_communities(graph, method=method, seed=seed, weight="similarity")
        used_method = method
    except Exception:
        mapping = detect_communities(graph, method="louvain", seed=seed, weight="similarity")
        used_method = "louvain"

    common = [
        ticker
        for ticker in sorted(set(mapping) & set(sector_by_ticker.index.astype(str)))
        if clean_label(sector_by_ticker.get(ticker, "")) != ""
    ]
    if len(common) < 2:
        return np.nan, used_method, len(common)
    score = adjusted_mutual_info_score(
        [clean_label(sector_by_ticker.get(ticker, "")) for ticker in common],
        [str(mapping[ticker]) for ticker in common],
    )
    return float(score), used_method, len(common)


def filter_comparison_scores(root: Path, results: dict[str, pd.DataFrame]) -> pd.DataFrame:
    tmfg = ami_by_window(results["node_communities"], results["node_metrics"], layer="return", method="leiden")
    manifest = results["network_manifest"][results["network_manifest"]["layer"] == "return"][
        ["window_size", "window_id", "n_nodes", "n_edges"]
    ]
    tmfg = tmfg.merge(manifest, on=["window_size", "window_id"], how="left")
    tmfg["filter"] = "TMFG"
    tmfg["community_method"] = "leiden"

    config = load_pipeline_config(root)
    matrix = prepare_return_matrix_for_baseline(root, config)
    network = config.get("network", {})
    min_window_observations = int(network.get("min_window_observations", 60))
    min_variance = float(network.get("min_variance", 1e-12))

    rows: list[dict[str, Any]] = []
    return_manifest = results["network_manifest"][results["network_manifest"]["layer"] == "return"].sort_values("end_date")
    for row in return_manifest.itertuples(index=False):
        window_values = matrix.loc[pd.Timestamp(row.start_date) : pd.Timestamp(row.end_date)]
        try:
            graph = build_mst_from_window(
                window_values,
                min_window_observations=min_window_observations,
                min_variance=min_variance,
            )
            sectors = (
                results["node_metrics"][
                    (results["node_metrics"]["layer"] == "return")
                    & (results["node_metrics"]["window_size"] == int(row.window_size))
                    & (results["node_metrics"]["window_id"] == int(row.window_id))
                ]
                .assign(ticker=lambda frame: frame["ticker"].astype(str))
                .set_index("ticker")["gics_sector"]
                .map(clean_label)
            )
            score, method, n_labelled = community_gics_ami_for_graph(graph, sectors)
            rows.append(
                {
                    "window_size": int(row.window_size),
                    "window_id": int(row.window_id),
                    "quarter": row.quarter,
                    "end_date": pd.Timestamp(row.end_date),
                    "community_gics_ami": score,
                    "n_labelled": n_labelled,
                    "n_nodes": graph.number_of_nodes(),
                    "n_edges": graph.number_of_edges(),
                    "filter": "MST",
                    "community_method": method,
                }
            )
        except Exception as exc:
            LOGGER.warning("MST filter comparison skipped for %s: %s", row.quarter, exc)

    mst = pd.DataFrame(rows)
    columns = [
        "filter",
        "community_method",
        "window_size",
        "window_id",
        "quarter",
        "end_date",
        "community_gics_ami",
        "n_labelled",
        "n_nodes",
        "n_edges",
    ]
    combined = pd.concat([tmfg[columns], mst[columns]], ignore_index=True)
    return combined.sort_values(["filter", "end_date"])


def plot_filter_comparison(root: Path, results: dict[str, pd.DataFrame], output_dir: Path, data_dir: Path) -> None:
    scores = filter_comparison_scores(root, results)
    scores.to_csv(data_dir / "fig00_filter_comparison_tmfg_mst.csv", index=False)

    fig, ax = plt.subplots(figsize=(7.0, 3.7))
    shade_crises(ax)
    colors = {"TMFG": "#243B53", "MST": "#7B8794"}
    for filter_name, group in scores.groupby("filter"):
        group = group.sort_values("end_date")
        ax.plot(
            group["end_date"],
            group["community_gics_ami"],
            color=colors.get(filter_name, "#4B5563"),
            linewidth=2.0 if filter_name == "TMFG" else 1.7,
            linestyle="-" if filter_name == "TMFG" else "--",
            label=filter_name,
        )
    ax.set_title("Filter comparison: industry signal retained by TMFG versus MST")
    ax.set_ylabel("Community vs GICS sector AMI")
    ax.set_xlabel("Quarter end")
    ax.set_ylim(bottom=0)
    ax.grid(True, alpha=0.32)
    ax.legend(loc="best")
    plt.xticks(rotation=35, ha="right")
    fig.tight_layout()
    save_figure(fig, output_dir, "fig00_filter_comparison_tmfg_mst")
    plt.close(fig)


def sector_order(industry_distribution: pd.DataFrame, metric: str = "strength_mean") -> list[str]:
    if industry_distribution.empty or metric not in industry_distribution.columns:
        return list(SECTOR_PALETTE.keys())
    order = (
        industry_distribution[industry_distribution["layer"] == "return"]
        .groupby("gics_sector")[metric]
        .median()
        .sort_values(ascending=False)
        .index.tolist()
    )
    return [sector for sector in order if clean_label(sector)]


def plot_sector_metric_distributions(results: dict[str, pd.DataFrame], output_dir: Path, data_dir: Path) -> None:
    data = results["industry_distribution"].copy()
    data = data[data["layer"] == "return"].copy()
    metrics = [
        ("degree_mean", "Mean degree"),
        ("strength_mean", "Mean strength"),
        ("betweenness_centrality_mean", "Mean betweenness"),
        ("clustering_mean", "Mean clustering"),
    ]
    metrics = [(col, title) for col, title in metrics if col in data.columns]
    data.to_csv(data_dir / "fig02_sector_metric_distributions.csv", index=False)
    order = sector_order(data)
    palette = {sector: SECTOR_PALETTE.get(sector, SECTOR_PALETTE["Unknown"]) for sector in order}

    fig, axes = plt.subplots(2, 2, figsize=(8.0, 7.1), sharey=True)
    axes_flat = axes.ravel()
    for ax, (column, title) in zip(axes_flat, metrics, strict=False):
        sns.violinplot(
            data=data,
            y="gics_sector",
            x=column,
            hue="gics_sector",
            order=order,
            palette=palette,
            inner="quartile",
            linewidth=0.8,
            cut=0,
            legend=False,
            ax=ax,
        )
        ax.set_title(title)
        ax.set_xlabel("")
        ax.set_ylabel("")
        ax.grid(axis="x", alpha=0.25)
    for ax in axes_flat[len(metrics) :]:
        ax.axis("off")
    fig.suptitle("Sector structural fingerprints across quarterly return TMFGs", y=1.01, fontsize=11)
    fig.tight_layout()
    save_figure(fig, output_dir, "fig02_sector_metric_distributions")
    plt.close(fig)


def assign_leverage_bands(frame: pd.DataFrame) -> pd.DataFrame:
    banded = frame.copy()
    banded["leverage"] = pd.to_numeric(banded.get("leverage"), errors="coerce")
    banded["leverage_band"] = pd.Series(pd.NA, index=banded.index, dtype="object")
    valid = banded["leverage"].replace([np.inf, -np.inf], np.nan).dropna()
    if len(valid) < 3 or valid.nunique() < 3:
        return banded
    try:
        ranks = valid.rank(method="first")
        bands = pd.qcut(ranks, q=3, labels=list(LEVERAGE_BANDS))
    except ValueError:
        return banded
    banded.loc[valid.index, "leverage_band"] = bands.astype(str)
    return banded


def kruskal_effect(values: pd.Series, bands: pd.Series) -> tuple[float, float, float, dict[str, int]]:
    frame = pd.DataFrame(
        {
            "value": pd.to_numeric(values, errors="coerce"),
            "band": bands.astype("object"),
        }
    ).replace([np.inf, -np.inf], np.nan)
    frame = frame[frame["band"].isin(LEVERAGE_BANDS)].dropna()
    counts = {band: int((frame["band"] == band).sum()) for band in LEVERAGE_BANDS}
    groups = [frame.loc[frame["band"] == band, "value"] for band in LEVERAGE_BANDS if counts[band] > 0]
    n_obs = int(sum(len(group) for group in groups))
    if len(groups) < 2 or n_obs <= len(groups) or frame["value"].nunique() <= 1:
        return np.nan, np.nan, np.nan, counts
    try:
        statistic, p_value = kruskal(*groups, nan_policy="omit")
    except ValueError:
        return np.nan, np.nan, np.nan, counts
    denominator = n_obs - len(groups)
    effect = (float(statistic) - len(groups) + 1.0) / denominator if denominator > 0 else np.nan
    if np.isfinite(effect):
        effect = float(np.clip(effect, 0.0, 1.0))
    return float(statistic), float(p_value), effect, counts


def leverage_band_test_rows(node_metrics: pd.DataFrame) -> pd.DataFrame:
    if node_metrics.empty or "leverage" not in node_metrics.columns:
        return pd.DataFrame()
    metrics = [(column, label) for column, label in STRUCTURAL_METRICS if column in node_metrics.columns]
    if not metrics:
        return pd.DataFrame()

    rows: list[dict[str, Any]] = []
    group_columns = ["layer", "window_size", "window_id", "quarter", "end_date"]
    for keys, group in node_metrics.groupby(group_columns, dropna=False):
        layer, window_size, window_id, quarter, end_date = keys
        scopes = [("All sectors", group)]
        for sector in LEVERAGE_SCOPE_SECTORS:
            scopes.append((sector, group[group["gics_sector"].map(clean_label) == sector]))
        for scope, scope_frame in scopes:
            if scope_frame.empty:
                continue
            banded = assign_leverage_bands(scope_frame)
            for metric, metric_label in metrics:
                statistic, p_value, effect, counts = kruskal_effect(banded[metric], banded["leverage_band"])
                rows.append(
                    {
                        "layer": layer,
                        "window_size": int(window_size),
                        "window_id": int(window_id),
                        "quarter": quarter,
                        "end_date": pd.Timestamp(end_date),
                        "scope": scope,
                        "financials_caveat": scope == "Financials",
                        "metric": metric,
                        "metric_label": metric_label,
                        "kruskal_h": statistic,
                        "p_value": p_value,
                        "effect_size": effect,
                        "n_observations": int(sum(counts.values())),
                        "n_low": counts["Low"],
                        "n_medium": counts["Medium"],
                        "n_high": counts["High"],
                    }
                )
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values(["scope", "metric", "layer", "end_date"])


def plot_leverage_band_separation(results: dict[str, pd.DataFrame], output_dir: Path, data_dir: Path) -> None:
    scores = leverage_band_test_rows(results["node_metrics"])
    scores.to_csv(data_dir / "fig03_leverage_band_separation.csv", index=False)
    if scores.empty:
        return

    pooled = (
        scores.groupby(["layer", "window_size", "window_id", "quarter", "end_date", "scope"], dropna=False)[
            "effect_size"
        ]
        .mean()
        .reset_index()
    )
    scopes = ["All sectors", *LEVERAGE_SCOPE_SECTORS]
    fig, axes = plt.subplots(2, 2, figsize=(10.0, 6.6), sharex=True, sharey=True)
    for ax, scope in zip(axes.ravel(), scopes, strict=False):
        subset = pooled[pooled["scope"] == scope].copy()
        shade_crises(ax)
        for layer, layer_group in subset.groupby("layer"):
            layer_group = layer_group.sort_values("end_date")
            ax.plot(
                layer_group["end_date"],
                layer_group["effect_size"],
                color=LAYER_COLORS.get(layer, "#4B5563"),
                linewidth=1.8,
                label=layer.title(),
            )
        title = scope
        if scope == "Financials":
            title = "Financials (definitionally high leverage)"
        ax.set_title(title)
        ax.set_ylim(bottom=0)
        ax.grid(True, alpha=0.28)
        ax.tick_params(axis="x", rotation=35)
    axes[0, 0].set_ylabel("Mean epsilon-squared")
    axes[1, 0].set_ylabel("Mean epsilon-squared")
    axes[1, 0].set_xlabel("Quarter end")
    axes[1, 1].set_xlabel("Quarter end")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle("Leverage-band structural separation through time", y=1.01, fontsize=11)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    save_figure(fig, output_dir, "fig03_leverage_band_separation")
    plt.close(fig)


def representative_quarter(node_metrics: pd.DataFrame, preferred: str = "2020Q1") -> str | None:
    quarters = sorted(q for q in node_metrics.get("quarter", pd.Series(dtype=str)).dropna().astype(str).unique())
    if not quarters:
        return None
    if preferred in quarters:
        return preferred
    return quarters[len(quarters) // 2]


def plot_leverage_metric_bands(results: dict[str, pd.DataFrame], output_dir: Path, data_dir: Path) -> None:
    node_metrics = results["node_metrics"].copy()
    metrics = [
        (column, label)
        for column, label in STRUCTURAL_METRICS
        if column in node_metrics.columns and column != "core_periphery_score"
    ]
    if not metrics:
        return

    rows: list[dict[str, Any]] = []
    group_columns = ["layer", "window_size", "window_id", "quarter", "end_date"]
    for keys, group in node_metrics.groupby(group_columns, dropna=False):
        layer, window_size, window_id, quarter, end_date = keys
        banded = assign_leverage_bands(group)
        for metric, metric_label in metrics:
            values = banded[["ticker", "leverage_band", metric]].copy()
            values[metric] = pd.to_numeric(values[metric], errors="coerce")
            values = values[values["leverage_band"].isin(LEVERAGE_BANDS)].dropna(subset=[metric])
            if values.empty:
                continue
            for band in LEVERAGE_BANDS:
                band_values = values[values["leverage_band"] == band][metric]
                if band_values.empty:
                    continue
                rows.append(
                    {
                        "layer": layer,
                        "window_size": int(window_size),
                        "window_id": int(window_id),
                        "quarter": quarter,
                        "end_date": pd.Timestamp(end_date),
                        "leverage_band": band,
                        "metric": metric,
                        "metric_label": metric_label,
                        "quarter_band_mean": float(band_values.mean()),
                        "quarter_band_median": float(band_values.median()),
                        "n_firms": int(len(band_values)),
                    }
                )

    plot_data = pd.DataFrame(rows)
    plot_data.to_csv(data_dir / "fig03_leverage_metric_bands_time_averaged.csv", index=False)
    if plot_data.empty:
        return
    summary = (
        plot_data.groupby(["layer", "metric", "metric_label", "leverage_band"], dropna=False)
        .agg(
            mean_quarter_band_mean=("quarter_band_mean", "mean"),
            median_quarter_band_mean=("quarter_band_mean", "median"),
            q25_quarter_band_mean=("quarter_band_mean", lambda values: values.quantile(0.25)),
            q75_quarter_band_mean=("quarter_band_mean", lambda values: values.quantile(0.75)),
            n_quarters=("quarter", "nunique"),
            mean_n_firms=("n_firms", "mean"),
        )
        .reset_index()
    )
    summary.to_csv(data_dir / "fig03_leverage_metric_bands_time_averaged_summary.csv", index=False)

    layers = [layer for layer in ("return", "partial") if layer in set(plot_data["layer"])]
    fig, axes = plt.subplots(len(layers), len(metrics), figsize=(12.8, 3.2 * len(layers)), squeeze=False)
    for row_idx, layer in enumerate(layers):
        for col_idx, (metric, metric_label) in enumerate(metrics):
            ax = axes[row_idx, col_idx]
            subset = plot_data[(plot_data["layer"] == layer) & (plot_data["metric"] == metric)]
            sns.boxplot(
                data=subset,
                x="leverage_band",
                y="quarter_band_mean",
                order=list(LEVERAGE_BANDS),
                color=LAYER_COLORS.get(layer, "#4B5563"),
                width=0.65,
                linewidth=0.8,
                fliersize=1.0,
                ax=ax,
            )
            ax.set_title(metric_label)
            ax.set_xlabel("")
            ax.set_ylabel(layer.title() if col_idx == 0 else "")
            ax.grid(axis="y", alpha=0.25)
    fig.suptitle("Time-averaged structural metrics by leverage band (2004-2024)", y=1.02, fontsize=11)
    fig.tight_layout()
    save_figure(fig, output_dir, "fig03_leverage_metric_bands_time_averaged")
    plt.close(fig)


def choose_window(manifest: pd.DataFrame, quarter: str, layer: str = "return", window_size: int | None = None) -> int:
    subset = manifest[(manifest["layer"] == layer) & (manifest["quarter"] == quarter)]
    if window_size is not None and "window_size" in subset.columns:
        subset = subset[subset["window_size"] == window_size]
    if not subset.empty:
        return int(subset["window_id"].iloc[0])
    available = manifest[manifest["layer"] == layer].copy()
    if window_size is not None and "window_size" in available.columns:
        available = available[available["window_size"] == window_size]
    available["end_date"] = pd.to_datetime(available["end_date"])
    target = pd.Period(quarter, freq="Q").to_timestamp(how="end")
    idx = (available["end_date"] - target).abs().idxmin()
    return int(available.loc[idx, "window_id"])


def build_snapshot_graph(
    edge_list: pd.DataFrame,
    node_metrics: pd.DataFrame,
    layer: str,
    window_id: int,
    window_size: int | None = None,
) -> nx.Graph:
    edges = edge_list[(edge_list["layer"] == layer) & (edge_list["window_id"] == window_id)]
    attrs = node_metrics[(node_metrics["layer"] == layer) & (node_metrics["window_id"] == window_id)]
    if window_size is not None:
        edges = edges[edges["window_size"] == window_size]
        attrs = attrs[attrs["window_size"] == window_size]
    graph = nx.Graph()
    for row in attrs.to_dict(orient="records"):
        graph.add_node(str(row["ticker"]), **row)
    for row in edges.itertuples(index=False):
        graph.add_edge(str(row.source), str(row.target), weight=float(row.similarity), correlation=float(row.correlation))
    return graph


def graph_layout(graph: nx.Graph, seed: int = 42) -> dict[str, tuple[float, float]]:
    try:
        import igraph as ig

        nodes = list(graph.nodes())
        index = {node: idx for idx, node in enumerate(nodes)}
        edges = [(index[u], index[v]) for u, v in graph.edges()]
        weights = [float(graph[u][v].get("weight", 1.0)) for u, v in graph.edges()]
        ig_graph = ig.Graph(n=len(nodes), edges=edges, directed=False)
        layout = ig_graph.layout_fruchterman_reingold(weights=weights, niter=700)
        coords = np.asarray(layout.coords, dtype=float)
        coords = (coords - coords.mean(axis=0)) / np.maximum(coords.std(axis=0), 1e-9)
        return {node: tuple(coords[index[node]]) for node in nodes}
    except Exception:
        return nx.spring_layout(graph, weight="weight", seed=seed, iterations=250)


def draw_snapshot(ax, graph: nx.Graph, title: str) -> None:
    if graph.number_of_nodes() == 0:
        ax.text(0.5, 0.5, "No network", ha="center", va="center", color="#6B7280")
        ax.set_title(title)
        ax.axis("off")
        return
    pos = graph_layout(graph)
    sectors = [clean_label(graph.nodes[node].get("gics_sector", "")) or "Unknown" for node in graph.nodes()]
    node_colors = [SECTOR_PALETTE.get(sector, SECTOR_PALETTE["Unknown"]) for sector in sectors]
    degrees = dict(graph.degree())
    node_sizes = [7 + 2.2 * np.sqrt(degrees.get(node, 0)) for node in graph.nodes()]
    edge_widths = [0.18 + 0.8 * float(graph[u][v].get("weight", 0.0)) for u, v in graph.edges()]

    nx.draw_networkx_edges(graph, pos, ax=ax, width=edge_widths, alpha=0.16, edge_color="#4B5563")
    nx.draw_networkx_nodes(
        graph,
        pos,
        ax=ax,
        node_size=node_sizes,
        node_color=node_colors,
        linewidths=0.15,
        edgecolors="white",
        alpha=0.92,
    )
    ax.set_title(title)
    ax.axis("off")


def plot_network_snapshots(results: dict[str, pd.DataFrame], output_dir: Path, data_dir: Path) -> None:
    targets = [
        ("Pre-2008 calm", "2006Q4"),
        ("Global financial crisis", "2008Q4"),
        ("2017Q4 calm", "2017Q4"),
        ("COVID crisis", "2020Q1"),
    ]
    layers = [layer for layer in ("return", "partial") if layer in set(results["network_manifest"]["layer"])]
    window_sizes = sorted(results["network_manifest"]["window_size"].dropna().astype(int).unique())
    window_size = int(window_sizes[0]) if window_sizes else None
    records: list[dict[str, Any]] = []
    fig, axes = plt.subplots(len(targets), len(layers), figsize=(10.8, 13.2), squeeze=False)
    for row_idx, (label, target_quarter) in enumerate(targets):
        for col_idx, layer in enumerate(layers):
            window_id = choose_window(results["network_manifest"], target_quarter, layer=layer, window_size=window_size)
            manifest_row = results["network_manifest"][
                (results["network_manifest"]["layer"] == layer)
                & (results["network_manifest"]["window_id"] == window_id)
                & (results["network_manifest"]["window_size"] == window_size)
            ].iloc[0]
            records.append(
                {
                    "label": label,
                    "target_quarter": target_quarter,
                    "actual_quarter": manifest_row.quarter,
                    "layer": layer,
                    "window_size": int(window_size) if window_size is not None else np.nan,
                    "window_id": int(window_id),
                    "end_date": pd.Timestamp(manifest_row.end_date),
                }
            )
            graph = build_snapshot_graph(
                results["edge_list"],
                results["node_metrics"],
                layer,
                window_id,
                window_size=window_size,
            )
            draw_snapshot(axes[row_idx, col_idx], graph, f"{label}\n{layer.title()} ({manifest_row.quarter})")
            if row_idx == 0:
                axes[row_idx, col_idx].set_title(f"{layer.title()} network\n{label} ({manifest_row.quarter})")
    snapshots = pd.DataFrame(records)
    snapshots.to_csv(data_dir / "fig04_network_snapshots_windows.csv", index=False)

    handles = [
        plt.Line2D([0], [0], marker="o", color="none", markerfacecolor=color, markeredgecolor="white", markersize=6, label=sector)
        for sector, color in SECTOR_PALETTE.items()
        if sector != "Unknown"
    ]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.035))
    fig.text(
        0.5,
        0.005,
        "Read down each column for calm-to-crisis dissolution; compare columns for whether partial networks preserve sector structure.",
        ha="center",
        fontsize=8,
        color="#4B5563",
    )
    fig.suptitle("Sector-coloured TMFG snapshots", y=1.01, fontsize=11)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    save_figure(fig, output_dir, "fig04_network_snapshots_sector_colored")
    plt.close(fig)


def sector_migration_scores(
    node_communities: pd.DataFrame,
    node_metrics: pd.DataFrame,
    method: str = "leiden",
) -> pd.DataFrame:
    membership = node_communities[node_communities["community_method"] == method].copy()
    rows: list[dict[str, Any]] = []
    for keys, size_group in membership.groupby(["layer", "window_size"], dropna=False):
        layer, window_size = keys
        windows = sorted(size_group["window_id"].unique())
        labels = {
            window_id: size_group[size_group["window_id"] == window_id].set_index("ticker")["community_id"].astype(str)
            for window_id in windows
        }
        date_by_window = size_group.drop_duplicates("window_id").set_index("window_id")["end_date"].to_dict()
        quarter_by_window = size_group.drop_duplicates("window_id").set_index("window_id")["quarter"].to_dict()
        sectors_by_window = {
            window_id: node_metrics[
                (node_metrics["layer"] == layer)
                & (node_metrics["window_size"] == window_size)
                & (node_metrics["window_id"] == window_id)
            ]
            .set_index("ticker")["gics_sector"]
            .astype(str)
            for window_id in windows
        }

        for previous_id, current_id in zip(windows[:-1], windows[1:], strict=False):
            joined = pd.concat(
                [labels[previous_id].rename("previous"), labels[current_id].rename("current")],
                axis=1,
                join="inner",
            ).dropna()
            if joined.empty:
                continue
            table = pd.crosstab(joined["previous"], joined["current"])
            mapping = table.idxmax(axis=1).to_dict()
            joined["mapped_previous"] = joined["previous"].map(mapping)
            joined["preserved"] = joined["mapped_previous"] == joined["current"]
            joined["gics_sector"] = sectors_by_window[current_id].reindex(joined.index)
            joined = joined[joined["gics_sector"].map(clean_label) != ""]
            for sector, group in joined.groupby("gics_sector"):
                rows.append(
                    {
                        "layer": layer,
                        "window_size": int(window_size),
                        "window_id": int(current_id),
                        "quarter": quarter_by_window.get(current_id),
                        "end_date": pd.Timestamp(date_by_window.get(current_id)),
                        "gics_sector": sector,
                        "community_preservation_rate": float(group["preserved"].mean()),
                        "n_nodes": int(len(group)),
                    }
                )
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values(["layer", "gics_sector", "end_date"])


def plot_sector_migration_heatmap(results: dict[str, pd.DataFrame], output_dir: Path, data_dir: Path) -> None:
    migration = sector_migration_scores(results["node_communities"], results["node_metrics"])
    migration.to_csv(data_dir / "fig05_sector_migration_heatmap.csv", index=False)
    if migration.empty:
        return
    order = sector_order(results["industry_distribution"])
    layers = [layer for layer in ("return", "partial") if layer in set(migration["layer"])]
    fig, axes = plt.subplots(1, len(layers), figsize=(6.2 * len(layers), 4.8), sharey=True, squeeze=False)
    for ax, layer in zip(axes.ravel(), layers, strict=False):
        layer_data = migration[migration["layer"] == layer]
        pivot = layer_data.pivot_table(
            index="gics_sector",
            columns="quarter",
            values="community_preservation_rate",
            aggfunc="mean",
        )
        sector_rows = [sector for sector in order if sector in pivot.index]
        sector_rows.extend([sector for sector in pivot.index if sector not in sector_rows])
        pivot = pivot.reindex(sector_rows)
        sns.heatmap(
            pivot,
            cmap="mako",
            vmin=0,
            vmax=1,
            linewidths=0.0,
            cbar_kws={"label": "Community preservation rate"},
            ax=ax,
        )
        ax.set_title(layer.title())
        ax.set_xlabel("Current quarter")
        ax.set_ylabel("")
        step = max(1, len(pivot.columns) // 12)
        ax.set_xticks(np.arange(0.5, len(pivot.columns), step))
        ax.set_xticklabels(pivot.columns[::step], rotation=45, ha="right")
    fig.suptitle("Sector-level community preservation across consecutive quarters", y=1.01, fontsize=11)
    fig.tight_layout()
    save_figure(fig, output_dir, "fig05_sector_migration_heatmap")
    plt.close(fig)


def sector_homophily(results: dict[str, pd.DataFrame]) -> pd.DataFrame:
    edge_list = results["edge_list"]
    node_metrics = results["node_metrics"]
    rows: list[dict[str, Any]] = []
    for keys, edges in edge_list.groupby(["layer", "window_size", "window_id", "quarter", "end_date"], dropna=False):
        layer, window_size, window_id, quarter, end_date = keys
        attrs = node_metrics[
            (node_metrics["layer"] == layer)
            & (node_metrics["window_size"] == window_size)
            & (node_metrics["window_id"] == window_id)
        ]
        sector = attrs.set_index("ticker")["gics_sector"].map(clean_label)
        source = edges["source"].map(sector)
        target = edges["target"].map(sector)
        valid = source.map(clean_label).ne("") & target.map(clean_label).ne("")
        if valid.sum() == 0:
            observed = np.nan
        else:
            observed = (source[valid].values == target[valid].values).mean()
        counts = sector[sector.map(clean_label).ne("")].value_counts()
        n = counts.sum()
        expected = float((counts * (counts - 1)).sum() / (n * (n - 1))) if n > 1 else np.nan
        rows.append(
            {
                "layer": layer,
                "window_size": int(window_size),
                "window_id": int(window_id),
                "quarter": quarter,
                "end_date": pd.Timestamp(end_date),
                "within_sector_edge_fraction": observed,
                "random_expectation": expected,
                "homophily_lift": observed / expected if expected and expected > 0 else np.nan,
                "labelled_edges": int(valid.sum()),
            }
        )
    return pd.DataFrame(rows).sort_values(["layer", "end_date"])


def plot_sector_homophily(results: dict[str, pd.DataFrame], output_dir: Path, data_dir: Path) -> None:
    hom = sector_homophily(results)
    hom = hom[hom["layer"] == "return"].copy()
    hom.to_csv(data_dir / "fig06_sector_homophily_through_time.csv", index=False)
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    shade_crises(ax)
    ax.plot(
        hom["end_date"],
        hom["within_sector_edge_fraction"],
        color=LAYER_COLORS.get("return", "#243B53"),
        linewidth=1.9,
        label="Observed within-sector edges",
    )
    ax.plot(
        hom["end_date"],
        hom["random_expectation"],
        color="#6B7280",
        linestyle="--",
        linewidth=1.5,
        label="Random expectation",
    )
    ax.set_title("Return layer")
    ax.set_ylabel("Edge fraction")
    ax.set_xlabel("Quarter end")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")
    plt.xticks(rotation=35, ha="right")
    fig.suptitle("Sector homophily through time", y=1.01, fontsize=11)
    fig.tight_layout()
    save_figure(fig, output_dir, "fig06_sector_homophily_through_time")
    plt.close(fig)


def run(root: Path, output_dir: Path) -> None:
    apply_thesis_style()
    output_dir.mkdir(parents=True, exist_ok=True)
    data_dir = output_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    results = load_results(root)
    required = ["edge_list", "node_metrics", "node_communities", "graph_metrics"]
    missing = [name for name in required if results[name].empty]
    if missing:
        raise RuntimeError(f"Missing required result tables: {missing}")

    canonical_window = canonical_window_from_config(root)
    canonical_results = {name: filter_window(frame, canonical_window) for name, frame in results.items()}

    LOGGER.info("Generating filter comparison figure")
    plot_filter_comparison(root, canonical_results, output_dir, data_dir)
    LOGGER.info("Generating Figure 1")
    plot_ami_horizon(results, output_dir, data_dir)
    LOGGER.info("Generating Figure 2")
    plot_sector_metric_distributions(canonical_results, output_dir, data_dir)
    LOGGER.info("Generating time-averaged leverage metric-band panel")
    plot_leverage_metric_bands(canonical_results, output_dir, data_dir)
    LOGGER.info("Generating Figure 4")
    plot_network_snapshots(canonical_results, output_dir, data_dir)
    LOGGER.info("Generating Figure 5")
    plot_sector_migration_heatmap(canonical_results, output_dir, data_dir)
    LOGGER.info("Generating Figure 6")
    plot_sector_homophily(canonical_results, output_dir, data_dir)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate thesis figures from processed TMFG results.")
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
