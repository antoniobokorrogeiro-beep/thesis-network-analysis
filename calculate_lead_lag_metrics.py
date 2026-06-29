from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from src.tmfg_checkpoint_utils import (
    DEFAULT_CONFIG_PATH,
    cfg,
    checkpoint_paths,
    ensure_dir,
    load_config,
    read_csv_checkpoint,
    write_stage_report,
)
from temporal_sp500_tmfg import contingency_metrics


LOGGER = logging.getLogger("calculate_lead_lag_metrics")


def configure_logging(verbose: bool = False) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )


def edge_set(frame: pd.DataFrame) -> set[tuple[str, str]]:
    return {tuple(sorted((str(row.source), str(row.target)))) for row in frame.itertuples(index=False)}


def edge_lag_metrics(edge_list: pd.DataFrame, left_layer: str, right_layer: str, max_lag: int) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    left = edge_list[edge_list["layer"] == left_layer]
    right = edge_list[edge_list["layer"] == right_layer]
    left_windows = sorted(left["window_id"].unique())
    right_windows = set(right["window_id"].unique())

    for lag in range(-max_lag, max_lag + 1):
        for left_window in left_windows:
            right_window = int(left_window) + lag
            if right_window not in right_windows:
                continue
            left_edges = edge_set(left[left["window_id"] == left_window])
            right_edges = edge_set(right[right["window_id"] == right_window])
            union = left_edges | right_edges
            intersection = left_edges & right_edges
            left_end = left[left["window_id"] == left_window]["end_date"].iloc[0]
            right_end = right[right["window_id"] == right_window]["end_date"].iloc[0]
            rows.append(
                {
                    "left_layer": left_layer,
                    "right_layer": right_layer,
                    "lag": int(lag),
                    "interpretation": "left_leads_right" if lag > 0 else "right_leads_left" if lag < 0 else "same_window",
                    "left_window_id": int(left_window),
                    "right_window_id": int(right_window),
                    "left_end_date": left_end,
                    "right_end_date": right_end,
                    "left_edges": len(left_edges),
                    "right_edges": len(right_edges),
                    "common_edges": len(intersection),
                    "edge_jaccard": float(len(intersection) / len(union)) if union else np.nan,
                }
            )
    return pd.DataFrame(rows)


def community_lag_metrics(
    node_communities: pd.DataFrame,
    left_layer: str,
    right_layer: str,
    max_lag: int,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    left = node_communities[node_communities["layer"] == left_layer]
    right = node_communities[node_communities["layer"] == right_layer]

    for method in sorted(set(left["community_method"]) & set(right["community_method"])):
        left_method = left[left["community_method"] == method]
        right_method = right[right["community_method"] == method]
        left_windows = sorted(left_method["window_id"].unique())
        right_windows = set(right_method["window_id"].unique())
        for lag in range(-max_lag, max_lag + 1):
            for left_window in left_windows:
                right_window = int(left_window) + lag
                if right_window not in right_windows:
                    continue
                left_labels = (
                    left_method[left_method["window_id"] == left_window]
                    .set_index("ticker")["community_id"]
                    .astype(str)
                    .to_dict()
                )
                right_labels = (
                    right_method[right_method["window_id"] == right_window]
                    .set_index("ticker")["community_id"]
                    .astype(str)
                    .to_dict()
                )
                common = set(left_labels) & set(right_labels)
                union = set(left_labels) | set(right_labels)
                scores = contingency_metrics(left_labels, right_labels)
                rows.append(
                    {
                        "left_layer": left_layer,
                        "right_layer": right_layer,
                        "community_method": method,
                        "lag": int(lag),
                        "interpretation": "left_leads_right" if lag > 0 else "right_leads_left" if lag < 0 else "same_window",
                        "left_window_id": int(left_window),
                        "right_window_id": int(right_window),
                        "n_common_nodes": len(common),
                        "node_jaccard": float(len(common) / len(union)) if union else np.nan,
                        "community_purity": scores["purity"],
                        "community_nmi": scores["nmi"],
                        "community_ari": scores["ari"],
                    }
                )
    return pd.DataFrame(rows)


def graph_metric_lag_correlations(
    graph_metrics: pd.DataFrame,
    left_layer: str,
    right_layer: str,
    max_lag: int,
) -> pd.DataFrame:
    metrics = [
        "density",
        "avg_shortest_path_length",
        "avg_clustering",
        "transitivity",
        "mean_edge_correlation",
        "mean_edge_similarity",
        "gics_sector_assortativity",
        "gics_sector_modularity",
    ]
    available = [metric for metric in metrics if metric in graph_metrics.columns]
    rows: list[dict[str, object]] = []
    left = graph_metrics[graph_metrics["layer"] == left_layer].copy()
    right = graph_metrics[graph_metrics["layer"] == right_layer].copy()

    for lag in range(-max_lag, max_lag + 1):
        right_shifted = right.copy()
        right_shifted["window_id"] = right_shifted["window_id"] - lag
        merged = left.merge(
            right_shifted,
            on="window_id",
            suffixes=("_left", "_right"),
            how="inner",
        )
        for metric in available:
            left_col = f"{metric}_left"
            right_col = f"{metric}_right"
            pair = merged[[left_col, right_col]].replace([np.inf, -np.inf], np.nan).dropna()
            if len(pair) >= 3 and pair[left_col].std() > 0 and pair[right_col].std() > 0:
                pearson_corr = float(pair[left_col].corr(pair[right_col]))
            else:
                pearson_corr = np.nan
            rows.append(
                {
                    "left_layer": left_layer,
                    "right_layer": right_layer,
                    "lag": int(lag),
                    "interpretation": "left_leads_right" if lag > 0 else "right_leads_left" if lag < 0 else "same_window",
                    "metric": metric,
                    "n_pairs": len(pair),
                    "pearson_corr": pearson_corr,
                }
            )
    return pd.DataFrame(rows)


def calculate_lead_lag_metrics(args: argparse.Namespace) -> dict[str, Path]:
    config = load_config(args.config)
    paths = checkpoint_paths(config)
    output_dir = ensure_dir(args.output_dir or paths["lead_lag_metrics_dir"])
    diagnostics_dir = ensure_dir(args.diagnostics_dir or paths["diagnostics_dir"])

    edge_path = Path(args.edge_list or paths["edge_list"])
    community_path = Path(args.node_communities or paths["node_communities"])
    graph_metrics_path = Path(args.graph_metrics or paths["graph_metrics"])
    edge_list = read_csv_checkpoint(edge_path, "edge list")
    node_communities = read_csv_checkpoint(community_path, "node communities")
    graph_metrics = read_csv_checkpoint(graph_metrics_path, "graph metrics")

    left_layer = args.left_layer or cfg(config, "lead_lag", "left_layer", "return")
    right_layer = args.right_layer or cfg(config, "lead_lag", "right_layer", "volume")
    max_lag = args.max_lag if args.max_lag is not None else cfg(config, "lead_lag", "max_lag", 4)

    edge_lags = edge_lag_metrics(edge_list, left_layer, right_layer, max_lag=max_lag)
    community_lags = community_lag_metrics(node_communities, left_layer, right_layer, max_lag=max_lag)
    graph_lags = graph_metric_lag_correlations(graph_metrics, left_layer, right_layer, max_lag=max_lag)

    outputs = {
        "cross_layer_edge_lag_metrics": output_dir / "cross_layer_edge_lag_metrics.csv",
        "cross_layer_community_lag_metrics": output_dir / "cross_layer_community_lag_metrics.csv",
        "graph_metric_lag_correlations": output_dir / "graph_metric_lag_correlations.csv",
        "report": diagnostics_dir / "calculate_lead_lag_metrics_report.json",
    }
    edge_lags.to_csv(outputs["cross_layer_edge_lag_metrics"], index=False)
    community_lags.to_csv(outputs["cross_layer_community_lag_metrics"], index=False)
    graph_lags.to_csv(outputs["graph_metric_lag_correlations"], index=False)
    write_stage_report(
        outputs["report"],
        {
            "inputs": {
                "edge_list": edge_path,
                "node_communities": community_path,
                "graph_metrics": graph_metrics_path,
            },
            "left_layer": left_layer,
            "right_layer": right_layer,
            "max_lag": max_lag,
            "output_rows": {
                "cross_layer_edge_lag_metrics": len(edge_lags),
                "cross_layer_community_lag_metrics": len(community_lags),
                "graph_metric_lag_correlations": len(graph_lags),
            },
        },
    )

    for label, path in outputs.items():
        LOGGER.info("Wrote %s checkpoint to %s", label, path)
    return outputs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage 5: calculate return-volume lead/lag network and community metrics.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument("--edge-list", default=None)
    parser.add_argument("--node-communities", default=None)
    parser.add_argument("--graph-metrics", default=None)
    parser.add_argument("--left-layer", default=None)
    parser.add_argument("--right-layer", default=None)
    parser.add_argument("--max-lag", type=int, default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--diagnostics-dir", default=None)
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure_logging(args.verbose)
    calculate_lead_lag_metrics(args)


if __name__ == "__main__":
    main()
