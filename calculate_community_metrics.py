from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Sequence

import pandas as pd

from src.tmfg_checkpoint_utils import (
    DEFAULT_CONFIG_PATH,
    cfg,
    checkpoint_paths,
    ensure_dir,
    graph_from_edge_checkpoint,
    load_config,
    matching_node_attributes,
    read_csv_checkpoint,
    write_stage_report,
)
from temporal_sp500_tmfg import (
    calculate_modularity,
    community_assignment_rows,
    community_stability,
    community_summary_rows,
    cross_layer_community_stability,
    detect_communities,
)


LOGGER = logging.getLogger("calculate_community_metrics")


def configure_logging(verbose: bool = False) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )


def split_csv(value: str | Sequence[str]) -> list[str]:
    if isinstance(value, str):
        return [part.strip() for part in value.split(",") if part.strip()]
    return [str(part).strip() for part in value if str(part).strip()]


class ResultForRows:
    def __init__(self, layer: str, window, graph) -> None:
        self.layer = layer
        self.window = window
        self.graph = graph


class WindowForRows:
    def __init__(self, window_size: int, window_id: int, quarter: str, start_date: str, end_date: str) -> None:
        self.window_size = int(window_size)
        self.window_id = int(window_id)
        self.quarter = str(quarter)
        self.start_date = pd.Timestamp(start_date)
        self.end_date = pd.Timestamp(end_date)


def calculate_community_metrics(args: argparse.Namespace) -> dict[str, Path]:
    config = load_config(args.config)
    paths = checkpoint_paths(config)
    output_dir = ensure_dir(args.output_dir or paths["community_metrics_dir"])
    diagnostics_dir = ensure_dir(args.diagnostics_dir or paths["diagnostics_dir"])

    edge_path = Path(args.edge_list or paths["edge_list"])
    node_attr_path = Path(args.node_attributes or paths["node_attributes"])
    node_metrics_path = Path(args.node_metrics or paths["node_metrics"])
    edge_list = read_csv_checkpoint(edge_path, "edge list")
    node_attributes = read_csv_checkpoint(node_attr_path, "node attributes")
    node_metrics = read_csv_checkpoint(node_metrics_path, "node metrics")

    methods = split_csv(args.methods or cfg(config, "communities", "methods", ["greedy_modularity"]))
    seed = args.seed if args.seed is not None else cfg(config, "communities", "seed", 42)
    fail_on_error = args.fail_on_error or bool(cfg(config, "communities", "fail_on_error", False))
    canonical_window = args.canonical_window
    if canonical_window is None:
        canonical_window = int(cfg(config, "network", "canonical_window", 126))

    group_columns = ["layer", "window_size", "window_id", "quarter", "start_date", "end_date"]
    community_rows: list[dict[str, object]] = []
    summary_rows: list[dict[str, object]] = []
    graph_rows: list[dict[str, object]] = []
    errors: list[dict[str, object]] = []

    for keys, edge_group in edge_list.groupby(group_columns, dropna=False):
        layer, window_size, window_id, quarter, start_date, end_date = keys
        attrs = matching_node_attributes(node_attributes, str(layer), int(window_id), int(window_size))
        graph = graph_from_edge_checkpoint(edge_group, attrs)
        window = WindowForRows(int(window_size), int(window_id), str(quarter), str(start_date), str(end_date))
        result = ResultForRows(str(layer), window, graph)
        metric_subset = node_metrics[
            (node_metrics["layer"] == layer)
            & (node_metrics["window_size"] == window_size)
            & (node_metrics["window_id"] == window_id)
        ].copy()

        for method in methods:
            normalized_method = method.lower().strip().replace("-", "_")
            try:
                mapping = detect_communities(graph, normalized_method, seed=seed, weight="similarity")
            except Exception as exc:
                LOGGER.warning("Community method %s failed for %s window %s: %s", normalized_method, layer, window_id, exc)
                errors.append(
                    {
                        "layer": layer,
                        "window_size": int(window_size),
                        "window_id": int(window_id),
                        "community_method": normalized_method,
                        "error": str(exc),
                    }
                )
                if fail_on_error:
                    raise
                continue

            community_rows.extend(community_assignment_rows(result, normalized_method, mapping))
            summary_rows.extend(community_summary_rows(str(layer), window, normalized_method, mapping, metric_subset))
            graph_rows.append(
                {
                    "layer": layer,
                    "window_size": int(window_size),
                    "window_id": int(window_id),
                    "quarter": quarter,
                    "start_date": start_date,
                    "end_date": end_date,
                    "community_method": normalized_method,
                    "n_communities": len(set(mapping.values())),
                    "community_modularity": calculate_modularity(graph, mapping, weight="similarity"),
                }
            )

    node_communities = pd.DataFrame(community_rows)
    community_summary = pd.DataFrame(summary_rows)
    graph_community_metrics = pd.DataFrame(graph_rows)
    canonical_communities = (
        node_communities[node_communities["window_size"] == canonical_window].copy()
        if not node_communities.empty and "window_size" in node_communities.columns
        else node_communities
    )
    community_stability_frame = community_stability(canonical_communities)
    cross_layer_stability_frame = cross_layer_community_stability(canonical_communities)
    errors_frame = pd.DataFrame(errors)

    outputs = {
        "node_communities": output_dir / "node_communities_temporal.csv",
        "community_summary": output_dir / "community_summary_temporal.csv",
        "graph_community_metrics": output_dir / "graph_community_metrics.csv",
        "community_temporal_stability": output_dir / "community_temporal_stability.csv",
        "cross_layer_community_stability": output_dir / "cross_layer_community_stability.csv",
        "community_errors": output_dir / "community_errors.csv",
        "report": diagnostics_dir / "calculate_community_metrics_report.json",
    }
    node_communities.to_csv(outputs["node_communities"], index=False)
    community_summary.to_csv(outputs["community_summary"], index=False)
    graph_community_metrics.to_csv(outputs["graph_community_metrics"], index=False)
    community_stability_frame.to_csv(outputs["community_temporal_stability"], index=False)
    cross_layer_stability_frame.to_csv(outputs["cross_layer_community_stability"], index=False)
    errors_frame.to_csv(outputs["community_errors"], index=False)
    write_stage_report(
        outputs["report"],
        {
            "inputs": {
                "edge_list": edge_path,
                "node_attributes": node_attr_path,
                "node_metrics": node_metrics_path,
            },
            "methods": methods,
            "canonical_window": canonical_window,
            "output_rows": {
                "node_communities": len(node_communities),
                "community_summary": len(community_summary),
                "graph_community_metrics": len(graph_community_metrics),
                "community_temporal_stability": len(community_stability_frame),
                "cross_layer_community_stability": len(cross_layer_stability_frame),
                "community_errors": len(errors_frame),
            },
        },
    )

    for label, path in outputs.items():
        LOGGER.info("Wrote %s checkpoint to %s", label, path)
    return outputs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage 3: detect communities and calculate community stability.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument("--edge-list", default=None)
    parser.add_argument("--node-attributes", default=None)
    parser.add_argument("--node-metrics", default=None)
    parser.add_argument("--methods", default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--fail-on-error", action="store_true")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--diagnostics-dir", default=None)
    parser.add_argument("--canonical-window", type=int, default=None)
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure_logging(args.verbose)
    calculate_community_metrics(args)


if __name__ == "__main__":
    main()
