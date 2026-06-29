from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

from src.tmfg_checkpoint_utils import (
    DEFAULT_CONFIG_PATH,
    checkpoint_paths,
    cfg,
    ensure_dir,
    graph_from_edge_checkpoint,
    load_config,
    matching_node_attributes,
    read_csv_checkpoint,
    write_stage_report,
)
from temporal_sp500_tmfg import (
    attribute_topology_links,
    calculate_graph_metrics,
    calculate_node_metrics,
    network_stability,
    summarize_industry_distribution,
)


LOGGER = logging.getLogger("calculate_network_metrics")


def configure_logging(verbose: bool = False) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )


def calculate_network_metrics(args: argparse.Namespace) -> dict[str, Path]:
    config = load_config(args.config)
    paths = checkpoint_paths(config)
    output_dir = ensure_dir(args.output_dir or paths["network_metrics_dir"])
    diagnostics_dir = ensure_dir(args.diagnostics_dir or paths["diagnostics_dir"])

    edge_path = Path(args.edge_list or paths["edge_list"])
    node_attr_path = Path(args.node_attributes or paths["node_attributes"])
    edge_list = read_csv_checkpoint(edge_path, "edge list")
    node_attributes = read_csv_checkpoint(node_attr_path, "node attributes")
    canonical_window = args.canonical_window
    if canonical_window is None:
        canonical_window = int(cfg(config, "network", "canonical_window", 126))

    node_frames: list[pd.DataFrame] = []
    graph_rows: list[dict[str, object]] = []
    group_columns = ["layer", "window_size", "window_id", "quarter", "start_date", "end_date"]

    for keys, edge_group in edge_list.groupby(group_columns, dropna=False):
        layer, window_size, window_id, quarter, start_date, end_date = keys
        attrs = matching_node_attributes(node_attributes, str(layer), int(window_id), int(window_size))
        graph = graph_from_edge_checkpoint(edge_group, attrs)

        node_metrics = calculate_node_metrics(graph)
        for column, value in zip(group_columns, keys, strict=False):
            node_metrics[column] = value
        node_metrics = node_metrics.loc[
            :,
            group_columns + [column for column in node_metrics.columns if column not in group_columns],
        ]
        node_frames.append(node_metrics)

        graph_metrics = calculate_graph_metrics(graph)
        graph_rows.append(
            {
                "layer": layer,
                "window_size": int(window_size),
                "window_id": int(window_id),
                "quarter": quarter,
                "start_date": start_date,
                "end_date": end_date,
                **graph_metrics,
            }
        )

    node_metrics_frame = pd.concat(node_frames, ignore_index=True) if node_frames else pd.DataFrame()
    graph_metrics_frame = pd.DataFrame(graph_rows)
    canonical_node_metrics = (
        node_metrics_frame[node_metrics_frame["window_size"] == canonical_window].copy()
        if not node_metrics_frame.empty and "window_size" in node_metrics_frame.columns
        else node_metrics_frame
    )
    canonical_edges = (
        edge_list[edge_list["window_size"] == canonical_window].copy()
        if not edge_list.empty and "window_size" in edge_list.columns
        else edge_list
    )
    industry_windowed, industry_overall = summarize_industry_distribution(canonical_node_metrics)
    attribute_links = attribute_topology_links(
        canonical_node_metrics,
        min_group_size=args.min_industry_group_size,
    )
    network_stability_frame = network_stability(canonical_edges)

    outputs = {
        "node_metrics": output_dir / "node_metrics_temporal.csv",
        "graph_metrics": output_dir / "graph_metrics_temporal.csv",
        "industry_metric_distribution": output_dir / "industry_metric_distribution.csv",
        "industry_metric_distribution_overall": output_dir / "industry_metric_distribution_overall.csv",
        "attribute_topology_links": output_dir / "attribute_topology_links.csv",
        "network_temporal_stability": output_dir / "network_temporal_stability.csv",
        "report": diagnostics_dir / "calculate_network_metrics_report.json",
    }
    node_metrics_frame.to_csv(outputs["node_metrics"], index=False)
    graph_metrics_frame.to_csv(outputs["graph_metrics"], index=False)
    industry_windowed.to_csv(outputs["industry_metric_distribution"], index=False)
    industry_overall.to_csv(outputs["industry_metric_distribution_overall"], index=False)
    attribute_links.to_csv(outputs["attribute_topology_links"], index=False)
    network_stability_frame.to_csv(outputs["network_temporal_stability"], index=False)
    write_stage_report(
        outputs["report"],
        {
            "inputs": {"edge_list": edge_path, "node_attributes": node_attr_path},
            "canonical_window": canonical_window,
            "output_rows": {
                "node_metrics": len(node_metrics_frame),
                "graph_metrics": len(graph_metrics_frame),
                "industry_metric_distribution": len(industry_windowed),
                "industry_metric_distribution_overall": len(industry_overall),
                "attribute_topology_links": len(attribute_links),
                "network_temporal_stability": len(network_stability_frame),
            },
        },
    )

    for label, path in outputs.items():
        LOGGER.info("Wrote %s checkpoint to %s", label, path)
    return outputs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage 2: calculate node, graph, industry, and stability metrics.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument("--edge-list", default=None)
    parser.add_argument("--node-attributes", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--diagnostics-dir", default=None)
    parser.add_argument("--min-industry-group-size", type=int, default=5)
    parser.add_argument("--canonical-window", type=int, default=None)
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure_logging(args.verbose)
    calculate_network_metrics(args)


if __name__ == "__main__":
    main()
