from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from src.tmfg_checkpoint_utils import (
    DEFAULT_CONFIG_PATH,
    checkpoint_paths,
    ensure_dir,
    load_config,
    read_csv_checkpoint,
    write_stage_report,
)
from temporal_sp500_tmfg import contingency_metrics


LOGGER = logging.getLogger("calculate_alignment_metrics")


def configure_logging(verbose: bool = False) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )


def clean_label(value: object) -> str:
    if pd.isna(value):
        return ""
    return str(value).strip()


def calculate_alignment_metrics(args: argparse.Namespace) -> dict[str, Path]:
    config = load_config(args.config)
    paths = checkpoint_paths(config)
    output_dir = ensure_dir(args.output_dir or paths["alignment_metrics_dir"])
    diagnostics_dir = ensure_dir(args.diagnostics_dir or paths["diagnostics_dir"])

    node_metrics_path = Path(args.node_metrics or paths["node_metrics"])
    node_communities_path = Path(args.node_communities or paths["node_communities"])
    graph_metrics_path = Path(args.graph_metrics or paths["graph_metrics"])
    node_metrics = read_csv_checkpoint(node_metrics_path, "node metrics")
    node_communities = read_csv_checkpoint(node_communities_path, "node communities")
    graph_metrics = read_csv_checkpoint(graph_metrics_path, "graph metrics")

    merged = node_communities.merge(
        node_metrics[
            [
                "layer",
                "window_size",
                "window_id",
                "ticker",
                "gics_sector",
                "gics_sub_industry",
                "pe_ratio",
                "cumulative_return",
                "degree",
                "strength",
                "betweenness_centrality",
            ]
        ],
        on=["layer", "window_size", "window_id", "ticker"],
        how="left",
    )

    alignment_rows: list[dict[str, object]] = []
    composition_rows: list[dict[str, object]] = []
    group_columns = ["layer", "window_size", "window_id", "quarter", "start_date", "end_date", "community_method"]

    for keys, group in merged.groupby(group_columns, dropna=False):
        layer, window_size, window_id, quarter, start_date, end_date, method = keys
        communities = group.set_index("ticker")["community_id"].to_dict()
        for label_type, column in (
            ("gics_sector", "gics_sector"),
            ("gics_sub_industry", "gics_sub_industry"),
        ):
            labels = {
                str(row.ticker): clean_label(getattr(row, column))
                for row in group.itertuples(index=False)
                if clean_label(getattr(row, column))
            }
            scores = contingency_metrics(communities, labels)
            alignment_rows.append(
                {
                    "layer": layer,
                    "window_size": int(window_size),
                    "window_id": int(window_id),
                    "quarter": quarter,
                    "start_date": start_date,
                    "end_date": end_date,
                    "community_method": method,
                    "label_type": label_type,
                    "n_labelled": scores["n_labelled"],
                    "purity": scores["purity"],
                    "nmi": scores["nmi"],
                    "ari": scores["ari"],
                }
            )

        for community_id, community_group in group.groupby("community_id", dropna=False):
            sector_counts = community_group["gics_sector"].map(clean_label).replace("", np.nan).dropna().value_counts()
            sub_counts = community_group["gics_sub_industry"].map(clean_label).replace("", np.nan).dropna().value_counts()
            composition_rows.append(
                {
                    "layer": layer,
                    "window_size": int(window_size),
                    "window_id": int(window_id),
                    "quarter": quarter,
                    "start_date": start_date,
                    "end_date": end_date,
                    "community_method": method,
                    "community_id": int(community_id),
                    "size": int(len(community_group)),
                    "dominant_gics_sector": str(sector_counts.index[0]) if not sector_counts.empty else "",
                    "dominant_gics_sector_share": float(sector_counts.iloc[0] / len(community_group))
                    if not sector_counts.empty
                    else np.nan,
                    "dominant_gics_sub_industry": str(sub_counts.index[0]) if not sub_counts.empty else "",
                    "dominant_gics_sub_industry_share": float(sub_counts.iloc[0] / len(community_group))
                    if not sub_counts.empty
                    else np.nan,
                    "mean_pe_ratio": float(community_group["pe_ratio"].mean(skipna=True)),
                    "mean_cumulative_return": float(community_group["cumulative_return"].mean(skipna=True)),
                    "mean_degree": float(community_group["degree"].mean(skipna=True)),
                    "mean_strength": float(community_group["strength"].mean(skipna=True)),
                    "mean_betweenness_centrality": float(community_group["betweenness_centrality"].mean(skipna=True)),
                }
            )

    graph_alignment_columns = [
        "layer",
        "window_size",
        "window_id",
        "quarter",
        "start_date",
        "end_date",
        "gics_sector_assortativity",
        "gics_sub_industry_assortativity",
        "gics_sector_modularity",
        "gics_sub_industry_modularity",
    ]
    graph_alignment = graph_metrics[
        [column for column in graph_alignment_columns if column in graph_metrics.columns]
    ].copy()

    outputs = {
        "community_gics_alignment": output_dir / "community_gics_alignment.csv",
        "community_industry_composition": output_dir / "community_industry_composition.csv",
        "graph_gics_alignment": output_dir / "graph_gics_alignment.csv",
        "report": diagnostics_dir / "calculate_alignment_metrics_report.json",
    }
    pd.DataFrame(alignment_rows).to_csv(outputs["community_gics_alignment"], index=False)
    pd.DataFrame(composition_rows).to_csv(outputs["community_industry_composition"], index=False)
    graph_alignment.to_csv(outputs["graph_gics_alignment"], index=False)
    write_stage_report(
        outputs["report"],
        {
            "inputs": {
                "node_metrics": node_metrics_path,
                "node_communities": node_communities_path,
                "graph_metrics": graph_metrics_path,
            },
            "output_rows": {
                "community_gics_alignment": len(alignment_rows),
                "community_industry_composition": len(composition_rows),
                "graph_gics_alignment": len(graph_alignment),
            },
        },
    )

    for label, path in outputs.items():
        LOGGER.info("Wrote %s checkpoint to %s", label, path)
    return outputs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage 4: compare detected communities and topology to GICS.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument("--node-metrics", default=None)
    parser.add_argument("--node-communities", default=None)
    parser.add_argument("--graph-metrics", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--diagnostics-dir", default=None)
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure_logging(args.verbose)
    calculate_alignment_metrics(args)


if __name__ == "__main__":
    main()
