from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import networkx as nx
import pandas as pd


DEFAULT_CONFIG_PATH = Path("configs/tmfg_pipeline.json")


def load_config(path: str | Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def cfg(config: dict[str, Any], section: str, key: str, default: Any = None) -> Any:
    return config.get(section, {}).get(key, default)


def as_path(value: str | Path | None) -> Path | None:
    if value is None:
        return None
    return Path(value)


def ensure_dir(path: str | Path) -> Path:
    output_path = Path(path)
    output_path.mkdir(parents=True, exist_ok=True)
    return output_path


def read_csv_checkpoint(path: str | Path, label: str) -> pd.DataFrame:
    input_path = Path(path)
    if not input_path.exists():
        raise FileNotFoundError(f"Missing {label} checkpoint: {input_path}")
    return pd.read_csv(input_path)


def write_stage_report(path: str | Path, payload: dict[str, Any]) -> Path:
    from temporal_sp500_tmfg import write_json

    return write_json(path, payload)


def graph_from_edge_checkpoint(edge_group: pd.DataFrame, node_attrs: pd.DataFrame | None = None) -> nx.Graph:
    graph = nx.Graph()

    if node_attrs is not None and not node_attrs.empty:
        for row in node_attrs.to_dict(orient="records"):
            ticker = str(row["ticker"])
            attrs = {key: value for key, value in row.items() if key != "ticker"}
            graph.add_node(ticker, **attrs)

    for row in edge_group.to_dict(orient="records"):
        source = str(row["source"])
        target = str(row["target"])
        graph.add_edge(
            source,
            target,
            correlation=float(row.get("correlation", 0.0)),
            similarity=float(row.get("similarity", 0.0)),
            distance=float(row.get("distance", 0.0)),
            weight=float(row.get("similarity", 0.0)),
        )

    for node in graph.nodes():
        graph.nodes[node].setdefault("ticker", str(node))
    return graph


def matching_node_attributes(
    node_attributes: pd.DataFrame,
    layer: str,
    window_id: int,
    window_size: int | None = None,
) -> pd.DataFrame:
    if node_attributes.empty:
        return pd.DataFrame()
    mask = (node_attributes["layer"] == layer) & (node_attributes["window_id"] == window_id)
    if window_size is not None and "window_size" in node_attributes.columns:
        mask &= node_attributes["window_size"] == window_size
    attrs = node_attributes.loc[mask].copy()
    if attrs.empty:
        return attrs
    drop_columns = ["layer", "window_size", "window_id", "quarter", "start_date", "end_date"]
    return attrs.drop(columns=[column for column in drop_columns if column in attrs.columns])


def checkpoint_paths(config: dict[str, Any]) -> dict[str, Path]:
    networks_dir = Path(cfg(config, "processed", "networks_dir", "data/processed/networks"))
    network_metrics_dir = Path(cfg(config, "processed", "network_metrics_dir", "data/processed/network_metrics"))
    community_metrics_dir = Path(cfg(config, "processed", "community_metrics_dir", "data/processed/community_metrics"))
    alignment_metrics_dir = Path(cfg(config, "processed", "alignment_metrics_dir", "data/processed/alignment_metrics"))
    diagnostics_dir = Path(cfg(config, "processed", "diagnostics_dir", "data/processed/network_diagnostics"))
    return {
        "networks_dir": networks_dir,
        "network_metrics_dir": network_metrics_dir,
        "community_metrics_dir": community_metrics_dir,
        "alignment_metrics_dir": alignment_metrics_dir,
        "diagnostics_dir": diagnostics_dir,
        "edge_list": networks_dir / "edge_list_temporal.csv",
        "node_attributes": networks_dir / "node_attributes_temporal.csv",
        "windows": networks_dir / "network_windows.csv",
        "node_metrics": network_metrics_dir / "node_metrics_temporal.csv",
        "graph_metrics": network_metrics_dir / "graph_metrics_temporal.csv",
        "node_communities": community_metrics_dir / "node_communities_temporal.csv",
        "community_summary": community_metrics_dir / "community_summary_temporal.csv",
    }
