from __future__ import annotations

import argparse
import json
import logging
import math
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np
import pandas as pd

from generate_thesis_figures import canonical_window_from_config, clean_label, read_csv_safe
from src.figure_style import CRISIS_SPANS, SECTOR_PALETTE


LOGGER = logging.getLogger("generate_industry_animation")
DEFAULT_LAYER = "return"
DEFAULT_SECTOR = "Information Technology"
COMMUNITY_METHOD = "leiden"
HTML_OUTPUT = "industry_subgraph_animation_return.html"
LAYOUT_SEED = 42

METRIC_DEFINITIONS = [
    {
        "key": "n_firms",
        "label": "Firms in sector subgraph",
        "format": "integer",
        "description": "Number of firms from the selected GICS sector in the return-layer network.",
    },
    {
        "key": "internal_edges",
        "label": "Internal TMFG edges",
        "format": "integer",
        "description": "TMFG edges whose two endpoints are both in the selected sector.",
    },
    {
        "key": "density",
        "label": "Internal edge density",
        "format": "percent",
        "description": "Observed internal sector edges divided by the complete graph edge count for that sector.",
    },
    {
        "key": "mean_abs_corr",
        "label": "Mean internal |correlation|",
        "format": "decimal",
        "description": "Average absolute return correlation on internal sector edges.",
    },
    {
        "key": "mean_degree",
        "label": "Mean total TMFG degree",
        "format": "decimal",
        "description": "Average full-network TMFG degree for firms in the selected sector.",
    },
    {
        "key": "mean_betweenness",
        "label": "Mean betweenness centrality",
        "format": "scientific",
        "description": "Average betweenness centrality of selected-sector firms in the full TMFG network.",
    },
    {
        "key": "mean_closeness",
        "label": "Mean closeness centrality",
        "format": "decimal",
        "description": "Average closeness centrality of selected-sector firms in the full TMFG network.",
    },
    {
        "key": "mean_clustering",
        "label": "Mean clustering",
        "format": "decimal",
        "description": "Average local clustering coefficient for firms in the selected sector.",
    },
    {
        "key": "community_count",
        "label": "Leiden communities touched",
        "format": "integer",
        "description": "Number of Leiden communities containing at least one selected-sector firm.",
    },
    {
        "key": "dominant_community_share",
        "label": "Dominant community share",
        "format": "percent",
        "description": "Share of selected-sector firms in the sector's largest Leiden community.",
    },
    {
        "key": "median_leverage",
        "label": "Median leverage",
        "format": "decimal",
        "description": "Median total debt / total assets among selected-sector firms with available leverage.",
    },
]


def configure_logging(verbose: bool = False) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )


def finite_or_none(value: Any, digits: int | None = 6) -> float | int | None:
    if value is None:
        return None
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(numeric):
        return None
    if digits is None:
        return int(numeric)
    return round(numeric, digits)


def load_animation_inputs(root: Path) -> dict[str, pd.DataFrame]:
    processed = root / "data" / "processed"
    return {
        "edges": read_csv_safe(processed / "networks" / "edge_list_temporal.csv", parse_dates=["start_date", "end_date"]),
        "nodes": read_csv_safe(
            processed / "network_metrics" / "node_metrics_temporal.csv",
            parse_dates=["start_date", "end_date"],
        ),
        "communities": read_csv_safe(
            processed / "community_metrics" / "node_communities_temporal.csv",
            parse_dates=["start_date", "end_date"],
        ),
        "manifest": read_csv_safe(processed / "networks" / "network_manifest.csv", parse_dates=["start_date", "end_date"]),
    }


def sector_order(node_metrics: pd.DataFrame) -> list[str]:
    observed = [sector for sector in SECTOR_PALETTE if sector in set(node_metrics["gics_sector"].map(clean_label))]
    extras = sorted(
        sector
        for sector in node_metrics["gics_sector"].map(clean_label).dropna().unique()
        if sector and sector not in observed and sector != "Unknown"
    )
    return observed + extras


def rescale_positions(positions: dict[str, tuple[float, float]], padding: float = 0.08) -> dict[str, dict[str, float]]:
    if not positions:
        return {}
    nodes = list(positions)
    coords = np.asarray([positions[node] for node in nodes], dtype=float)
    mins = coords.min(axis=0)
    spans = np.maximum(coords.max(axis=0) - mins, 1e-9)
    scaled = (coords - mins) / spans
    scaled = padding + scaled * (1 - 2 * padding)
    return {
        node: {"x": round(float(x), 6), "y": round(float(y), 6)}
        for node, (x, y) in zip(nodes, scaled, strict=False)
    }


def stable_sector_layout(
    sector: str,
    sector_nodes: pd.DataFrame,
    sector_edges: pd.DataFrame,
) -> dict[str, dict[str, float]]:
    tickers = sorted(sector_nodes["ticker"].astype(str).unique())
    graph = nx.Graph()
    graph.add_nodes_from(tickers)
    if not sector_edges.empty:
        grouped = (
            sector_edges.assign(
                edge_a=sector_edges[["source", "target"]].min(axis=1),
                edge_b=sector_edges[["source", "target"]].max(axis=1),
            )
            .groupby(["edge_a", "edge_b"], dropna=False)
            .agg(weight=("similarity", "count"), mean_similarity=("similarity", "mean"))
            .reset_index()
        )
        for row in grouped.itertuples(index=False):
            graph.add_edge(str(row.edge_a), str(row.edge_b), weight=float(row.weight), similarity=float(row.mean_similarity))
    if len(graph) == 0:
        return {}
    if graph.number_of_edges() == 0:
        positions = nx.circular_layout(graph)
    else:
        positions = nx.spring_layout(graph, weight="weight", seed=LAYOUT_SEED, iterations=600)
    LOGGER.debug("Laid out %s with %s nodes and %s aggregate edges.", sector, graph.number_of_nodes(), graph.number_of_edges())
    return rescale_positions({node: (float(x), float(y)) for node, (x, y) in positions.items()})


def community_lookup(communities: pd.DataFrame) -> dict[tuple[int, str], int]:
    if communities.empty:
        return {}
    leiden = communities[communities["community_method"] == COMMUNITY_METHOD].copy()
    lookup: dict[tuple[int, str], int] = {}
    for row in leiden.itertuples(index=False):
        lookup[(int(row.window_id), str(row.ticker))] = int(row.community_id)
    return lookup


def metric_value(group: pd.DataFrame, column: str, reducer: str = "mean") -> float | None:
    if column not in group.columns:
        return None
    series = pd.to_numeric(group[column], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    if series.empty:
        return None
    if reducer == "median":
        return finite_or_none(series.median())
    return finite_or_none(series.mean())


def frame_metrics(
    nodes: pd.DataFrame,
    internal_edges: pd.DataFrame,
    community_ids: list[int | None],
) -> dict[str, float | int | None]:
    n_firms = int(len(nodes))
    n_edges = int(len(internal_edges))
    possible_edges = n_firms * (n_firms - 1) / 2
    community_series = pd.Series([community for community in community_ids if community is not None], dtype="float64")
    if community_series.empty:
        community_count = None
        dominant_share = None
    else:
        community_counts = community_series.value_counts()
        community_count = int(len(community_counts))
        dominant_share = finite_or_none(community_counts.iloc[0] / community_counts.sum())

    return {
        "n_firms": n_firms,
        "internal_edges": n_edges,
        "density": finite_or_none(n_edges / possible_edges) if possible_edges else None,
        "mean_abs_corr": finite_or_none(internal_edges["correlation"].abs().mean()) if not internal_edges.empty else None,
        "mean_degree": metric_value(nodes, "degree"),
        "mean_betweenness": metric_value(nodes, "betweenness_centrality"),
        "mean_closeness": metric_value(nodes, "closeness_centrality"),
        "mean_clustering": metric_value(nodes, "clustering"),
        "community_count": community_count,
        "dominant_community_share": dominant_share,
        "median_leverage": metric_value(nodes, "leverage", reducer="median"),
    }


def build_sector_payload(
    sector: str,
    node_metrics: pd.DataFrame,
    edge_list: pd.DataFrame,
    manifest: pd.DataFrame,
    community_by_node: dict[tuple[int, str], int],
) -> dict[str, Any]:
    sector_nodes_all = node_metrics[node_metrics["gics_sector"].map(clean_label) == sector].copy()
    ticker_set = set(sector_nodes_all["ticker"].astype(str))
    sector_edges_all = edge_list[
        edge_list["source"].astype(str).isin(ticker_set) & edge_list["target"].astype(str).isin(ticker_set)
    ].copy()
    positions = stable_sector_layout(sector, sector_nodes_all, sector_edges_all)
    latest_labels = (
        sector_nodes_all.sort_values("end_date")
        .drop_duplicates("ticker", keep="last")
        .set_index("ticker")[["security", "gics_sub_industry"]]
        .fillna("")
        .astype(str)
        .to_dict(orient="index")
    )

    frames: list[dict[str, Any]] = []
    for manifest_row in manifest.sort_values("end_date").itertuples(index=False):
        window_id = int(manifest_row.window_id)
        quarter_nodes = sector_nodes_all[sector_nodes_all["window_id"] == window_id].copy()
        active_tickers = set(quarter_nodes["ticker"].astype(str))
        internal_edges = edge_list[
            (edge_list["window_id"] == window_id)
            & edge_list["source"].astype(str).isin(active_tickers)
            & edge_list["target"].astype(str).isin(active_tickers)
        ].copy()
        community_ids = [community_by_node.get((window_id, str(ticker))) for ticker in quarter_nodes["ticker"]]
        node_rows = []
        for row in quarter_nodes.sort_values("ticker").itertuples(index=False):
            ticker = str(row.ticker)
            label_info = latest_labels.get(ticker, {})
            community_id = community_by_node.get((window_id, ticker))
            node_rows.append(
                {
                    "id": ticker,
                    "name": label_info.get("security", ""),
                    "subIndustry": label_info.get("gics_sub_industry", ""),
                    "degree": finite_or_none(getattr(row, "degree", None), digits=None),
                    "strength": finite_or_none(getattr(row, "strength", None)),
                    "community": community_id,
                }
            )
        edge_rows = [
            {
                "source": str(row.source),
                "target": str(row.target),
                "similarity": finite_or_none(row.similarity),
                "correlation": finite_or_none(row.correlation),
            }
            for row in internal_edges.sort_values(["source", "target"]).itertuples(index=False)
        ]
        frames.append(
            {
                "quarter": str(manifest_row.quarter),
                "endDate": pd.Timestamp(manifest_row.end_date).strftime("%Y-%m-%d"),
                "windowId": window_id,
                "nodes": node_rows,
                "edges": edge_rows,
                "metrics": frame_metrics(quarter_nodes, internal_edges, community_ids),
            }
        )

    return {
        "color": SECTOR_PALETTE.get(sector, SECTOR_PALETTE["Unknown"]),
        "positions": positions,
        "frames": frames,
    }


def build_payload(root: Path, layer: str, window_size: int, default_sector: str) -> dict[str, Any]:
    tables = load_animation_inputs(root)
    if any(tables[name].empty for name in ("edges", "nodes", "manifest")):
        missing = [name for name in ("edges", "nodes", "manifest") if tables[name].empty]
        raise FileNotFoundError(f"Missing required processed tables: {', '.join(missing)}")

    edge_list = tables["edges"]
    node_metrics = tables["nodes"]
    manifest = tables["manifest"]
    communities = tables["communities"]

    edge_list = edge_list[(edge_list["layer"] == layer) & (edge_list["window_size"] == window_size)].copy()
    node_metrics = node_metrics[(node_metrics["layer"] == layer) & (node_metrics["window_size"] == window_size)].copy()
    manifest = manifest[(manifest["layer"] == layer) & (manifest["window_size"] == window_size)].copy()
    communities = communities[(communities["layer"] == layer) & (communities["window_size"] == window_size)].copy()

    if edge_list.empty or node_metrics.empty or manifest.empty:
        raise ValueError(f"No processed data for layer={layer!r}, window_size={window_size}.")

    for frame in (edge_list, node_metrics, communities):
        if frame.empty:
            continue
        for column in ("source", "target", "ticker"):
            if column in frame.columns:
                frame[column] = frame[column].astype(str)
    node_metrics["gics_sector"] = node_metrics["gics_sector"].map(clean_label)

    sectors = sector_order(node_metrics)
    if default_sector not in sectors:
        default_sector = sectors[0]
    community_by_node = community_lookup(communities)

    LOGGER.info("Building HTML payload for %s sectors, %s quarters.", len(sectors), manifest["quarter"].nunique())
    sector_payload = {
        sector: build_sector_payload(sector, node_metrics, edge_list, manifest, community_by_node)
        for sector in sectors
    }
    quarters = (
        manifest.sort_values("end_date")[["quarter", "end_date", "window_id"]]
        .assign(end_date=lambda frame: frame["end_date"].dt.strftime("%Y-%m-%d"))
        .rename(columns={"end_date": "endDate", "window_id": "windowId"})
        .to_dict(orient="records")
    )
    return {
        "meta": {
            "title": "Return-layer GICS sector subgraph evolution",
            "layer": layer,
            "windowSize": window_size,
            "communityMethod": COMMUNITY_METHOD,
            "defaultSector": default_sector,
            "quarters": quarters,
            "crisisSpans": [
                {"label": label, "start": start, "end": end}
                for label, start, end in CRISIS_SPANS
            ],
            "notes": [
                "Subgraphs are induced by GICS sector membership inside the return-layer TMFG network.",
                "Node positions are fixed per sector using an aggregate internal-edge layout across all quarters.",
                "Core/periphery is omitted because the canonical return-layer score is constant in the current processed node metrics.",
            ],
        },
        "metricDefinitions": METRIC_DEFINITIONS,
        "sectors": sector_payload,
    }


def render_html(payload: dict[str, Any]) -> str:
    payload_json = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{payload["meta"]["title"]}</title>
<style>
:root {{
  color-scheme: light;
  --bg: #f6f8fb;
  --surface: #ffffff;
  --surface-2: #eef3f8;
  --ink: #162033;
  --muted: #64748b;
  --faint: #d8e0ea;
  --line: #cbd5e1;
  --accent: #2f6b9a;
  --shadow: 0 18px 45px rgba(15, 23, 42, 0.08);
}}
* {{ box-sizing: border-box; }}
body {{
  margin: 0;
  font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
  background: var(--bg);
  color: var(--ink);
}}
.shell {{
  width: min(1500px, calc(100vw - 40px));
  margin: 0 auto;
  padding: 28px 0 42px;
}}
.topbar {{
  display: grid;
  grid-template-columns: minmax(320px, 1fr) auto;
  gap: 22px;
  align-items: end;
  margin-bottom: 18px;
}}
h1 {{
  margin: 0 0 8px;
  font-size: clamp(24px, 3vw, 38px);
  line-height: 1.02;
  letter-spacing: 0;
}}
.subtitle {{
  margin: 0;
  max-width: 900px;
  color: var(--muted);
  font-size: 14px;
  line-height: 1.5;
}}
.controls {{
  display: grid;
  grid-template-columns: 210px 96px 110px;
  gap: 10px;
  align-items: end;
  justify-content: end;
}}
label {{
  display: grid;
  gap: 5px;
  color: var(--muted);
  font-size: 11px;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.06em;
}}
select, button {{
  height: 38px;
  border: 1px solid var(--line);
  border-radius: 8px;
  background: var(--surface);
  color: var(--ink);
  font: inherit;
}}
select {{ padding: 0 10px; }}
button {{
  cursor: pointer;
  font-weight: 700;
  background: var(--ink);
  color: #fff;
  border-color: var(--ink);
}}
.timeline {{
  display: grid;
  grid-template-columns: 116px 1fr 116px;
  gap: 12px;
  align-items: center;
  padding: 12px 16px;
  margin-bottom: 18px;
  background: var(--surface);
  border: 1px solid var(--line);
  border-radius: 8px;
  box-shadow: var(--shadow);
}}
.quarter-readout {{
  font-size: 13px;
  font-weight: 800;
}}
.date-readout {{
  color: var(--muted);
  font-size: 12px;
  text-align: right;
}}
input[type="range"] {{
  width: 100%;
  accent-color: var(--accent);
}}
.main-grid {{
  display: grid;
  grid-template-columns: minmax(620px, 1fr) 330px;
  gap: 18px;
  align-items: stretch;
}}
.panel {{
  background: var(--surface);
  border: 1px solid var(--line);
  border-radius: 8px;
  box-shadow: var(--shadow);
}}
.network-panel {{
  min-height: 560px;
  padding: 16px;
}}
.panel-heading {{
  display: flex;
  align-items: baseline;
  justify-content: space-between;
  gap: 14px;
  margin-bottom: 8px;
}}
.panel-title {{
  margin: 0;
  font-size: 15px;
  font-weight: 800;
}}
.panel-note {{
  color: var(--muted);
  font-size: 12px;
}}
#networkSvg {{
  width: 100%;
  height: min(68vh, 720px);
  min-height: 500px;
  display: block;
  border-radius: 8px;
  background:
    linear-gradient(90deg, rgba(148, 163, 184, 0.10) 1px, transparent 1px),
    linear-gradient(0deg, rgba(148, 163, 184, 0.10) 1px, transparent 1px),
    #fbfdff;
  background-size: 54px 54px;
}}
.stats-panel {{
  padding: 16px;
  display: flex;
  flex-direction: column;
  gap: 12px;
}}
.sector-chip {{
  display: inline-flex;
  width: fit-content;
  align-items: center;
  gap: 8px;
  padding: 7px 10px;
  border: 1px solid var(--line);
  border-radius: 999px;
  font-size: 12px;
  font-weight: 800;
}}
.chip-dot {{
  width: 10px;
  height: 10px;
  border-radius: 50%;
  background: var(--accent);
}}
.stat-grid {{
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 10px;
}}
.stat {{
  padding: 10px;
  background: var(--surface-2);
  border-radius: 8px;
}}
.stat .value {{
  font-size: 21px;
  font-weight: 850;
  line-height: 1.05;
}}
.stat .label {{
  margin-top: 4px;
  color: var(--muted);
  font-size: 11px;
  line-height: 1.25;
}}
.notes {{
  margin: auto 0 0;
  padding: 12px 0 0 17px;
  color: var(--muted);
  font-size: 12px;
  line-height: 1.45;
}}
.charts {{
  margin-top: 18px;
  display: grid;
  gap: 10px;
}}
.chart-panel {{
  background: var(--surface);
  border: 1px solid var(--line);
  border-radius: 8px;
  box-shadow: var(--shadow);
  padding: 8px 12px 8px 8px;
}}
.chart-svg {{
  width: 100%;
  height: 118px;
  display: block;
}}
.axis text, .metric-label, .metric-value {{
  font-family: inherit;
}}
.metric-label {{
  font-size: 13px;
  font-weight: 800;
  fill: var(--ink);
}}
.metric-description {{
  font-size: 10.5px;
  fill: var(--muted);
}}
.metric-value {{
  font-size: 12px;
  font-weight: 800;
  fill: var(--accent);
}}
.chart-line {{
  fill: none;
  stroke: var(--accent);
  stroke-width: 2.2;
}}
.chart-dot {{
  fill: var(--accent);
  stroke: white;
  stroke-width: 2;
}}
.node-label {{
  font-size: 11px;
  font-weight: 800;
  paint-order: stroke;
  stroke: rgba(255,255,255,0.9);
  stroke-width: 4px;
  fill: #1f2937;
}}
.footer {{
  margin-top: 16px;
  color: var(--muted);
  font-size: 12px;
  line-height: 1.45;
}}
@media (max-width: 980px) {{
  .topbar, .main-grid {{ grid-template-columns: 1fr; }}
  .controls {{ grid-template-columns: 1fr 1fr 1fr; justify-content: stretch; }}
  .timeline {{ grid-template-columns: 88px 1fr 88px; }}
  .network-panel {{ min-height: auto; }}
  #networkSvg {{ height: 560px; }}
}}
</style>
</head>
<body>
<div class="shell">
  <header class="topbar">
    <div>
      <h1>Return-layer sector subgraph evolution</h1>
      <p class="subtitle">Canonical 126-day TMFG networks across 82 quarters. Choose a GICS sector, play the timeline, and read the synchronized metric panels from left to right on the same quarterly axis.</p>
    </div>
    <div class="controls">
      <label>Sector<select id="sectorSelect"></select></label>
      <label>Playback<button id="playButton" type="button">Play</button></label>
      <label>Speed<select id="speedSelect"><option value="1100">Slow</option><option value="700" selected>Medium</option><option value="360">Fast</option></select></label>
    </div>
  </header>

  <div class="timeline">
    <div class="quarter-readout" id="quarterReadout">-</div>
    <input id="frameSlider" type="range" min="0" max="0" value="0" step="1" aria-label="Quarter">
    <div class="date-readout" id="dateReadout">-</div>
  </div>

  <section class="main-grid">
    <article class="panel network-panel">
      <div class="panel-heading">
        <h2 class="panel-title" id="networkTitle">Industry subgraph</h2>
        <div class="panel-note">Fixed layout; active firms and current internal edges update each quarter.</div>
      </div>
      <svg id="networkSvg" viewBox="0 0 1000 650" role="img" aria-label="Animated sector subgraph"></svg>
    </article>

    <aside class="panel stats-panel">
      <div class="sector-chip"><span class="chip-dot" id="sectorDot"></span><span id="sectorChipText">Sector</span></div>
      <div class="stat-grid" id="statGrid"></div>
      <ul class="notes" id="notes"></ul>
    </aside>
  </section>

  <section class="charts" id="charts" aria-label="Aligned time-series indicators"></section>
  <p class="footer">Data source: processed return-layer TMFG network artefacts. Crisis shading follows the thesis figure style: Global Financial Crisis and COVID shock windows.</p>
</div>

<script type="application/json" id="payload">{payload_json}</script>
<script>
const DATA = JSON.parse(document.getElementById("payload").textContent);
const sectors = Object.keys(DATA.sectors);
const state = {{
  sector: DATA.meta.defaultSector || sectors[0],
  frame: 0,
  timer: null
}};
const svgNS = "http://www.w3.org/2000/svg";
const sectorSelect = document.getElementById("sectorSelect");
const playButton = document.getElementById("playButton");
const speedSelect = document.getElementById("speedSelect");
const frameSlider = document.getElementById("frameSlider");
const quarterReadout = document.getElementById("quarterReadout");
const dateReadout = document.getElementById("dateReadout");
const networkTitle = document.getElementById("networkTitle");
const networkSvg = document.getElementById("networkSvg");
const sectorDot = document.getElementById("sectorDot");
const sectorChipText = document.getElementById("sectorChipText");
const statGrid = document.getElementById("statGrid");
const notes = document.getElementById("notes");
const charts = document.getElementById("charts");

for (const sector of sectors) {{
  const option = document.createElement("option");
  option.value = sector;
  option.textContent = sector;
  sectorSelect.appendChild(option);
}}
sectorSelect.value = state.sector;

function sectorData() {{
  return DATA.sectors[state.sector];
}}

function frameData(index = state.frame) {{
  return sectorData().frames[index];
}}

function formatValue(value, format) {{
  if (value === null || value === undefined || Number.isNaN(value)) return "n/a";
  if (format === "integer") return Math.round(value).toLocaleString();
  if (format === "percent") return `${{(value * 100).toFixed(1)}}%`;
  if (format === "scientific") return Number(value).toExponential(2);
  return Number(value).toFixed(3);
}}

function metricSeries(metricKey) {{
  return sectorData().frames.map(frame => frame.metrics[metricKey]);
}}

function finiteValues(values) {{
  return values.filter(value => value !== null && value !== undefined && Number.isFinite(Number(value))).map(Number);
}}

function xFor(index, width, left, right) {{
  const n = sectorData().frames.length;
  if (n <= 1) return left;
  return left + (index / (n - 1)) * (width - left - right);
}}

function yScale(value, min, max, top, bottom) {{
  if (value === null || value === undefined || !Number.isFinite(Number(value))) return null;
  if (max === min) return (top + bottom) / 2;
  return bottom - ((Number(value) - min) / (max - min)) * (bottom - top);
}}

function makeSvgElement(tag, attrs = {{}}, text = null) {{
  const el = document.createElementNS(svgNS, tag);
  for (const [key, value] of Object.entries(attrs)) {{
    if (value !== null && value !== undefined) el.setAttribute(key, value);
  }}
  if (text !== null) el.textContent = text;
  return el;
}}

function crisisRects(width, left, right, top, bottom) {{
  const frames = sectorData().frames;
  const dates = frames.map(frame => new Date(frame.endDate).getTime());
  const minDate = dates[0];
  const maxDate = dates[dates.length - 1];
  const scaleDate = date => {{
    if (maxDate === minDate) return left;
    return left + ((date - minDate) / (maxDate - minDate)) * (width - left - right);
  }};
  return DATA.meta.crisisSpans.map(span => {{
    const start = scaleDate(new Date(span.start).getTime());
    const end = scaleDate(new Date(span.end).getTime());
    return {{ x: Math.max(left, start), width: Math.max(0, Math.min(width - right, end) - Math.max(left, start)), label: span.label }};
  }}).filter(rect => rect.width > 0);
}}

function drawNetwork() {{
  const data = sectorData();
  const frame = frameData();
  const color = data.color || "#2f6b9a";
  networkSvg.innerHTML = "";
  const width = 1000;
  const height = 650;
  const padX = 44;
  const padY = 44;
  const activeIds = new Set(frame.nodes.map(node => node.id));
  const currentDegree = Object.fromEntries(frame.nodes.map(node => [node.id, node.degree || 0]));
  const currentNode = Object.fromEntries(frame.nodes.map(node => [node.id, node]));

  for (const [id, pos] of Object.entries(data.positions)) {{
    const x = padX + pos.x * (width - 2 * padX);
    const y = padY + pos.y * (height - 2 * padY);
    if (!activeIds.has(id)) {{
      networkSvg.appendChild(makeSvgElement("circle", {{
        cx: x, cy: y, r: 2.1, fill: "#cbd5e1", opacity: 0.32
      }}));
    }}
  }}

  for (const edge of frame.edges) {{
    const source = data.positions[edge.source];
    const target = data.positions[edge.target];
    if (!source || !target) continue;
    const corr = Math.abs(Number(edge.correlation || 0));
    const line = makeSvgElement("line", {{
      x1: padX + source.x * (width - 2 * padX),
      y1: padY + source.y * (height - 2 * padY),
      x2: padX + target.x * (width - 2 * padX),
      y2: padY + target.y * (height - 2 * padY),
      stroke: "#334155",
      "stroke-width": (0.45 + corr * 3.2).toFixed(2),
      opacity: Math.min(0.82, 0.18 + corr * 0.95).toFixed(2),
      "stroke-linecap": "round"
    }});
    networkSvg.appendChild(line);
  }}

  for (const node of frame.nodes) {{
    const pos = data.positions[node.id];
    if (!pos) continue;
    const x = padX + pos.x * (width - 2 * padX);
    const y = padY + pos.y * (height - 2 * padY);
    const r = 4.1 + Math.sqrt(Math.max(0, Number(node.degree || 0))) * 1.15;
    const circle = makeSvgElement("circle", {{
      cx: x, cy: y, r: r.toFixed(2),
      fill: color,
      stroke: "#ffffff",
      "stroke-width": 1.2,
      opacity: 0.94
    }});
    const title = document.createElementNS(svgNS, "title");
    title.textContent = `${{node.id}} - ${{node.name || ""}}\\nSub-industry: ${{node.subIndustry || "n/a"}}\\nDegree: ${{node.degree ?? "n/a"}}\\nLeiden community: ${{node.community ?? "n/a"}}`;
    circle.appendChild(title);
    networkSvg.appendChild(circle);
  }}

  const labelNodes = [...frame.nodes]
    .sort((a, b) => Number(b.degree || 0) - Number(a.degree || 0))
    .slice(0, 10);
  for (const node of labelNodes) {{
    const pos = data.positions[node.id];
    if (!pos) continue;
    const x = padX + pos.x * (width - 2 * padX);
    const y = padY + pos.y * (height - 2 * padY);
    networkSvg.appendChild(makeSvgElement("text", {{
      class: "node-label",
      x: x + 8,
      y: y - 8
    }}, node.id));
  }}

  networkTitle.textContent = `${{state.sector}} subgraph`;
}}

function updateStats() {{
  const frame = frameData();
  const metrics = frame.metrics;
  const color = sectorData().color || "#2f6b9a";
  sectorDot.style.background = color;
  sectorChipText.textContent = state.sector;
  quarterReadout.textContent = frame.quarter;
  dateReadout.textContent = frame.endDate;
  frameSlider.value = state.frame;
  statGrid.innerHTML = "";
  const statItems = [
    ["Firms", metrics.n_firms, "integer"],
    ["Internal edges", metrics.internal_edges, "integer"],
    ["Density", metrics.density, "percent"],
    ["Mean |corr|", metrics.mean_abs_corr, "decimal"],
    ["Communities", metrics.community_count, "integer"],
    ["Dominant share", metrics.dominant_community_share, "percent"]
  ];
  for (const [label, value, format] of statItems) {{
    const stat = document.createElement("div");
    stat.className = "stat";
    stat.innerHTML = `<div class="value">${{formatValue(value, format)}}</div><div class="label">${{label}}</div>`;
    statGrid.appendChild(stat);
  }}
  notes.innerHTML = "";
  for (const note of DATA.meta.notes) {{
    const li = document.createElement("li");
    li.textContent = note;
    notes.appendChild(li);
  }}
}}

function drawChart(metric) {{
  const panel = document.createElement("article");
  panel.className = "chart-panel";
  const svg = makeSvgElement("svg", {{ class: "chart-svg", viewBox: "0 0 1200 118", role: "img", "aria-label": metric.label }});
  const width = 1200;
  const height = 118;
  const left = 185;
  const right = 25;
  const top = 20;
  const bottom = 88;
  const values = metricSeries(metric.key);
  const finite = finiteValues(values);
  let min = finite.length ? Math.min(...finite) : 0;
  let max = finite.length ? Math.max(...finite) : 1;
  if (min === max) {{
    const delta = Math.max(Math.abs(min) * 0.08, 0.01);
    min -= delta;
    max += delta;
  }}
  const pad = (max - min) * 0.08;
  min -= pad;
  max += pad;
  for (const rect of crisisRects(width, left, right, top, bottom)) {{
    svg.appendChild(makeSvgElement("rect", {{
      x: rect.x.toFixed(2),
      y: top,
      width: rect.width.toFixed(2),
      height: bottom - top,
      fill: "#b8bec8",
      opacity: 0.23
    }}));
  }}
  svg.appendChild(makeSvgElement("line", {{ x1: left, y1: bottom, x2: width - right, y2: bottom, stroke: "#d8e0ea", "stroke-width": 1 }}));
  svg.appendChild(makeSvgElement("line", {{ x1: left, y1: top, x2: left, y2: bottom, stroke: "#d8e0ea", "stroke-width": 1 }}));
  for (const tick of [min, (min + max) / 2, max]) {{
    const y = yScale(tick, min, max, top, bottom);
    svg.appendChild(makeSvgElement("line", {{ x1: left, y1: y, x2: width - right, y2: y, stroke: "#edf2f7", "stroke-width": 1 }}));
    svg.appendChild(makeSvgElement("text", {{ x: left - 8, y: y + 3, "text-anchor": "end", fill: "#64748b", "font-size": 10 }}, formatValue(tick, metric.format)));
  }}
  const pathParts = [];
  values.forEach((value, index) => {{
    const y = yScale(value, min, max, top, bottom);
    if (y === null) return;
    const x = xFor(index, width, left, right);
    pathParts.push(`${{pathParts.length ? "L" : "M"}} ${{x.toFixed(2)}} ${{y.toFixed(2)}}`);
  }});
  if (pathParts.length) {{
    svg.appendChild(makeSvgElement("path", {{ class: "chart-line", d: pathParts.join(" "), stroke: sectorData().color || "#2f6b9a" }}));
  }}
  const markerX = xFor(state.frame, width, left, right);
  const currentY = yScale(values[state.frame], min, max, top, bottom);
  svg.appendChild(makeSvgElement("line", {{ x1: markerX, y1: top - 4, x2: markerX, y2: bottom + 8, stroke: "#162033", "stroke-width": 1.2, opacity: 0.72 }}));
  if (currentY !== null) {{
    svg.appendChild(makeSvgElement("circle", {{ class: "chart-dot", cx: markerX, cy: currentY, r: 5, fill: sectorData().color || "#2f6b9a" }}));
  }}
  svg.appendChild(makeSvgElement("text", {{ class: "metric-label", x: 0, y: 24 }}, metric.label));
  svg.appendChild(makeSvgElement("text", {{ class: "metric-description", x: 0, y: 43 }}, metric.description));
  svg.appendChild(makeSvgElement("text", {{ class: "metric-value", x: 0, y: 66 }}, formatValue(values[state.frame], metric.format)));
  const frames = sectorData().frames;
  const tickIndexes = [0, Math.floor((frames.length - 1) / 2), frames.length - 1];
  for (const index of tickIndexes) {{
    const x = xFor(index, width, left, right);
    svg.appendChild(makeSvgElement("text", {{ x, y: 108, "text-anchor": index === 0 ? "start" : index === frames.length - 1 ? "end" : "middle", fill: "#64748b", "font-size": 10 }}, frames[index].quarter));
  }}
  svg.addEventListener("click", event => {{
    const rect = svg.getBoundingClientRect();
    const clickX = ((event.clientX - rect.left) / rect.width) * width;
    const usable = width - left - right;
    const idx = Math.round(((clickX - left) / usable) * (frames.length - 1));
    setFrame(Math.max(0, Math.min(frames.length - 1, idx)));
  }});
  panel.appendChild(svg);
  return panel;
}}

function drawCharts() {{
  charts.innerHTML = "";
  for (const metric of DATA.metricDefinitions) {{
    const values = finiteValues(metricSeries(metric.key));
    if (values.length === 0) continue;
    charts.appendChild(drawChart(metric));
  }}
}}

function render() {{
  const frames = sectorData().frames;
  frameSlider.max = Math.max(0, frames.length - 1);
  if (state.frame > frames.length - 1) state.frame = frames.length - 1;
  document.documentElement.style.setProperty("--accent", sectorData().color || "#2f6b9a");
  drawNetwork();
  updateStats();
  drawCharts();
}}

function setFrame(index) {{
  state.frame = index;
  drawNetwork();
  updateStats();
  drawCharts();
}}

function stopPlayback() {{
  if (state.timer) clearInterval(state.timer);
  state.timer = null;
  playButton.textContent = "Play";
}}

function startPlayback() {{
  stopPlayback();
  playButton.textContent = "Pause";
  state.timer = setInterval(() => {{
    const max = sectorData().frames.length - 1;
    setFrame(state.frame >= max ? 0 : state.frame + 1);
  }}, Number(speedSelect.value));
}}

sectorSelect.addEventListener("change", () => {{
  state.sector = sectorSelect.value;
  state.frame = 0;
  stopPlayback();
  render();
}});
frameSlider.addEventListener("input", () => {{
  stopPlayback();
  setFrame(Number(frameSlider.value));
}});
playButton.addEventListener("click", () => {{
  if (state.timer) stopPlayback();
  else startPlayback();
}});
speedSelect.addEventListener("change", () => {{
  if (state.timer) startPlayback();
}});
document.addEventListener("keydown", event => {{
  if (event.code === "Space" && event.target === document.body) {{
    event.preventDefault();
    if (state.timer) stopPlayback();
    else startPlayback();
  }}
  if (event.code === "ArrowRight") setFrame(Math.min(sectorData().frames.length - 1, state.frame + 1));
  if (event.code === "ArrowLeft") setFrame(Math.max(0, state.frame - 1));
}});

render();
</script>
</body>
</html>
"""


def write_html(root: Path, output_path: Path, layer: str, window_size: int, default_sector: str) -> None:
    payload = build_payload(root, layer=layer, window_size=window_size, default_sector=default_sector)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(render_html(payload), encoding="utf-8")
    LOGGER.info("Wrote %s", output_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate a standalone HTML animation for sector subgraph evolution.")
    parser.add_argument("--root", default=".", help="Project root containing data/processed.")
    parser.add_argument("--output", default=f"outputs/{HTML_OUTPUT}", help="HTML output path.")
    parser.add_argument("--layer", default=DEFAULT_LAYER, help="Network layer to animate.")
    parser.add_argument("--window-size", type=int, default=None, help="Rolling window. Defaults to config canonical window.")
    parser.add_argument("--default-sector", default=DEFAULT_SECTOR, help="Sector selected when the page opens.")
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure_logging(args.verbose)
    root = Path(args.root).resolve()
    window_size = int(args.window_size) if args.window_size is not None else canonical_window_from_config(root)
    output_path = Path(args.output)
    if not output_path.is_absolute():
        output_path = root / output_path
    write_html(
        root=root,
        output_path=output_path,
        layer=args.layer,
        window_size=window_size,
        default_sector=args.default_sector,
    )


if __name__ == "__main__":
    main()
