from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pandas as pd


PROCESSED_DIR = Path("data/processed")
NETWORK_DIR = PROCESSED_DIR / "networks"
METRICS_DIR = PROCESSED_DIR / "network_metrics"
ALIGNMENT_DIR = PROCESSED_DIR / "alignment_metrics"
COMMUNITY_DIR = PROCESSED_DIR / "community_metrics"
OUTPUT_DIR = Path("outputs")
FIGURE_DIR = OUTPUT_DIR / "figures"
FIGURE_DATA_DIR = FIGURE_DIR / "data"
OUTPUT_FILE = OUTPUT_DIR / "network_results_report.html"


TABLE_PATHS = {
    "network_manifest": NETWORK_DIR / "network_manifest.csv",
    "edge_list": NETWORK_DIR / "edge_list_temporal.csv",
    "graph_metrics": METRICS_DIR / "graph_metrics_temporal.csv",
    "node_metrics": METRICS_DIR / "node_metrics_temporal.csv",
    "industry_distribution": METRICS_DIR / "industry_metric_distribution.csv",
    "attribute_links": METRICS_DIR / "attribute_topology_links.csv",
    "network_stability": METRICS_DIR / "network_temporal_stability.csv",
    "node_communities": COMMUNITY_DIR / "node_communities_temporal.csv",
    "graph_community": COMMUNITY_DIR / "graph_community_metrics.csv",
    "community_stability": COMMUNITY_DIR / "community_temporal_stability.csv",
    "community_gics_alignment": ALIGNMENT_DIR / "community_gics_alignment.csv",
    "community_industry_composition": ALIGNMENT_DIR / "community_industry_composition.csv",
    "ami_horizon_figure_data": FIGURE_DATA_DIR / "fig01_ami_horizon_through_time.csv",
    "leverage_band_figure_data": FIGURE_DATA_DIR / "fig03_leverage_band_separation.csv",
    "persistence_figure_data": FIGURE_DATA_DIR / "fig05_sector_migration_heatmap.csv",
}

FIGURES = [
    (
        "fig00_filter_comparison_tmfg_mst",
        "Filter Comparison",
        "TMFG versus MST on the return relation at the canonical window.",
    ),
    (
        "fig01_ami_horizon_through_time",
        "Community-GICS AMI By Relation And Horizon",
        "Return and partial-correlation AMI across the 63, 126, and 252 day windows.",
    ),
    (
        "fig02_sector_metric_distributions",
        "Sector Structural Fingerprints",
        "Canonical-window structural metric distributions by GICS sector.",
    ),
    (
        "fig03_leverage_band_separation",
        "Leverage-Band Structural Separation",
        "Per-quarter leverage tercile separation for return and partial networks.",
    ),
    (
        "fig03_leverage_metric_bands_representative",
        "Representative Leverage-Band Metrics",
        "Canonical-window structural metrics by leverage band for a representative quarter.",
    ),
    (
        "fig04_network_snapshots_sector_colored",
        "Network Snapshots",
        "Calm and crisis sector-coloured TMFG snapshots for return and partial relations.",
    ),
    (
        "fig05_sector_migration_heatmap",
        "Community Persistence",
        "Consecutive-quarter community preservation by sector and relation.",
    ),
    (
        "fig06_sector_homophily_through_time",
        "Sector Homophily",
        "Canonical-window within-sector edge concentration for the return relation.",
    ),
]


def read_csv(path: Path) -> pd.DataFrame:
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()
    try:
        frame = pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()
    for column in ("start_date", "end_date", "previous_end_date", "current_end_date"):
        if column in frame.columns:
            frame[column] = pd.to_datetime(frame[column], errors="coerce")
    if "quarter" in frame.columns:
        frame["quarter"] = frame["quarter"].astype(str)
    return frame


def load_tables() -> dict[str, pd.DataFrame]:
    return {name: read_csv(path) for name, path in TABLE_PATHS.items()}


def rounded(frame: pd.DataFrame, decimals: int = 4) -> pd.DataFrame:
    out = frame.copy()
    numeric = out.select_dtypes(include="number").columns
    out[numeric] = out[numeric].round(decimals)
    for column in out.columns:
        if pd.api.types.is_datetime64_any_dtype(out[column]):
            out[column] = out[column].dt.strftime("%Y-%m-%d")
    return out


def table_html(frame: pd.DataFrame, max_rows: int = 20) -> str:
    if frame.empty:
        return "<p class='muted'>No rows available.</p>"
    shown = rounded(frame.head(max_rows))
    note = ""
    if len(frame) > max_rows:
        note = f"<p class='muted'>Showing first {max_rows:,} of {len(frame):,} rows.</p>"
    return shown.to_html(index=False, classes="data-table", border=0, escape=True) + note


def section(title: str, body: str) -> str:
    return f"<section><h2>{title}</h2>{body}</section>"


def available_columns(frame: pd.DataFrame, columns: Iterable[str]) -> list[str]:
    return [column for column in columns if column in frame.columns]


def relation_window_summary(manifest: pd.DataFrame) -> pd.DataFrame:
    if manifest.empty:
        return pd.DataFrame()
    summary = (
        manifest.groupby(["layer", "window_size"], dropna=False)
        .agg(
            n_windows=("window_id", "nunique"),
            first_quarter=("quarter", "first"),
            last_quarter=("quarter", "last"),
            median_nodes=("n_nodes", "median"),
            median_edges=("n_edges", "median"),
        )
        .reset_index()
        .sort_values(["layer", "window_size"])
    )
    return summary


def latest_by_group(frame: pd.DataFrame, group_columns: list[str]) -> pd.DataFrame:
    if frame.empty:
        return pd.DataFrame()
    sort_columns = [column for column in ("end_date", "window_id") if column in frame.columns]
    if not sort_columns:
        return frame
    return frame.sort_values(sort_columns).groupby(group_columns, dropna=False).tail(1).reset_index(drop=True)


def figure_html(stem: str, title: str, description: str) -> str:
    image_path = FIGURE_DIR / f"{stem}.png"
    if not image_path.exists():
        image_path = FIGURE_DIR / f"{stem}.svg"
    if not image_path.exists():
        return section(title, f"<p class='muted'>Figure not generated yet: <code>{stem}</code>.</p>")
    relative = image_path.relative_to(OUTPUT_DIR)
    return section(
        title,
        f"""
        <p>{description}</p>
        <figure>
          <img src="{relative.as_posix()}" alt="{title}" />
        </figure>
        """,
    )


def report_sections(tables: dict[str, pd.DataFrame]) -> list[str]:
    sections: list[str] = []

    manifest = tables["network_manifest"]
    sections.append(
        section(
            "Relation And Window Coverage",
            table_html(relation_window_summary(manifest), max_rows=12),
        )
    )

    graph_metrics = latest_by_group(tables["graph_metrics"], ["layer", "window_size"])
    graph_columns = available_columns(
        graph_metrics,
        [
            "layer",
            "window_size",
            "quarter",
            "n_nodes",
            "n_edges",
            "density",
            "avg_degree",
            "avg_strength",
            "avg_clustering",
            "largest_component_share",
        ],
    )
    sections.append(section("Latest Graph Metrics", table_html(graph_metrics[graph_columns], max_rows=20)))

    alignment = latest_by_group(tables["community_gics_alignment"], ["layer", "window_size", "community_method"])
    alignment_columns = available_columns(
        alignment,
        [
            "layer",
            "window_size",
            "community_method",
            "quarter",
            "purity",
            "nmi",
            "ari",
            "n_communities",
            "n_nodes",
            "mean_leverage",
        ],
    )
    sections.append(section("Latest Community-GICS Alignment", table_html(alignment[alignment_columns], max_rows=24)))

    ami = tables["ami_horizon_figure_data"]
    if not ami.empty:
        ami_summary = (
            ami.groupby(["layer", "window_size"], dropna=False)["community_gics_ami"]
            .agg(mean_ami="mean", median_ami="median", min_ami="min", max_ami="max")
            .reset_index()
            .sort_values(["layer", "window_size"])
        )
        sections.append(section("AMI Horizon Summary", table_html(ami_summary, max_rows=12)))

    leverage = tables["leverage_band_figure_data"]
    if not leverage.empty:
        leverage_summary = (
            leverage.groupby(["layer", "scope", "metric_label"], dropna=False)["effect_size"]
            .median()
            .reset_index(name="median_effect_size")
            .sort_values(["scope", "metric_label", "layer"])
        )
        sections.append(section("Leverage Structural Summary", table_html(leverage_summary, max_rows=36)))

    for stem, title, description in FIGURES:
        sections.append(figure_html(stem, title, description))

    return sections


def render_html(sections: list[str]) -> str:
    css = """
    <style>
      body {
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
        margin: 32px;
        color: #17202a;
        line-height: 1.45;
      }
      h1, h2 { color: #102a43; }
      section {
        border-top: 1px solid #d9e2ec;
        padding-top: 20px;
        margin-top: 24px;
      }
      .muted { color: #66788a; }
      .data-table {
        border-collapse: collapse;
        font-size: 12px;
        width: 100%;
      }
      .data-table th, .data-table td {
        border-bottom: 1px solid #edf2f7;
        padding: 6px 8px;
        text-align: left;
      }
      .data-table th {
        background: #f5f7fa;
      }
      img {
        max-width: 100%;
        height: auto;
        border: 1px solid #d9e2ec;
      }
      code {
        background: #f5f7fa;
        padding: 2px 4px;
      }
    </style>
    """
    return f"""
    <!doctype html>
    <html>
    <head>
      <meta charset="utf-8" />
      <title>TMFG Network Results Report</title>
      {css}
    </head>
    <body>
      <h1>TMFG Network Results Report</h1>
      <p class="muted">Return and partial-correlation relations, canonical-window auxiliary analyses, and all-window AMI comparison.</p>
      {''.join(sections)}
    </body>
    </html>
    """


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    tables = load_tables()
    OUTPUT_FILE.write_text(render_html(report_sections(tables)), encoding="utf-8")
    print(f"Wrote {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
