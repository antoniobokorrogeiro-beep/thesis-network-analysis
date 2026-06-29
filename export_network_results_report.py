from pathlib import Path
from io import BytesIO
import base64
import html

import pandas as pd
import matplotlib.pyplot as plt


NETWORK_DIR = Path("data/processed/networks")
METRICS_DIR = Path("data/processed/network_metrics")
DIAG_DIR = Path("data/processed/network_diagnostics")
ALIGNMENT_DIR = Path("data/processed/alignment_metrics")
COMMUNITY_DIR = Path("data/processed/community_metrics")
LEAD_LAG_DIR = Path("data/processed/lead_lag_metrics")
CAUSAL_DIR = Path("data/processed/causal_models")
OUTPUT_DIR = Path("outputs")
OUTPUT_FILE = OUTPUT_DIR / "network_results_report.html"

MAIN_METHOD = "snn_distance"
ROBUSTNESS_METHOD = "knn_distance"
EXCLUDE_UNKNOWN = False
TOP_N_SECTORS = 8
TOP_N_FIRMS = 25


def require_file(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"Missing required file: {path}")


def read_inputs():
    paths = {
        "summary": NETWORK_DIR / "network_summary.csv",
        "manifest": NETWORK_DIR / "network_manifest.csv",
        "nodes": METRICS_DIR / "node_metrics.csv",
        "sectors": METRICS_DIR / "sector_metrics.csv",
        "industries": METRICS_DIR / "industry_metrics.csv",
    }

    for path in paths.values():
        require_file(path)

    data = {name: pd.read_csv(path) for name, path in paths.items()}

    diag_paths = {
        "diagnostics": DIAG_DIR / "network_diagnostics_by_graph.csv",
        "diagnostics_summary": DIAG_DIR / "network_diagnostics_summary.csv",
        "diagnostic_flags": DIAG_DIR / "network_diagnostic_flags.csv",
    }

    for name, path in diag_paths.items():
        data[name] = pd.read_csv(path) if path.exists() else None

    alignment_paths = {
        "graph_alignment": ALIGNMENT_DIR / "graph_alignment_metrics.csv",
        "sector_alignment": ALIGNMENT_DIR / "sector_alignment_temporal_metrics.csv",
        "subindustry_alignment": ALIGNMENT_DIR / "subindustry_alignment_temporal_metrics.csv",
    }

    for name, path in alignment_paths.items():
        data[name] = pd.read_csv(path) if path.exists() else None

    community_paths = {
        "community_stability": COMMUNITY_DIR / "community_stability.csv",
        "community_migration_by_sector": COMMUNITY_DIR / "community_migration_by_sector.csv",
        "community_migration_by_subindustry": COMMUNITY_DIR / "community_migration_by_subindustry.csv",
        "cross_layer_comembership": COMMUNITY_DIR / "cross_layer_comembership.csv",
        "cross_layer_overlap_by_sector": COMMUNITY_DIR / "cross_layer_overlap_by_sector.csv",
    }

    for name, path in community_paths.items():
        data[name] = pd.read_csv(path) if path.exists() else None

    lead_lag_paths = {
        "lead_lag_sector_best": LEAD_LAG_DIR / "lead_lag_sector_best_lags.csv",
        "lead_lag_subindustry_best": LEAD_LAG_DIR / "lead_lag_subindustry_best_lags.csv",
    }

    for name, path in lead_lag_paths.items():
        data[name] = pd.read_csv(path) if path.exists() else None

    causal_paths = {
        "causal_results": CAUSAL_DIR / "causal_panel_results.csv",
        "causal_direction_comparison": CAUSAL_DIR / "causal_direction_comparison.csv",
        "causal_significant": CAUSAL_DIR / "causal_panel_significant_results_fdr10.csv",
    }

    for name, path in causal_paths.items():
        data[name] = pd.read_csv(path) if path.exists() else None

    for df in data.values():
        if isinstance(df, pd.DataFrame) and "quarter" in df.columns:
            df["quarter"] = df["quarter"].astype(str)
            df["quarter_period"] = pd.PeriodIndex(df["quarter"], freq="Q")

    return data


def rounded(df, decimals=4):
    out = df.copy()
    numeric_cols = out.select_dtypes(include="number").columns
    out[numeric_cols] = out[numeric_cols].round(decimals)
    return out


def table_html(df, max_rows=50, index=False):
    shown = df.head(max_rows).copy()
    note = ""
    if len(df) > max_rows:
        note = f"<p class='table-note'>Showing first {max_rows:,} of {len(df):,} rows.</p>"

    return (
        rounded(shown)
        .to_html(index=index, classes="data-table", border=0, escape=True)
        + note
    )


def fig_to_base64(fig):
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("ascii")


def image_html(fig, alt):
    img = fig_to_base64(fig)
    return f"<img src='data:image/png;base64,{img}' alt='{html.escape(alt)}' />"


def line_plot(df, metric, title, ylabel, group_cols=("layer", "method")):
    fig, ax = plt.subplots(figsize=(13, 4.5))

    plot_df = df.sort_values("quarter_period")
    for keys, x in plot_df.groupby(list(group_cols)):
        label = " | ".join(keys) if isinstance(keys, tuple) else str(keys)
        ax.plot(x["quarter"], x[metric], marker="o", markersize=2.5, linewidth=1.3, label=label)

    ax.set_title(title)
    ax.set_xlabel("Quarter")
    ax.set_ylabel(ylabel)
    ax.tick_params(axis="x", rotation=90, labelsize=6)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7)
    return fig


def sector_strength_plot(sectors, layer):
    temp = sectors[
        (sectors["layer"] == layer)
        & (sectors["method"] == MAIN_METHOD)
    ].copy()

    if EXCLUDE_UNKNOWN:
        temp = temp[temp["sector"] != "Unknown"]

    top_sectors = (
        temp.groupby("sector")["avg_strength"]
        .mean()
        .sort_values(ascending=False)
        .head(TOP_N_SECTORS)
        .index
    )

    pivot = (
        temp[temp["sector"].isin(top_sectors)]
        .pivot_table(index="quarter", columns="sector", values="avg_strength")
        .sort_index()
    )

    fig, ax = plt.subplots(figsize=(13, 4.8))
    pivot.plot(ax=ax, linewidth=1.6)
    ax.set_title(f"Top Sector Average Strength Over Time - {layer.upper()}, {MAIN_METHOD}")
    ax.set_xlabel("Quarter")
    ax.set_ylabel("Average Strength")
    ax.tick_params(axis="x", rotation=90, labelsize=6)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7)
    return fig


def sector_bar_plot(sector_rank, layer, quarter):
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.barh(sector_rank["sector"], sector_rank["avg_strength"])
    ax.invert_yaxis()
    ax.set_title(f"Most Connected Sectors - {layer.upper()}, {MAIN_METHOD}, {quarter}")
    ax.set_xlabel("Average Strength")
    ax.set_ylabel("Sector")
    ax.grid(True, axis="x", alpha=0.25)
    return fig


def alignment_line_plot(df, metric, title, ylabel, layer=None):
    plot_df = df.copy()
    if layer is not None:
        plot_df = plot_df[plot_df["layer"] == layer]

    plot_df = plot_df[plot_df["method"] == MAIN_METHOD].sort_values("quarter_period")

    fig, ax = plt.subplots(figsize=(13, 4.8))
    for sector, x in plot_df.groupby("sector"):
        if sector == "Unknown":
            continue
        ax.plot(x["quarter"], x[metric], linewidth=1.3, label=sector)

    ax.set_title(title)
    ax.set_xlabel("Quarter")
    ax.set_ylabel(ylabel)
    ax.tick_params(axis="x", rotation=90, labelsize=6)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7, ncol=2)
    return fig


def section(title, body):
    return f"""
    <section>
      <h2>{html.escape(title)}</h2>
      {body}
    </section>
    """


def main():
    data = read_inputs()

    summary = data["summary"]
    nodes = data["nodes"]
    sectors = data["sectors"]
    industries = data["industries"]
    diagnostics = data["diagnostics"]
    diagnostics_summary = data["diagnostics_summary"]
    diagnostic_flags = data["diagnostic_flags"]
    graph_alignment = data["graph_alignment"]
    sector_alignment = data["sector_alignment"]
    subindustry_alignment = data["subindustry_alignment"]
    community_stability = data["community_stability"]
    community_migration_by_sector = data["community_migration_by_sector"]
    community_migration_by_subindustry = data["community_migration_by_subindustry"]
    cross_layer_comembership = data["cross_layer_comembership"]
    cross_layer_overlap_by_sector = data["cross_layer_overlap_by_sector"]
    lead_lag_sector_best = data["lead_lag_sector_best"]
    lead_lag_subindustry_best = data["lead_lag_subindustry_best"]
    causal_results = data["causal_results"]
    causal_direction_comparison = data["causal_direction_comparison"]
    causal_significant = data["causal_significant"]

    latest_quarter = str(summary["quarter_period"].max())

    sector_main = sectors[sectors["method"] == MAIN_METHOD].copy()
    node_main = nodes[nodes["method"] == MAIN_METHOD].copy()

    if EXCLUDE_UNKNOWN:
        sector_main = sector_main[sector_main["sector"] != "Unknown"]
        node_main = node_main[node_main["sector"] != "Unknown"]

    overview = summary.groupby(["layer", "method"]).agg(
        n_quarters=("quarter", "nunique"),
        avg_nodes=("nodes", "mean"),
        avg_edges=("edges", "mean"),
        avg_density=("density", "mean"),
        avg_components=("components", "mean"),
        avg_clustering=("avg_clustering", "mean"),
    ).reset_index()

    sector_average = sector_main.groupby(["layer", "sector"]).agg(
        avg_strength=("avg_strength", "mean"),
        avg_degree=("avg_degree", "mean"),
        avg_betweenness=("avg_betweenness", "mean"),
        avg_closeness=("avg_closeness_largest_component", "mean"),
    ).reset_index().sort_values(["layer", "avg_strength"], ascending=[True, False])

    returns_vs_pe = sector_average.pivot(index="sector", columns="layer", values="avg_strength").dropna()
    if {"returns", "pe"}.issubset(returns_vs_pe.columns):
        returns_vs_pe["pe_minus_returns"] = returns_vs_pe["pe"] - returns_vs_pe["returns"]
    returns_vs_pe = returns_vs_pe.reset_index().sort_values(
        "pe_minus_returns" if "pe_minus_returns" in returns_vs_pe.columns else "sector",
        ascending=False,
    )

    method_counts = summary.groupby(["layer", "method"])["quarter"].nunique().reset_index(name="quarters")

    sections = []

    sections.append(
        section(
            "Data Loaded",
            f"""
            <p><strong>Main method:</strong> {MAIN_METHOD}</p>
            <p><strong>Latest quarter:</strong> {latest_quarter}</p>
            <ul>
              <li>Network summary rows: {len(summary):,}</li>
              <li>Node metric rows: {len(nodes):,}</li>
              <li>Sector metric rows: {len(sectors):,}</li>
              <li>Industry metric rows: {len(industries):,}</li>
            </ul>
            <h3>Quarter Counts</h3>
            {table_html(method_counts, max_rows=20)}
            """
        )
    )

    diagnostics_body = ""
    if diagnostics_summary is not None:
        diag_cols = [
            "layer", "method", "n_quarters", "avg_nodes", "avg_edges", "avg_density",
            "avg_components", "avg_largest_component_share", "avg_isolates",
            "avg_degree", "avg_clustering", "median_distance", "median_weight",
            "avg_unknown_sector_nodes", "avg_unknown_industry_nodes",
        ]
        diagnostics_body += table_html(diagnostics_summary[diag_cols], max_rows=20)
    else:
        diagnostics_body += "<p>No diagnostics summary file found. Run <code>python diagnose_networks.py</code> to add this section.</p>"

    if diagnostic_flags is not None:
        diagnostics_body += f"<h3>Diagnostic Flags</h3><p>Total flags: {len(diagnostic_flags):,}</p>"
        diagnostics_body += table_html(diagnostic_flags, max_rows=25)

    sections.append(section("Network Diagnostics", diagnostics_body))

    sections.append(
        section(
            "Method Overview",
            f"""
            {table_html(overview, max_rows=20)}
            <div class="figure-grid">
              {image_html(line_plot(summary, "density", "Network Density Over Time", "Density"), "Network density over time")}
              {image_html(line_plot(summary, "edges", "Number of Edges Over Time", "Edges"), "Number of edges over time")}
            </div>
            """
        )
    )

    if diagnostics is not None and "largest_component_share" in diagnostics.columns:
        sections.append(
            section(
                "Connectivity",
                f"""
                <div class="figure-grid">
                  {image_html(line_plot(diagnostics, "components", "Connected Components Over Time", "Components"), "Components over time")}
                  {image_html(line_plot(diagnostics, "largest_component_share", "Largest Component Share Over Time", "Share"), "Largest component share over time")}
                </div>
                """
            )
        )

    main_summary = summary[summary["method"] == MAIN_METHOD]
    sections.append(
        section(
            f"Main Method: {MAIN_METHOD}",
            f"""
            {table_html(main_summary.groupby("layer").agg(
                n_quarters=("quarter", "nunique"),
                avg_nodes=("nodes", "mean"),
                avg_edges=("edges", "mean"),
                avg_density=("density", "mean"),
                avg_components=("components", "mean"),
                avg_clustering=("avg_clustering", "mean"),
            ).reset_index(), max_rows=10)}
            <div class="figure-grid">
              {image_html(line_plot(main_summary, "density", f"Density Over Time - {MAIN_METHOD}", "Density", group_cols=("layer",)), "Main density")}
              {image_html(line_plot(main_summary, "avg_clustering", f"Average Clustering Over Time - {MAIN_METHOD}", "Average Clustering", group_cols=("layer",)), "Main clustering")}
            </div>
            """
        )
    )

    sector_figures = ""
    for layer in ["returns", "pe"]:
        sector_figures += image_html(sector_strength_plot(sectors, layer), f"{layer} sector strength")
    sections.append(
        section(
            "Sector Strength Over Time",
            f"""
            <h3>Average Sector Metrics</h3>
            {table_html(sector_average, max_rows=30)}
            <div class="figure-grid">{sector_figures}</div>
            """
        )
    )

    latest_body = ""
    for layer in ["returns", "pe"]:
        rank = sector_main[
            (sector_main["layer"] == layer)
            & (sector_main["quarter"] == latest_quarter)
        ].sort_values("avg_strength", ascending=False).reset_index(drop=True)

        cols = [
            "sector", "n_nodes", "n_largest_component_nodes", "avg_degree", "avg_strength",
            "avg_clustering", "avg_betweenness", "avg_closeness_largest_component",
        ]
        latest_body += f"<h3>{layer.upper()}</h3>"
        latest_body += table_html(rank[cols], max_rows=20)
        latest_body += image_html(sector_bar_plot(rank, layer, latest_quarter), f"{layer} latest sector rank")
    sections.append(section(f"Latest Quarter Sector Ranking: {latest_quarter}", latest_body))

    firm_body = ""
    for layer in ["returns", "pe"]:
        layer_nodes = node_main[
            (node_main["layer"] == layer)
            & (node_main["quarter"] == latest_quarter)
        ]

        strength_cols = [
            "ticker", "sector", "sub_industry", "raw_layer_value", "normalized_layer_value",
            "degree", "strength", "clustering", "betweenness", "closeness_largest_component",
            "component_size", "in_largest_component",
        ]
        top_strength = layer_nodes.sort_values("strength", ascending=False).reset_index(drop=True)
        top_bridge = layer_nodes.sort_values("betweenness", ascending=False).reset_index(drop=True)

        firm_body += f"<h3>{layer.upper()} - Top Firms by Strength</h3>"
        firm_body += table_html(top_strength[strength_cols], max_rows=TOP_N_FIRMS)
        firm_body += f"<h3>{layer.upper()} - Top Bridge Firms by Betweenness</h3>"
        firm_body += table_html(top_bridge[strength_cols], max_rows=TOP_N_FIRMS)

    sections.append(section(f"Latest Quarter Firm Ranking: {latest_quarter}", firm_body))

    sections.append(
        section(
            "Returns vs PE Sector Comparison",
            f"""
            {table_html(returns_vs_pe, max_rows=30)}
            <p>The returns layer links firms with similar same-quarter returns. The PE layer links firms with similar same-quarter normalized valuation levels.</p>
            """
        )
    )

    robust_sector = sectors[sectors["method"].isin([MAIN_METHOD, ROBUSTNESS_METHOD])].copy()
    if EXCLUDE_UNKNOWN:
        robust_sector = robust_sector[robust_sector["sector"] != "Unknown"]

    robustness = robust_sector.groupby(["layer", "method", "sector"]).agg(
        avg_strength=("avg_strength", "mean"),
        avg_degree=("avg_degree", "mean"),
    ).reset_index()

    robustness_tables = ""
    for layer in ["returns", "pe"]:
        pivot = robustness[robustness["layer"] == layer].pivot(
            index="sector",
            columns="method",
            values="avg_strength",
        ).dropna()
        if MAIN_METHOD in pivot.columns and ROBUSTNESS_METHOD in pivot.columns:
            pivot["difference"] = pivot[MAIN_METHOD] - pivot[ROBUSTNESS_METHOD]
        pivot = pivot.reset_index().sort_values(MAIN_METHOD, ascending=False)
        robustness_tables += f"<h3>{layer.upper()}</h3>{table_html(pivot, max_rows=20)}"

    sections.append(section("Robustness Check", robustness_tables))

    if graph_alignment is not None and sector_alignment is not None:
        graph_alignment_main = graph_alignment[graph_alignment["method"] == MAIN_METHOD].copy()
        graph_cols = [
            "layer", "method", "quarter", "nodes", "edges",
            "same_sector_weight_share", "same_subindustry_weight_share",
            "same_sector_weight_share_qoq_change", "same_subindustry_weight_share_qoq_change",
        ]

        sector_alignment_main = sector_alignment[sector_alignment["method"] == MAIN_METHOD].copy()
        sector_alignment_summary = sector_alignment_main.groupby(["layer", "sector"]).agg(
            avg_nodes=("n_nodes", "mean"),
            avg_sub_industries=("n_sub_industries", "mean"),
            avg_nodes_per_sub_industry=("nodes_per_sub_industry", "mean"),
            avg_strength=("avg_strength", "mean"),
            avg_same_sector_weight_share=("avg_same_sector_weight_share", "mean"),
            avg_same_subindustry_weight_share=("avg_same_subindustry_weight_share", "mean"),
        ).reset_index().sort_values(
            ["layer", "avg_same_subindustry_weight_share"],
            ascending=[True, False],
        )

        alignment_figures = ""
        for layer in ["returns", "pe"]:
            alignment_figures += image_html(
                alignment_line_plot(
                    sector_alignment_main,
                    "avg_same_subindustry_weight_share",
                    f"Sub-Industry Alignment Over Time - {layer.upper()}, {MAIN_METHOD}",
                    "Avg Same Sub-Industry Weight Share",
                    layer=layer,
                ),
                f"{layer} sub-industry alignment",
            )
            alignment_figures += image_html(
                alignment_line_plot(
                    sector_alignment_main,
                    "nodes_per_sub_industry",
                    f"Nodes Per Sub-Industry Over Time - {layer.upper()}, {MAIN_METHOD}",
                    "Nodes Per Sub-Industry",
                    layer=layer,
                ),
                f"{layer} nodes per sub-industry",
            )

        sections.append(
            section(
                "Sector And Sub-Industry Alignment",
                f"""
                <p>Alignment measures how much of a node's weighted neighborhood remains inside its own GICS sector or sub-industry.</p>
                <h3>Graph-Level Alignment</h3>
                {table_html(graph_alignment_main[graph_cols], max_rows=20)}
                <h3>Average Sector Alignment</h3>
                {table_html(sector_alignment_summary, max_rows=40)}
                <div class="figure-grid">{alignment_figures}</div>
                """
            )
        )

    if subindustry_alignment is not None:
        sub_main = subindustry_alignment[subindustry_alignment["method"] == MAIN_METHOD].copy()
        sub_summary = sub_main.groupby(["layer", "sector", "sub_industry"]).agg(
            avg_nodes=("n_nodes", "mean"),
            avg_strength=("avg_strength", "mean"),
            avg_same_sector_weight_share=("avg_same_sector_weight_share", "mean"),
            avg_same_subindustry_weight_share=("avg_same_subindustry_weight_share", "mean"),
        ).reset_index()

        top_aligned = sub_summary.sort_values(
            "avg_same_subindustry_weight_share",
            ascending=False,
        ).head(30)
        least_aligned = sub_summary[
            sub_summary["avg_nodes"] >= 3
        ].sort_values(
            "avg_same_subindustry_weight_share",
            ascending=True,
        ).head(30)

        sections.append(
            section(
                "Sub-Industry Detail",
                f"""
                <h3>Most Aligned Sub-Industries</h3>
                {table_html(top_aligned, max_rows=30)}
                <h3>Least Aligned Sub-Industries With At Least 3 Average Nodes</h3>
                {table_html(least_aligned, max_rows=30)}
                """
            )
        )

    if community_stability is not None:
        stability_summary = community_stability.groupby(["layer", "method"]).agg(
            n_transitions=("quarter_from", "count"),
            avg_pairwise_jaccard=("pairwise_jaccard", "mean"),
            avg_previous_pair_persistence=("previous_pair_persistence", "mean"),
            avg_next_pair_recall=("next_pair_recall", "mean"),
            avg_common_nodes=("common_nodes", "mean"),
        ).reset_index()

        migration_body = ""
        if community_migration_by_sector is not None:
            migration_sector = community_migration_by_sector[
                community_migration_by_sector["method"] == MAIN_METHOD
            ].groupby(["layer", "sector"]).agg(
                avg_migration_rate=("migration_rate", "mean"),
                avg_retained_previous_peer_share=("avg_retained_previous_peer_share", "mean"),
                avg_best_next_jaccard=("avg_best_next_jaccard", "mean"),
                avg_nodes=("n_nodes", "mean"),
            ).reset_index().sort_values(["layer", "avg_migration_rate"], ascending=[True, False])
            migration_body += "<h3>Sector Migration</h3>"
            migration_body += table_html(migration_sector, max_rows=40)

        if community_migration_by_subindustry is not None:
            migration_sub = community_migration_by_subindustry[
                community_migration_by_subindustry["method"] == MAIN_METHOD
            ].groupby(["layer", "sector", "sub_industry"]).agg(
                avg_migration_rate=("migration_rate", "mean"),
                avg_retained_previous_peer_share=("avg_retained_previous_peer_share", "mean"),
                avg_nodes=("n_nodes", "mean"),
            ).reset_index()
            migration_sub = migration_sub[migration_sub["avg_nodes"] >= 3]
            migration_sub = migration_sub.sort_values("avg_migration_rate", ascending=False).head(40)
            migration_body += "<h3>Most Mobile Sub-Industries</h3>"
            migration_body += table_html(migration_sub, max_rows=40)

        sections.append(
            section(
                "Community Stability And Migration",
                f"""
                <p>Community stability is measured by pairwise comembership persistence between adjacent quarters. Migration is measured by whether a node remains in the best-overlap continuation of its previous community.</p>
                <h3>Community Stability</h3>
                {table_html(stability_summary, max_rows=20)}
                {migration_body}
                """
            )
        )

    if cross_layer_comembership is not None or cross_layer_overlap_by_sector is not None:
        cross_body = ""
        if cross_layer_comembership is not None:
            cross_body += "<h3>Graph-Level PE/Return Community Agreement</h3>"
            cross_body += table_html(cross_layer_comembership, max_rows=25)
        if cross_layer_overlap_by_sector is not None:
            cross_sector = cross_layer_overlap_by_sector[
                cross_layer_overlap_by_sector["method"] == MAIN_METHOD
            ].groupby("sector").agg(
                avg_cross_layer_peer_overlap_share=("avg_cross_layer_peer_overlap_share", "mean"),
                avg_return_community_size=("avg_return_community_size", "mean"),
                avg_pe_community_size=("avg_pe_community_size", "mean"),
                avg_nodes=("n_nodes", "mean"),
            ).reset_index().sort_values("avg_cross_layer_peer_overlap_share", ascending=False)
            cross_body += "<h3>Sector-Level PE/Return Community Agreement</h3>"
            cross_body += table_html(cross_sector, max_rows=40)

        sections.append(section("PE vs Return Community Comembership", cross_body))

    if lead_lag_sector_best is not None or lead_lag_subindustry_best is not None:
        lead_lag_body = ""
        if lead_lag_sector_best is not None:
            sector_best = lead_lag_sector_best.sort_values("abs_correlation", ascending=False)
            lead_lag_body += "<h3>Best Sector Lead-Lag Relationships</h3>"
            lead_lag_body += table_html(sector_best, max_rows=40)
        if lead_lag_subindustry_best is not None:
            sub_best = lead_lag_subindustry_best.sort_values("abs_correlation", ascending=False)
            lead_lag_body += "<h3>Best Sub-Industry Lead-Lag Relationships</h3>"
            lead_lag_body += table_html(sub_best, max_rows=40)

        sections.append(
            section(
                "Lead-Lag Analysis",
                f"""
                <p>Positive lags mean return-layer metrics lead PE-layer metrics. Negative lags mean PE-layer metrics lead return-layer metrics. These are exploratory correlations, not causal estimates.</p>
                {lead_lag_body}
                """
            )
        )

    if causal_results is not None:
        causal_body = """
        <p>These models estimate fixed-effects lead-lag relationships of the form future target-layer metric equals current source-layer metric, entity fixed effects, quarter fixed effects, and the current target-layer metric as a lagged-outcome control. They support directional prediction after controls, not full causal identification by themselves.</p>
        """

        model_summary = causal_results.groupby(["group_type", "direction", "status"]).size().reset_index(name="n_models")
        causal_body += "<h3>Model Counts</h3>"
        causal_body += table_html(model_summary, max_rows=30)

        if causal_significant is not None and len(causal_significant):
            sig_cols = [
                "group_type", "metric", "direction", "horizon_quarters", "interpretation",
                "standardized_beta", "std_error", "t_stat", "p_value", "q_value_fdr",
                "adj_r_squared", "n_observations", "n_entities",
            ]
            causal_body += "<h3>FDR 10% Significant Results</h3>"
            causal_body += table_html(
                causal_significant.sort_values(["q_value_fdr", "p_value"])[sig_cols],
                max_rows=40,
            )
        else:
            causal_body += "<p>No FDR 10% significant fixed-effects lead-lag results found.</p>"

        if causal_direction_comparison is not None and len(causal_direction_comparison):
            comp = causal_direction_comparison.copy()
            if "abs_beta_difference" in comp.columns:
                comp = comp.sort_values("abs_beta_difference", key=lambda s: s.abs(), ascending=False)
            causal_body += "<h3>Direction Comparison</h3>"
            causal_body += table_html(comp, max_rows=40)

        sections.append(
            section(
                "Fixed-Effects Directional Models",
                causal_body,
            )
        )

    sections.append(
        section(
            "Recommended Next Steps",
            """
            <ol>
              <li>Use <code>snn_distance</code> as the primary community network and <code>knn_distance</code> as robustness.</li>
              <li>Interpret communities as similarity neighborhoods, not causal economic sectors.</li>
              <li>Use pairwise comembership persistence for community stability because raw community labels are arbitrary across quarters.</li>
              <li>Use sector and sub-industry migration rates to identify GICS groups whose network neighborhoods change most over time.</li>
              <li>Use lead-lag results as screening evidence, then validate the strongest relationships with plots and robustness checks.</li>
            </ol>
            """
        )
    )

    css = """
    <style>
      body {
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
        margin: 32px;
        color: #17202a;
        line-height: 1.45;
      }
      h1, h2, h3 { color: #102a43; }
      h1 { margin-bottom: 4px; }
      section {
        margin: 32px 0 44px;
        padding-bottom: 28px;
        border-bottom: 1px solid #dde5ed;
      }
      code {
        background: #eef2f6;
        padding: 2px 5px;
        border-radius: 4px;
      }
      .data-table {
        border-collapse: collapse;
        width: 100%;
        margin: 12px 0 20px;
        font-size: 13px;
      }
      .data-table th {
        background: #eef2f6;
        text-align: left;
        position: sticky;
        top: 0;
      }
      .data-table th, .data-table td {
        border: 1px solid #d9e2ec;
        padding: 6px 8px;
        vertical-align: top;
      }
      .data-table tr:nth-child(even) { background: #f8fafc; }
      .table-note {
        font-size: 12px;
        color: #5c6f82;
      }
      img {
        width: 100%;
        max-width: 1180px;
        display: block;
        margin: 12px 0 28px;
        border: 1px solid #d9e2ec;
      }
      .figure-grid {
        display: grid;
        grid-template-columns: 1fr;
        gap: 18px;
      }
      .meta {
        color: #52616f;
        margin-top: 0;
      }
    </style>
    """

    body = "\n".join(sections)
    report = f"""
    <!doctype html>
    <html>
    <head>
      <meta charset="utf-8">
      <title>Quarterly Network Results Report</title>
      {css}
    </head>
    <body>
      <h1>Quarterly Network Results Report</h1>
      <p class="meta">Generated from saved network, diagnostic, and metric CSV files.</p>
      {body}
    </body>
    </html>
    """

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_FILE.write_text(report, encoding="utf-8")

    print(f"Saved report to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
