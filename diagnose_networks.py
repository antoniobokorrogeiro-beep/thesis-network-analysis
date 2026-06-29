from pathlib import Path
import math
import pickle

import pandas as pd
import networkx as nx


NETWORK_DIR = Path("data/processed/networks")
OUT_DIR = Path("data/processed/network_diagnostics")
MANIFEST_PATH = NETWORK_DIR / "network_manifest.csv"
SUMMARY_PATH = NETWORK_DIR / "network_summary.csv"

EXPECTED_QUARTERS = 84
EXPECTED_METHODS = {
    "knn_distance",
    "snn_distance",
    "mutual_knn_distance",
    "adaptive_threshold_distance",
}
EXPECTED_LAYERS = {"returns", "pe"}


def load_graph(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def edge_attr_stats(G, attr):
    values = []
    missing = 0
    non_finite = 0

    for _, _, attrs in G.edges(data=True):
        value = attrs.get(attr)
        if value is None:
            missing += 1
            continue

        try:
            value = float(value)
        except (TypeError, ValueError):
            non_finite += 1
            continue

        if not math.isfinite(value):
            non_finite += 1
            continue

        values.append(value)

    if not values:
        return {
            f"{attr}_missing_edges": missing,
            f"{attr}_non_finite_edges": non_finite,
            f"{attr}_min": None,
            f"{attr}_median": None,
            f"{attr}_max": None,
            f"{attr}_zero_or_negative_edges": None,
        }

    s = pd.Series(values)
    return {
        f"{attr}_missing_edges": missing,
        f"{attr}_non_finite_edges": non_finite,
        f"{attr}_min": s.min(),
        f"{attr}_median": s.median(),
        f"{attr}_max": s.max(),
        f"{attr}_zero_or_negative_edges": int((s <= 0).sum()),
    }


def node_attr_missing_count(G, attr):
    missing = 0
    unknown = 0

    for _, attrs in G.nodes(data=True):
        value = attrs.get(attr)
        if value is None or pd.isna(value) or str(value).strip() == "":
            missing += 1
        elif str(value).strip().lower() == "unknown":
            unknown += 1

    return missing, unknown


def diagnose_graph(row):
    G = load_graph(row["pickle_path"])

    n = G.number_of_nodes()
    m = G.number_of_edges()
    degrees = dict(G.degree())
    degree_values = pd.Series(degrees.values(), dtype="float64") if degrees else pd.Series(dtype="float64")

    sector_missing, sector_unknown = node_attr_missing_count(G, "sector")
    industry_missing, industry_unknown = node_attr_missing_count(G, "sub_industry")
    normalized_missing, _ = node_attr_missing_count(G, "normalized_layer_value")

    components = list(nx.connected_components(G)) if n else []
    largest_component = max((len(c) for c in components), default=0)

    out = {
        "layer": row["layer"],
        "method": row["method"],
        "quarter": row["quarter"],
        "graph_file_exists": Path(row["pickle_path"]).exists(),
        "nodes": n,
        "edges": m,
        "density": nx.density(G) if n > 1 else 0.0,
        "components": len(components),
        "largest_component_nodes": largest_component,
        "largest_component_share": largest_component / n if n else 0.0,
        "isolates": nx.number_of_isolates(G) if n else 0,
        "avg_degree": degree_values.mean() if len(degree_values) else 0.0,
        "median_degree": degree_values.median() if len(degree_values) else 0.0,
        "min_degree": degree_values.min() if len(degree_values) else 0.0,
        "max_degree": degree_values.max() if len(degree_values) else 0.0,
        "avg_clustering": nx.average_clustering(G, weight="weight") if m else 0.0,
        "sector_missing_nodes": sector_missing,
        "sector_unknown_nodes": sector_unknown,
        "sub_industry_missing_nodes": industry_missing,
        "sub_industry_unknown_nodes": industry_unknown,
        "normalized_value_missing_nodes": normalized_missing,
    }

    out.update(edge_attr_stats(G, "distance"))
    out.update(edge_attr_stats(G, "weight"))

    return out


def flag_issues(diagnostics):
    flags = []

    for _, row in diagnostics.iterrows():
        label = f"{row['layer']} | {row['method']} | {row['quarter']}"

        if row["nodes"] == 0:
            flags.append((label, "Graph has zero nodes."))

        if row["edges"] == 0:
            flags.append((label, "Graph has zero edges."))

        if row["density"] > 0.10:
            flags.append((label, f"Density is high ({row['density']:.4f}); graph may be too dense."))

        if row["largest_component_share"] < 0.80:
            flags.append((label, f"Largest component share is low ({row['largest_component_share']:.2%})."))

        if row["isolates"] > 0:
            flags.append((label, f"Graph has {int(row['isolates'])} isolates."))

        if row["distance_missing_edges"] > 0:
            flags.append((label, f"{int(row['distance_missing_edges'])} edges are missing distance."))

        if row["distance_zero_or_negative_edges"] > 0:
            flags.append((label, f"{int(row['distance_zero_or_negative_edges'])} edges have zero/negative distance."))

        if row["weight_missing_edges"] > 0:
            flags.append((label, f"{int(row['weight_missing_edges'])} edges are missing weight."))

        if row["weight_min"] is not None and row["weight_min"] < 0:
            flags.append((label, f"Minimum weight is negative ({row['weight_min']})."))

        if row["weight_max"] is not None and row["weight_max"] > 1:
            flags.append((label, f"Maximum weight is above 1 ({row['weight_max']})."))

        if row["normalized_value_missing_nodes"] > 0:
            flags.append((label, f"{int(row['normalized_value_missing_nodes'])} nodes are missing normalized values."))

    return pd.DataFrame(flags, columns=["graph", "issue"])


def main():
    if not MANIFEST_PATH.exists():
        raise FileNotFoundError("network_manifest.csv not found. Run build_quarterly_networks.py first.")

    manifest = pd.read_csv(MANIFEST_PATH)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Manifest method counts:")
    print(manifest.groupby(["layer", "method"]).size())

    actual_layers = set(manifest["layer"])
    actual_methods = set(manifest["method"])
    if actual_layers != EXPECTED_LAYERS:
        print(f"Warning: expected layers {EXPECTED_LAYERS}, found {actual_layers}")
    if actual_methods != EXPECTED_METHODS:
        print(f"Warning: expected methods {EXPECTED_METHODS}, found {actual_methods}")

    quarter_counts = manifest.groupby(["layer", "method"])["quarter"].nunique()
    bad_counts = quarter_counts[quarter_counts != EXPECTED_QUARTERS]
    if len(bad_counts):
        print("Warning: unexpected quarter counts:")
        print(bad_counts)

    missing_files = manifest[~manifest["pickle_path"].map(lambda p: Path(p).exists())]
    if len(missing_files):
        print(f"Warning: {len(missing_files)} graph files are missing.")
        missing_files.to_csv(OUT_DIR / "missing_graph_files.csv", index=False)

    rows = []
    for i, row in manifest.iterrows():
        if i % 25 == 0:
            print(f"Diagnosing graph {i + 1}/{len(manifest)}")
        rows.append(diagnose_graph(row))

    diagnostics = pd.DataFrame(rows)
    diagnostics.to_csv(OUT_DIR / "network_diagnostics_by_graph.csv", index=False)

    summary = (
        diagnostics.groupby(["layer", "method"])
        .agg(
            n_quarters=("quarter", "nunique"),
            avg_nodes=("nodes", "mean"),
            avg_edges=("edges", "mean"),
            avg_density=("density", "mean"),
            min_density=("density", "min"),
            max_density=("density", "max"),
            avg_components=("components", "mean"),
            avg_largest_component_share=("largest_component_share", "mean"),
            avg_isolates=("isolates", "mean"),
            avg_degree=("avg_degree", "mean"),
            median_degree=("median_degree", "median"),
            avg_clustering=("avg_clustering", "mean"),
            min_distance=("distance_min", "min"),
            median_distance=("distance_median", "median"),
            max_distance=("distance_max", "max"),
            min_weight=("weight_min", "min"),
            median_weight=("weight_median", "median"),
            max_weight=("weight_max", "max"),
            avg_unknown_sector_nodes=("sector_unknown_nodes", "mean"),
            avg_unknown_industry_nodes=("sub_industry_unknown_nodes", "mean"),
        )
        .reset_index()
    )
    summary.to_csv(OUT_DIR / "network_diagnostics_summary.csv", index=False)

    flags = flag_issues(diagnostics)
    flags.to_csv(OUT_DIR / "network_diagnostic_flags.csv", index=False)

    print("\nDiagnostics summary:")
    print(summary.round(4).to_string(index=False))

    if len(flags):
        print(f"\nFlags found: {len(flags)}")
        print(flags.head(20).to_string(index=False))
    else:
        print("\nNo major diagnostic flags found.")

    print("\nSaved:")
    print(OUT_DIR / "network_diagnostics_by_graph.csv")
    print(OUT_DIR / "network_diagnostics_summary.csv")
    print(OUT_DIR / "network_diagnostic_flags.csv")


if __name__ == "__main__":
    main()
