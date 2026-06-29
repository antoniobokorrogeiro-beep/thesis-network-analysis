from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import mannwhitneyu, ttest_ind

from generate_thesis_figures import canonical_window_from_config, clean_label, read_csv_safe
from src.figure_style import SECTOR_PALETTE, apply_thesis_style, shade_crises


LOGGER = logging.getLogger("generate_migrant_winners_test")
DEFAULT_LAYER = "return"
DEFAULT_METHOD = "leiden"
DEFAULT_OUTPUT_DIR = "outputs/migrant_winners"
DEFAULT_MIN_COMMUNITY_SIZE = 8
DEFAULT_TOP_QUANTILE = 1 / 3
DEFAULT_MIN_RETURN_OBS = 20


def configure_logging(verbose: bool = False) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    logging.getLogger("matplotlib").setLevel(logging.WARNING)
    logging.getLogger("fontTools").setLevel(logging.WARNING)


def load_tables(root: Path) -> dict[str, pd.DataFrame]:
    processed = root / "data" / "processed"
    raw = root / "data" / "raw"
    return {
        "manifest": read_csv_safe(
            processed / "networks" / "network_manifest.csv",
            parse_dates=["start_date", "end_date"],
        ),
        "node_metrics": read_csv_safe(
            processed / "network_metrics" / "node_metrics_temporal.csv",
            parse_dates=["start_date", "end_date"],
        ),
        "node_communities": read_csv_safe(
            processed / "community_metrics" / "node_communities_temporal.csv",
            parse_dates=["start_date", "end_date"],
        ),
        "daily_returns": read_csv_safe(
            raw / "all_price_chunks_and_rescue.csv",
            parse_dates=["date"],
        ),
    }


def filter_core_tables(
    tables: dict[str, pd.DataFrame],
    layer: str,
    window_size: int,
    community_method: str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    manifest = tables["manifest"]
    node_metrics = tables["node_metrics"]
    node_communities = tables["node_communities"]
    daily_returns = tables["daily_returns"]

    missing = [
        name
        for name, frame in {
            "manifest": manifest,
            "node_metrics": node_metrics,
            "node_communities": node_communities,
            "daily_returns": daily_returns,
        }.items()
        if frame.empty
    ]
    if missing:
        raise RuntimeError(f"Missing required tables: {missing}")

    manifest = manifest[(manifest["layer"] == layer) & (manifest["window_size"] == window_size)].copy()
    node_metrics = node_metrics[(node_metrics["layer"] == layer) & (node_metrics["window_size"] == window_size)].copy()
    node_communities = node_communities[
        (node_communities["layer"] == layer)
        & (node_communities["window_size"] == window_size)
        & (node_communities["community_method"] == community_method)
    ].copy()
    if manifest.empty or node_metrics.empty or node_communities.empty:
        raise RuntimeError(f"No {layer}/{window_size}/{community_method} processed data found.")

    for frame in (node_metrics, node_communities, daily_returns):
        if "ticker" in frame.columns:
            frame["ticker"] = frame["ticker"].astype(str)
    node_metrics["gics_sector"] = node_metrics["gics_sector"].map(clean_label)
    return manifest.sort_values("end_date"), node_metrics, node_communities, daily_returns


def build_return_cumulants(daily_returns: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    required = {"ticker", "date", "return_daily"}
    missing = required.difference(daily_returns.columns)
    if missing:
        raise ValueError(f"Daily return table missing columns: {sorted(missing)}")
    daily = daily_returns[["ticker", "date", "return_daily"]].copy()
    daily["return_daily"] = pd.to_numeric(daily["return_daily"], errors="coerce")
    daily = daily.dropna(subset=["ticker", "date", "return_daily"])
    daily = daily[daily["return_daily"] > -1.0]
    pivot = (
        daily.pivot_table(index="date", columns="ticker", values="return_daily", aggfunc="mean")
        .sort_index()
        .astype(float)
    )
    log_returns = np.log1p(pivot)
    log_cumsum = log_returns.fillna(0.0).cumsum()
    count_cumsum = log_returns.notna().astype(int).cumsum()
    return log_cumsum, count_cumsum


def interval_values(
    cumulant: pd.DataFrame,
    start: pd.Timestamp,
    end: pd.Timestamp,
    *,
    include_start: bool,
) -> pd.Series:
    dates = cumulant.index
    if len(dates) == 0 or pd.isna(start) or pd.isna(end) or end <= start:
        return pd.Series(dtype=float)
    end_pos = dates.searchsorted(pd.Timestamp(end), side="right") - 1
    start_side = "left" if include_start else "right"
    start_pos = dates.searchsorted(pd.Timestamp(start), side=start_side) - 1
    if end_pos < 0 or end_pos <= start_pos:
        return pd.Series(index=cumulant.columns, dtype=float)
    end_values = cumulant.iloc[end_pos]
    if start_pos < 0:
        return end_values.copy()
    return end_values - cumulant.iloc[start_pos]


def interval_returns(
    log_cumsum: pd.DataFrame,
    count_cumsum: pd.DataFrame,
    start: pd.Timestamp,
    end: pd.Timestamp,
    *,
    include_start: bool,
    min_observations: int,
) -> pd.Series:
    log_sum = interval_values(log_cumsum, start, end, include_start=include_start)
    counts = interval_values(count_cumsum, start, end, include_start=include_start)
    returns = np.expm1(log_sum)
    returns[counts < min_observations] = np.nan
    return returns


def community_stats(
    node_frame: pd.DataFrame,
    trailing_returns: pd.Series,
    top_quantile: float,
    min_community_size: int,
) -> pd.DataFrame:
    merged = node_frame.copy()
    merged["trailing_return"] = merged["ticker"].map(trailing_returns)

    rows: list[dict[str, Any]] = []
    for community_id, group in merged.groupby("community_id", dropna=False):
        sectors = group["gics_sector"].replace("", np.nan).dropna()
        if sectors.empty:
            dominant_sector = "Unknown"
            dominant_n = 0
        else:
            counts = sectors.value_counts()
            dominant_sector = str(counts.index[0])
            dominant_n = int(counts.iloc[0])
        size = int(len(group))
        rows.append(
            {
                "community_id": int(community_id),
                "community_size": size,
                "community_dominant_sector": dominant_sector,
                "community_dominant_n": dominant_n,
                "community_dominant_share": dominant_n / size if size else np.nan,
                "community_trailing_return": pd.to_numeric(group["trailing_return"], errors="coerce").mean(),
                "community_trailing_median_return": pd.to_numeric(group["trailing_return"], errors="coerce").median(),
                "community_return_coverage": int(pd.to_numeric(group["trailing_return"], errors="coerce").notna().sum()),
            }
        )
    stats = pd.DataFrame(rows)
    stats["eligible_for_momentum_rank"] = stats["community_size"] >= min_community_size
    eligible = stats[stats["eligible_for_momentum_rank"] & stats["community_trailing_return"].notna()].copy()
    stats["community_momentum_rank"] = np.nan
    stats["high_momentum_community"] = False
    if not eligible.empty:
        ranks = eligible["community_trailing_return"].rank(method="average", pct=True)
        threshold = 1.0 - top_quantile
        stats.loc[eligible.index, "community_momentum_rank"] = ranks
        stats.loc[eligible.index, "high_momentum_community"] = ranks >= threshold
    return stats


def build_panel(
    manifest: pd.DataFrame,
    node_metrics: pd.DataFrame,
    node_communities: pd.DataFrame,
    log_cumsum: pd.DataFrame,
    count_cumsum: pd.DataFrame,
    top_quantile: float,
    min_community_size: int,
    min_return_observations: int,
) -> pd.DataFrame:
    manifest = manifest.sort_values("end_date").reset_index(drop=True)
    next_dates = manifest[["window_id", "end_date"]].copy()
    next_dates["next_end_date"] = manifest["end_date"].shift(-1)
    next_end_lookup = next_dates.set_index("window_id")["next_end_date"].to_dict()

    rows: list[pd.DataFrame] = []
    for manifest_row in manifest.itertuples(index=False):
        window_id = int(manifest_row.window_id)
        quarter_nodes = node_metrics[node_metrics["window_id"] == window_id].copy()
        quarter_communities = node_communities[node_communities["window_id"] == window_id].copy()
        if quarter_nodes.empty or quarter_communities.empty:
            continue
        quarter_nodes = quarter_nodes.merge(
            quarter_communities[["ticker", "community_id"]],
            on="ticker",
            how="inner",
        )
        trailing = interval_returns(
            log_cumsum,
            count_cumsum,
            pd.Timestamp(manifest_row.start_date),
            pd.Timestamp(manifest_row.end_date),
            include_start=True,
            min_observations=min_return_observations,
        )
        next_end = next_end_lookup.get(window_id)
        if pd.isna(next_end):
            forward = pd.Series(dtype=float)
        else:
            forward = interval_returns(
                log_cumsum,
                count_cumsum,
                pd.Timestamp(manifest_row.end_date),
                pd.Timestamp(next_end),
                include_start=False,
                min_observations=min_return_observations,
            )

        stats = community_stats(quarter_nodes, trailing, top_quantile, min_community_size)
        frame = quarter_nodes.merge(stats, on="community_id", how="left")
        frame["trailing_return"] = frame["ticker"].map(trailing)
        frame["forward_return"] = frame["ticker"].map(forward)
        frame["universe_forward_return"] = pd.to_numeric(frame["forward_return"], errors="coerce").mean()
        frame["forward_excess_return"] = frame["forward_return"] - frame["universe_forward_return"]
        frame["next_end_date"] = next_end
        rows.append(frame)

    if not rows:
        return pd.DataFrame()
    panel = pd.concat(rows, ignore_index=True)
    panel = panel.sort_values(["ticker", "end_date"]).reset_index(drop=True)
    panel["previous_network_sector"] = panel.groupby("ticker")["community_dominant_sector"].shift(1)
    panel["previous_community_id"] = panel.groupby("ticker")["community_id"].shift(1)
    panel["network_sector_migration"] = (
        panel["previous_network_sector"].notna()
        & panel["community_dominant_sector"].notna()
        & (panel["community_dominant_sector"] != panel["previous_network_sector"])
    )
    panel["taxonomic_mismatch"] = (
        panel["gics_sector"].notna()
        & panel["community_dominant_sector"].notna()
        & (panel["gics_sector"] != panel["community_dominant_sector"])
    )
    panel["migrant_winner_signal"] = (
        panel["network_sector_migration"]
        & panel["taxonomic_mismatch"]
        & panel["high_momentum_community"]
        & panel["forward_return"].notna()
    )
    panel["signal_group"] = np.select(
        [
            panel["migrant_winner_signal"],
            panel["network_sector_migration"] & panel["taxonomic_mismatch"],
            panel["network_sector_migration"],
            panel["high_momentum_community"],
        ],
        [
            "Migrant winners",
            "Other taxonomic migrants",
            "Other network migrants",
            "High-momentum non-migrants",
        ],
        default="Other firm-quarters",
    )
    return panel


def cliffs_delta(treated: pd.Series, control: pd.Series) -> float:
    x = pd.to_numeric(treated, errors="coerce").dropna().to_numpy()
    y = pd.to_numeric(control, errors="coerce").dropna().to_numpy()
    if len(x) == 0 or len(y) == 0:
        return np.nan
    differences = np.sign(x[:, None] - y[None, :])
    return float(differences.mean())


def test_summary(panel: pd.DataFrame) -> pd.DataFrame:
    outcomes = ["forward_return", "forward_excess_return"]
    rows: list[dict[str, Any]] = []
    treated_mask = panel["migrant_winner_signal"] & panel["forward_return"].notna()
    for outcome in outcomes:
        treated = pd.to_numeric(panel.loc[treated_mask, outcome], errors="coerce").dropna()
        control = pd.to_numeric(panel.loc[~treated_mask, outcome], errors="coerce").dropna()
        if treated.empty or control.empty:
            continue
        try:
            t_stat, t_p = ttest_ind(treated, control, equal_var=False, nan_policy="omit")
        except ValueError:
            t_stat, t_p = np.nan, np.nan
        try:
            mw_stat, mw_p = mannwhitneyu(treated, control, alternative="two-sided")
        except ValueError:
            mw_stat, mw_p = np.nan, np.nan
        rows.append(
            {
                "outcome": outcome,
                "treated_n": int(len(treated)),
                "control_n": int(len(control)),
                "treated_mean": float(treated.mean()),
                "control_mean": float(control.mean()),
                "mean_spread": float(treated.mean() - control.mean()),
                "treated_median": float(treated.median()),
                "control_median": float(control.median()),
                "median_spread": float(treated.median() - control.median()),
                "treated_hit_rate": float((treated > 0).mean()),
                "control_hit_rate": float((control > 0).mean()),
                "welch_t": float(t_stat),
                "welch_p": float(t_p),
                "mann_whitney_u": float(mw_stat),
                "mann_whitney_p": float(mw_p),
                "cliffs_delta": cliffs_delta(treated, control),
            }
        )
    return pd.DataFrame(rows)


def quarter_summary(panel: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for keys, group in panel.dropna(subset=["forward_return"]).groupby(["window_id", "quarter", "end_date"], dropna=False):
        window_id, quarter, end_date = keys
        treated = group[group["migrant_winner_signal"]]
        control = group[~group["migrant_winner_signal"]]
        rows.append(
            {
                "window_id": int(window_id),
                "quarter": quarter,
                "end_date": pd.Timestamp(end_date),
                "n_firms": int(len(group)),
                "n_migrant_winners": int(len(treated)),
                "migrant_winner_share": float(len(treated) / len(group)) if len(group) else np.nan,
                "migrant_winner_forward_excess_mean": float(treated["forward_excess_return"].mean()) if not treated.empty else np.nan,
                "control_forward_excess_mean": float(control["forward_excess_return"].mean()) if not control.empty else np.nan,
                "long_short_excess_spread": (
                    float(treated["forward_excess_return"].mean() - control["forward_excess_return"].mean())
                    if not treated.empty and not control.empty
                    else np.nan
                ),
                "migrant_winner_hit_rate": float((treated["forward_excess_return"] > 0).mean()) if not treated.empty else np.nan,
                "control_hit_rate": float((control["forward_excess_return"] > 0).mean()) if not control.empty else np.nan,
            }
        )
    return pd.DataFrame(rows).sort_values("end_date")


def transition_summary(panel: pd.DataFrame) -> pd.DataFrame:
    treated = panel[panel["migrant_winner_signal"]].copy()
    if treated.empty:
        return pd.DataFrame()
    return (
        treated.groupby(["gics_sector", "community_dominant_sector"], dropna=False)
        .agg(
            n=("ticker", "count"),
            mean_forward_excess=("forward_excess_return", "mean"),
            median_forward_excess=("forward_excess_return", "median"),
            hit_rate=("forward_excess_return", lambda values: float((pd.to_numeric(values, errors="coerce") > 0).mean())),
        )
        .reset_index()
        .sort_values(["n", "mean_forward_excess"], ascending=[False, False])
    )


def save_figure(fig: plt.Figure, output_dir: Path, stem: str) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / f"{stem}.png", bbox_inches="tight", dpi=250)
    fig.savefig(output_dir / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(output_dir / f"{stem}.svg", bbox_inches="tight")
    plt.close(fig)


def plot_forward_distributions(panel: pd.DataFrame, output_dir: Path) -> None:
    plot_data = panel.dropna(subset=["forward_excess_return"]).copy()
    order = [
        "Migrant winners",
        "Other taxonomic migrants",
        "Other network migrants",
        "High-momentum non-migrants",
        "Other firm-quarters",
    ]
    plot_data["signal_group"] = pd.Categorical(plot_data["signal_group"], categories=order, ordered=True)
    lower, upper = plot_data["forward_excess_return"].quantile([0.01, 0.99])
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    sns.boxplot(
        data=plot_data,
        x="signal_group",
        y="forward_excess_return",
        order=order,
        ax=ax,
        color="#4E79A7",
        width=0.65,
        fliersize=1.5,
        linewidth=0.9,
    )
    ax.axhline(0, color="#1F2937", linewidth=0.9)
    ax.set_ylim(lower, upper)
    ax.set_xlabel("")
    ax.set_ylabel("Next-quarter excess return")
    ax.set_title("Forward excess returns after network-sector migration")
    ax.tick_params(axis="x", rotation=18)
    save_figure(fig, output_dir, "migrant_winners_forward_excess_boxplot")


def plot_quarter_spread(summary: pd.DataFrame, output_dir: Path) -> None:
    data = summary.dropna(subset=["long_short_excess_spread"]).copy()
    if data.empty:
        return
    data["cumulative_long_short"] = (1.0 + data["long_short_excess_spread"].fillna(0.0)).cumprod() - 1.0
    fig, axes = plt.subplots(2, 1, figsize=(10.5, 6.2), sharex=True)
    shade_crises(axes[0])
    axes[0].plot(data["end_date"], data["long_short_excess_spread"], color="#2F6B9A", linewidth=1.8)
    axes[0].axhline(0, color="#1F2937", linewidth=0.8)
    axes[0].set_ylabel("Quarterly excess spread")
    axes[0].set_title("Migrant winners minus all other firm-quarters")
    axes[0].grid(True, alpha=0.25)
    shade_crises(axes[1])
    axes[1].plot(data["end_date"], data["cumulative_long_short"], color="#D07C40", linewidth=1.8)
    axes[1].axhline(0, color="#1F2937", linewidth=0.8)
    axes[1].set_ylabel("Cumulative spread")
    axes[1].set_xlabel("Signal quarter")
    axes[1].grid(True, alpha=0.25)
    fig.tight_layout()
    save_figure(fig, output_dir, "migrant_winners_quarterly_long_short_spread")


def plot_signal_counts(summary: pd.DataFrame, output_dir: Path) -> None:
    data = summary.copy()
    fig, axes = plt.subplots(2, 1, figsize=(10.5, 6.0), sharex=True)
    shade_crises(axes[0])
    axes[0].bar(data["end_date"], data["n_migrant_winners"], width=65, color="#2F6B9A", alpha=0.78)
    axes[0].set_ylabel("Signal count")
    axes[0].set_title("Migrant-winner signal frequency")
    axes[0].grid(axis="y", alpha=0.25)
    shade_crises(axes[1])
    axes[1].plot(data["end_date"], data["migrant_winner_hit_rate"], color="#2F6B9A", label="Migrant winners")
    axes[1].plot(data["end_date"], data["control_hit_rate"], color="#8A94A6", label="Control")
    axes[1].axhline(0.5, color="#1F2937", linewidth=0.8, linestyle="--")
    axes[1].set_ylabel("Positive excess-return rate")
    axes[1].set_xlabel("Signal quarter")
    axes[1].legend(frameon=False)
    axes[1].grid(True, alpha=0.25)
    fig.tight_layout()
    save_figure(fig, output_dir, "migrant_winners_counts_and_hit_rate")


def plot_transition_heatmap(transitions: pd.DataFrame, output_dir: Path) -> None:
    if transitions.empty:
        return
    pivot = transitions.pivot(index="gics_sector", columns="community_dominant_sector", values="n").fillna(0)
    sector_order = [sector for sector in SECTOR_PALETTE if sector in set(pivot.index)]
    column_order = [sector for sector in SECTOR_PALETTE if sector in set(pivot.columns)]
    pivot = pivot.reindex(index=sector_order, columns=column_order, fill_value=0)
    fig, ax = plt.subplots(figsize=(10.0, 7.0))
    sns.heatmap(
        pivot,
        cmap="Blues",
        linewidths=0.35,
        linecolor="white",
        square=False,
        annot=True,
        fmt=".0f",
        cbar_kws={"label": "Migrant-winner count"},
        ax=ax,
    )
    ax.set_xlabel("Destination network-sector label")
    ax.set_ylabel("Static GICS sector")
    ax.set_title("Taxonomic structural misalignment among migrant winners")
    fig.tight_layout()
    save_figure(fig, output_dir, "migrant_winners_transition_heatmap")

    excess = transitions.pivot(
        index="gics_sector",
        columns="community_dominant_sector",
        values="mean_forward_excess",
    )
    excess = excess.reindex(index=sector_order, columns=column_order)
    limit = np.nanpercentile(np.abs(excess.to_numpy(dtype=float)), 95) if excess.notna().any().any() else 0.05
    limit = max(float(limit), 0.01)
    fig, ax = plt.subplots(figsize=(10.0, 7.0))
    sns.heatmap(
        excess,
        cmap="RdBu_r",
        center=0,
        vmin=-limit,
        vmax=limit,
        linewidths=0.35,
        linecolor="white",
        square=False,
        annot=True,
        fmt=".2f",
        cbar_kws={"label": "Mean next-quarter excess return"},
        ax=ax,
    )
    ax.set_xlabel("Destination network-sector label")
    ax.set_ylabel("Static GICS sector")
    ax.set_title("Mean forward excess return by migrant-winner transition")
    fig.tight_layout()
    save_figure(fig, output_dir, "migrant_winners_transition_mean_excess_heatmap")


def plot_momentum_vs_forward(panel: pd.DataFrame, output_dir: Path) -> None:
    treated = panel[panel["migrant_winner_signal"]].dropna(
        subset=["community_trailing_return", "forward_excess_return"]
    )
    if treated.empty:
        return
    fig, ax = plt.subplots(figsize=(8.0, 5.4))
    colors = treated["gics_sector"].map(lambda sector: SECTOR_PALETTE.get(sector, "#9CA3AF"))
    x_lower, x_upper = treated["community_trailing_return"].quantile([0.01, 0.99])
    y_lower, y_upper = treated["forward_excess_return"].quantile([0.01, 0.99])
    ax.scatter(
        treated["community_trailing_return"],
        treated["forward_excess_return"],
        c=colors,
        alpha=0.72,
        s=26,
        linewidths=0.25,
        edgecolors="white",
    )
    ax.axhline(0, color="#1F2937", linewidth=0.8)
    ax.axvline(0, color="#1F2937", linewidth=0.8)
    ax.set_xlabel("Destination community trailing return")
    ax.set_ylabel("Next-quarter excess return")
    ax.set_title("Migrant winners: formation momentum versus forward excess return")
    ax.set_xlim(x_lower, x_upper)
    ax.set_ylim(y_lower, y_upper)
    ax.grid(True, alpha=0.24)
    fig.tight_layout()
    save_figure(fig, output_dir, "migrant_winners_momentum_vs_forward")


def write_outputs(panel: pd.DataFrame, output_dir: Path) -> None:
    data_dir = output_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    panel.to_csv(data_dir / "migrant_winners_panel.csv", index=False)
    summary = test_summary(panel)
    quarterly = quarter_summary(panel)
    transitions = transition_summary(panel)
    summary.to_csv(data_dir / "migrant_winners_test_summary.csv", index=False)
    quarterly.to_csv(data_dir / "migrant_winners_quarterly_summary.csv", index=False)
    transitions.to_csv(data_dir / "migrant_winners_transition_summary.csv", index=False)

    plot_forward_distributions(panel, output_dir)
    plot_quarter_spread(quarterly, output_dir)
    plot_signal_counts(quarterly, output_dir)
    plot_transition_heatmap(transitions, output_dir)
    plot_momentum_vs_forward(panel, output_dir)


def run(
    root: Path,
    output_dir: Path,
    layer: str,
    window_size: int,
    community_method: str,
    top_quantile: float,
    min_community_size: int,
    min_return_observations: int,
) -> None:
    apply_thesis_style()
    tables = load_tables(root)
    manifest, node_metrics, node_communities, daily_returns = filter_core_tables(
        tables,
        layer=layer,
        window_size=window_size,
        community_method=community_method,
    )
    LOGGER.info("Building daily-return cumulants from %s rows.", len(daily_returns))
    log_cumsum, count_cumsum = build_return_cumulants(daily_returns)
    LOGGER.info("Constructing migrant-winner panel for %s quarters.", manifest["quarter"].nunique())
    panel = build_panel(
        manifest,
        node_metrics,
        node_communities,
        log_cumsum,
        count_cumsum,
        top_quantile=top_quantile,
        min_community_size=min_community_size,
        min_return_observations=min_return_observations,
    )
    if panel.empty:
        raise RuntimeError("No migrant-winner panel rows were produced.")
    output_dir.mkdir(parents=True, exist_ok=True)
    write_outputs(panel, output_dir)
    signal_n = int(panel["migrant_winner_signal"].sum())
    LOGGER.info("Wrote migrant-winner outputs to %s (%s signal firm-quarters).", output_dir, signal_n)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Exploratory migrant-winner test: network-sector migration into high-momentum "
            "communities, evaluated on next-quarter daily-return outcomes."
        )
    )
    parser.add_argument("--root", default=".", help="Project root containing data/processed and data/raw.")
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR, help="Separate output directory for figures and CSVs.")
    parser.add_argument("--layer", default=DEFAULT_LAYER, help="Network layer. Default: return.")
    parser.add_argument("--window-size", type=int, default=None, help="Rolling window. Defaults to config canonical window.")
    parser.add_argument("--community-method", default=DEFAULT_METHOD, help="Community method. Default: leiden.")
    parser.add_argument("--top-quantile", type=float, default=DEFAULT_TOP_QUANTILE, help="Top community momentum share.")
    parser.add_argument("--min-community-size", type=int, default=DEFAULT_MIN_COMMUNITY_SIZE)
    parser.add_argument("--min-return-observations", type=int, default=DEFAULT_MIN_RETURN_OBS)
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure_logging(args.verbose)
    root = Path(args.root).resolve()
    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = root / output_dir
    window_size = args.window_size if args.window_size is not None else canonical_window_from_config(root)
    run(
        root=root,
        output_dir=output_dir,
        layer=args.layer,
        window_size=int(window_size),
        community_method=args.community_method,
        top_quantile=float(args.top_quantile),
        min_community_size=int(args.min_community_size),
        min_return_observations=int(args.min_return_observations),
    )


if __name__ == "__main__":
    main()
