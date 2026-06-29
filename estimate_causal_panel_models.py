from pathlib import Path

import numpy as np
import pandas as pd

try:
    import statsmodels.api as sm
except ImportError as exc:
    raise ImportError(
        "statsmodels is required for this script. Install it with: pip install statsmodels"
    ) from exc


ALIGNMENT_DIR = Path("data/processed/alignment_metrics")
COMMUNITY_DIR = Path("data/processed/community_metrics")
OUT_DIR = Path("data/processed/causal_models")

MAIN_METHOD = "snn_distance"
HORIZONS = [1, 2, 3, 4]
MIN_OBSERVATIONS = 60
MIN_ENTITIES = 8
USE_LAGGED_OUTCOME_CONTROL = True

ALIGNMENT_METRICS = [
    "avg_strength",
    "avg_strength_qoq_change",
    "avg_same_sector_weight_share",
    "avg_same_sector_weight_share_qoq_change",
    "avg_same_subindustry_weight_share",
    "avg_same_subindustry_weight_share_qoq_change",
]

COMMUNITY_METRICS = [
    "migration_rate",
    "avg_retained_previous_peer_share",
    "avg_best_next_jaccard",
]

ALL_METRICS = ALIGNMENT_METRICS + COMMUNITY_METRICS


def require_file(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"Missing required file: {path}")


def clean_numeric(df):
    out = df.copy()
    out = out.replace([np.inf, -np.inf], np.nan)
    return out


def quarter_sort_key(series):
    return pd.PeriodIndex(series.astype(str), freq="Q")


def pivot_layer_metrics(df, group_cols, metrics):
    available = [m for m in metrics if m in df.columns]
    if not available:
        return pd.DataFrame()

    data = df[
        (df["method"] == MAIN_METHOD)
        & (df["layer"].isin(["returns", "pe"]))
    ].copy()

    if data.empty:
        return pd.DataFrame()

    data["quarter"] = data["quarter"].astype(str)
    index_cols = group_cols + ["quarter"]

    pivot = data.pivot_table(
        index=index_cols,
        columns="layer",
        values=available,
        aggfunc="mean",
    )
    pivot.columns = [f"{layer}_{metric}" for metric, layer in pivot.columns]
    pivot = pivot.reset_index()

    return clean_numeric(pivot)


def prepare_alignment_panel(group_type):
    if group_type == "sector":
        path = ALIGNMENT_DIR / "sector_alignment_temporal_metrics.csv"
        group_cols = ["sector"]
    elif group_type == "subindustry":
        path = ALIGNMENT_DIR / "subindustry_alignment_temporal_metrics.csv"
        group_cols = ["sector", "sub_industry"]
    else:
        raise ValueError("group_type must be 'sector' or 'subindustry'.")

    require_file(path)
    df = pd.read_csv(path)
    return pivot_layer_metrics(df, group_cols, ALIGNMENT_METRICS), group_cols


def prepare_community_panel(group_type):
    if group_type == "sector":
        path = COMMUNITY_DIR / "community_migration_by_sector.csv"
        group_cols = ["sector"]
    elif group_type == "subindustry":
        path = COMMUNITY_DIR / "community_migration_by_subindustry.csv"
        group_cols = ["sector", "sub_industry"]
    else:
        raise ValueError("group_type must be 'sector' or 'subindustry'.")

    if not path.exists():
        return pd.DataFrame(), group_cols

    df = pd.read_csv(path)
    df["quarter"] = df["quarter_to"].astype(str)
    return pivot_layer_metrics(df, group_cols, COMMUNITY_METRICS), group_cols


def build_panel(group_type):
    alignment_panel, group_cols = prepare_alignment_panel(group_type)
    community_panel, _ = prepare_community_panel(group_type)

    if community_panel.empty:
        panel = alignment_panel
    else:
        panel = alignment_panel.merge(
            community_panel,
            on=group_cols + ["quarter"],
            how="outer",
        )

    panel["quarter_period"] = quarter_sort_key(panel["quarter"])
    panel["quarter_index"] = panel["quarter_period"].astype(str)

    if group_type == "sector":
        panel["entity_id"] = panel["sector"].astype(str)
    else:
        panel["entity_id"] = panel["sector"].astype(str) + " | " + panel["sub_industry"].astype(str)

    panel = panel.sort_values(["entity_id", "quarter_period"]).reset_index(drop=True)
    return panel, group_cols


def standardize_columns(df, cols):
    out = df.copy()
    for col in cols:
        std = out[col].std(ddof=0)
        if pd.isna(std) or std == 0:
            return None
        out[col] = (out[col] - out[col].mean()) / std
    return out


def fit_fixed_effects_ols(df, y_col, x_col, controls):
    needed = ["entity_id", "quarter_index", y_col, x_col] + controls
    model_df = clean_numeric(df[needed]).dropna().copy()

    n_obs = len(model_df)
    n_entities = model_df["entity_id"].nunique()
    n_quarters = model_df["quarter_index"].nunique()

    if n_obs < MIN_OBSERVATIONS or n_entities < MIN_ENTITIES or n_quarters < 8:
        return {
            "status": "skipped_insufficient_data",
            "n_observations": n_obs,
            "n_entities": n_entities,
            "n_quarters": n_quarters,
        }

    continuous_cols = [y_col, x_col] + controls
    model_df = standardize_columns(model_df, continuous_cols)
    if model_df is None:
        return {
            "status": "skipped_zero_variance",
            "n_observations": n_obs,
            "n_entities": n_entities,
            "n_quarters": n_quarters,
        }

    y = model_df[y_col].astype(float)

    X_parts = [model_df[[x_col] + controls].astype(float)]
    entity_dummies = pd.get_dummies(model_df["entity_id"], prefix="entity", drop_first=True, dtype=float)
    quarter_dummies = pd.get_dummies(model_df["quarter_index"], prefix="quarter", drop_first=True, dtype=float)
    X_parts.extend([entity_dummies, quarter_dummies])

    X = pd.concat(X_parts, axis=1)
    X = sm.add_constant(X, has_constant="add")

    try:
        result = sm.OLS(y, X).fit(cov_type="HC1")
    except np.linalg.LinAlgError:
        return {
            "status": "skipped_singular_matrix",
            "n_observations": n_obs,
            "n_entities": n_entities,
            "n_quarters": n_quarters,
        }

    return {
        "status": "ok",
        "n_observations": int(result.nobs),
        "n_entities": n_entities,
        "n_quarters": n_quarters,
        "standardized_beta": result.params.get(x_col, np.nan),
        "std_error": result.bse.get(x_col, np.nan),
        "t_stat": result.tvalues.get(x_col, np.nan),
        "p_value": result.pvalues.get(x_col, np.nan),
        "r_squared": result.rsquared,
        "adj_r_squared": result.rsquared_adj,
        "n_controls": len(controls),
    }


def add_future_outcomes(panel, metric, target_layer, horizon):
    out = panel.copy()
    current_outcome_col = f"{target_layer}_{metric}"
    future_col = f"future_{target_layer}_{metric}_h{horizon}"

    if current_outcome_col not in out.columns:
        return out, None

    out[future_col] = out.groupby("entity_id")[current_outcome_col].shift(-horizon)
    return out, future_col


def run_directional_models(panel, group_type):
    rows = []

    directions = [
        {
            "direction": "returns_to_future_pe",
            "source_layer": "returns",
            "target_layer": "pe",
            "interpretation": "returns lead PE",
        },
        {
            "direction": "pe_to_future_returns",
            "source_layer": "pe",
            "target_layer": "returns",
            "interpretation": "PE leads returns",
        },
    ]

    for metric in ALL_METRICS:
        for horizon in HORIZONS:
            for direction in directions:
                source_col = f"{direction['source_layer']}_{metric}"
                target_current_col = f"{direction['target_layer']}_{metric}"

                if source_col not in panel.columns or target_current_col not in panel.columns:
                    continue

                model_panel, future_col = add_future_outcomes(
                    panel,
                    metric,
                    direction["target_layer"],
                    horizon,
                )
                if future_col is None:
                    continue

                controls = []
                if USE_LAGGED_OUTCOME_CONTROL:
                    controls.append(target_current_col)

                fit = fit_fixed_effects_ols(
                    model_panel,
                    y_col=future_col,
                    x_col=source_col,
                    controls=controls,
                )

                rows.append(
                    {
                        "group_type": group_type,
                        "method": MAIN_METHOD,
                        "metric": metric,
                        "direction": direction["direction"],
                        "source_layer": direction["source_layer"],
                        "target_layer": direction["target_layer"],
                        "horizon_quarters": horizon,
                        "interpretation": f"{direction['interpretation']} by {horizon} quarter(s)",
                        "outcome": future_col,
                        "predictor": source_col,
                        "lagged_outcome_control": target_current_col if USE_LAGGED_OUTCOME_CONTROL else None,
                        **fit,
                    }
                )

    return pd.DataFrame(rows)


def add_fdr_q_values(df):
    out = df.copy()
    out["q_value_fdr"] = np.nan

    ok = out["status"].eq("ok") & out["p_value"].notna()
    pvals = out.loc[ok, "p_value"].astype(float)
    if pvals.empty:
        return out

    order = np.argsort(pvals.values)
    ranked = pvals.values[order]
    m = len(ranked)

    q = ranked * m / (np.arange(1, m + 1))
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.clip(q, 0, 1)

    q_series = pd.Series(index=pvals.index[order], data=q)
    out.loc[q_series.index, "q_value_fdr"] = q_series
    return out


def compare_directions(results):
    ok = results[results["status"] == "ok"].copy()
    if ok.empty:
        return ok

    key_cols = ["group_type", "method", "metric", "horizon_quarters"]
    pivot = ok.pivot_table(
        index=key_cols,
        columns="direction",
        values=["standardized_beta", "p_value", "q_value_fdr", "adj_r_squared", "n_observations"],
        aggfunc="first",
    )
    pivot.columns = [f"{direction}_{value}" for value, direction in pivot.columns]
    pivot = pivot.reset_index()

    return_beta = pivot.get("returns_to_future_pe_standardized_beta")
    pe_beta = pivot.get("pe_to_future_returns_standardized_beta")

    if return_beta is not None and pe_beta is not None:
        pivot["abs_beta_returns_to_pe"] = return_beta.abs()
        pivot["abs_beta_pe_to_returns"] = pe_beta.abs()
        pivot["stronger_direction"] = np.where(
            pivot["abs_beta_returns_to_pe"] >= pivot["abs_beta_pe_to_returns"],
            "returns_to_future_pe",
            "pe_to_future_returns",
        )
        pivot["abs_beta_difference"] = pivot["abs_beta_returns_to_pe"] - pivot["abs_beta_pe_to_returns"]

    return pivot


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    all_results = []
    panels = {}

    for group_type in ["sector", "subindustry"]:
        panel, group_cols = build_panel(group_type)
        panel.to_csv(OUT_DIR / f"causal_panel_dataset_{group_type}.csv", index=False)
        panels[group_type] = panel

        print(f"{group_type} panel:", panel.shape)
        results = run_directional_models(panel, group_type)
        all_results.append(results)

    results = pd.concat(all_results, ignore_index=True)
    results = add_fdr_q_values(results)

    comparison = compare_directions(results)

    significant = results[
        (results["status"] == "ok")
        & (results["q_value_fdr"].notna())
        & (results["q_value_fdr"] <= 0.10)
    ].sort_values(["q_value_fdr", "p_value"])

    results.to_csv(OUT_DIR / "causal_panel_results.csv", index=False)
    comparison.to_csv(OUT_DIR / "causal_direction_comparison.csv", index=False)
    significant.to_csv(OUT_DIR / "causal_panel_significant_results_fdr10.csv", index=False)

    print("Saved:")
    print(OUT_DIR / "causal_panel_dataset_sector.csv")
    print(OUT_DIR / "causal_panel_dataset_subindustry.csv")
    print(OUT_DIR / "causal_panel_results.csv")
    print(OUT_DIR / "causal_direction_comparison.csv")
    print(OUT_DIR / "causal_panel_significant_results_fdr10.csv")

    print("\nImportant: these are fixed-effects lead-lag models. They support directional prediction after controls, not full causal identification without an external shock or instrument.")


if __name__ == "__main__":
    main()
