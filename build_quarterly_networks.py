from __future__ import annotations

import argparse
import logging
import warnings
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from src.tmfg_checkpoint_utils import (
    DEFAULT_CONFIG_PATH,
    cfg,
    checkpoint_paths,
    ensure_dir,
    load_config,
    write_stage_report,
)
from temporal_sp500_tmfg import (
    DATE_ALIASES,
    TICKER_ALIASES,
    WindowSpec,
    attach_node_attributes,
    PARTIAL_SIGN_MODE,
    PARTIAL_SIGN_MODES,
    build_partial_tmfg_network,
    build_tmfg_network,
    clean_text,
    common_trading_index,
    find_first_column,
    load_reference,
    load_valuation_panel,
    normalize_ticker,
    parse_date_series,
    prepare_measure_matrix,
    read_table,
    select_quarterly_windows,
    snake_case,
    window_slice,
)


LOGGER = logging.getLogger("build_quarterly_networks")

CUMULATIVE_RETURN_ALIASES = (
    "cumulative_return",
    "cum_return",
    "quarterly_return",
    "quarter_return",
    "total_return",
    "return",
    "returns",
)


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


def split_ints(value: str | Sequence[int] | Sequence[str] | None) -> list[int]:
    if value is None:
        return []
    if isinstance(value, str):
        parts = [part.strip() for part in value.split(",") if part.strip()]
    else:
        parts = [str(part).strip() for part in value if str(part).strip()]
    return [int(part) for part in parts]


def load_quarterly_return_attributes(path: str | Path | None) -> pd.DataFrame:
    if path is None or not Path(path).exists():
        return pd.DataFrame(columns=["date", "ticker", "cumulative_return"])

    raw = read_table(path)
    renamed = raw.copy()
    renamed.columns = [snake_case(column) for column in renamed.columns]
    date_col = find_first_column(renamed.columns, DATE_ALIASES + ("quarter", "quarter_end"))
    ticker_col = find_first_column(renamed.columns, TICKER_ALIASES)
    value_col = find_first_column(renamed.columns, CUMULATIVE_RETURN_ALIASES)

    if date_col is not None and ticker_col is not None and value_col is not None:
        out = pd.DataFrame(
            {
                "date": parse_date_series(renamed[date_col], quarter_labels_as_end=True),
                "ticker": renamed[ticker_col].map(normalize_ticker),
                "cumulative_return": pd.to_numeric(renamed[value_col], errors="coerce").replace(
                    [np.inf, -np.inf],
                    np.nan,
                ),
            }
        )
    else:
        original_columns = list(raw.columns)
        clean_to_original = {snake_case(column): column for column in original_columns}
        date_key = next((snake_case(alias) for alias in DATE_ALIASES if snake_case(alias) in clean_to_original), None)
        date_source = clean_to_original[date_key] if date_key else original_columns[0]
        value_columns = [column for column in original_columns if column != date_source]
        wide = raw.loc[:, [date_source, *value_columns]].copy()
        wide[date_source] = parse_date_series(wide[date_source], quarter_labels_as_end=True)
        out = wide.melt(id_vars=date_source, var_name="ticker", value_name="cumulative_return")
        out = out.rename(columns={date_source: "date"})
        out["ticker"] = out["ticker"].map(normalize_ticker)
        out["cumulative_return"] = pd.to_numeric(out["cumulative_return"], errors="coerce").replace(
            [np.inf, -np.inf],
            np.nan,
        )

    valid = out["date"].notna() & (out["ticker"] != "") & out["cumulative_return"].notna()
    return out.loc[valid, ["date", "ticker", "cumulative_return"]].sort_values(["date", "ticker"]).reset_index(drop=True)


def cumulative_return_asof(
    panel: pd.DataFrame,
    tickers: Sequence[str],
    end_date: pd.Timestamp,
    stale_quarters: int,
) -> dict[str, float]:
    if panel.empty:
        return {}

    current = panel[panel["date"] <= end_date].copy()
    if stale_quarters > 0:
        cutoff = end_date - pd.DateOffset(months=stale_quarters * 3 + 1)
        current = current[current["date"] >= cutoff]
    if current.empty:
        return {}

    latest = (
        current.sort_values(["ticker", "date"])
        .drop_duplicates("ticker", keep="last")
        .set_index("ticker")["cumulative_return"]
    )
    return {ticker: float(latest[ticker]) if ticker in latest.index else np.nan for ticker in tickers}


def override_cumulative_returns(
    graph,
    quarterly_returns: pd.DataFrame,
    end_date: pd.Timestamp,
    stale_quarters: int,
) -> None:
    values = cumulative_return_asof(
        quarterly_returns,
        [str(node) for node in graph.nodes()],
        end_date=end_date,
        stale_quarters=stale_quarters,
    )
    if not values:
        return
    for node in graph.nodes():
        value = values.get(str(node), np.nan)
        if pd.notna(value):
            graph.nodes[node]["cumulative_return"] = float(value)


def edge_rows(layer: str, spec: WindowSpec, graph) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for source, target, data in graph.edges(data=True):
        left, right = sorted((str(source), str(target)))
        rows.append(
            {
                "layer": layer,
                "window_size": spec.window_size,
                "window_id": spec.window_id,
                "quarter": spec.quarter,
                "start_date": spec.start_date.date().isoformat(),
                "end_date": spec.end_date.date().isoformat(),
                "source": left,
                "target": right,
                "correlation": float(data.get("correlation", np.nan)),
                "similarity": float(data.get("similarity", np.nan)),
                "distance": float(data.get("distance", np.nan)),
            }
        )
    return rows


def node_attribute_rows(layer: str, spec: WindowSpec, graph) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for node, data in graph.nodes(data=True):
        rows.append(
            {
                "layer": layer,
                "window_size": spec.window_size,
                "window_id": spec.window_id,
                "quarter": spec.quarter,
                "start_date": spec.start_date.date().isoformat(),
                "end_date": spec.end_date.date().isoformat(),
                "ticker": str(node),
                "security": clean_text(data.get("security", "")),
                "gics_sector": clean_text(data.get("gics_sector", "")),
                "gics_sub_industry": clean_text(data.get("gics_sub_industry", "")),
                "in_index_current": clean_text(data.get("in_index_current", "")),
                "ever_removed": clean_text(data.get("ever_removed", "")),
                "classification_status": clean_text(data.get("classification_status", "")),
                "classification_confidence": clean_text(data.get("classification_confidence", "")),
                "sector_change_flag": clean_text(data.get("sector_change_flag", "")),
                "pe_ratio": data.get("pe_ratio", np.nan),
                "cumulative_return": data.get("cumulative_return", np.nan),
            }
        )
    return rows


def build_quarterly_networks(args: argparse.Namespace) -> dict[str, Path]:
    config = load_config(args.config)
    paths = checkpoint_paths(config)
    networks_dir = ensure_dir(args.output_dir or paths["networks_dir"])
    diagnostics_dir = ensure_dir(args.diagnostics_dir or paths["diagnostics_dir"])

    layers = split_csv(args.layers or cfg(config, "network", "layers", ["return", "partial"]))
    if "return" not in layers:
        raise ValueError("The return layer is required for cumulative-return node attributes.")
    if any(layer not in {"return", "partial"} for layer in layers):
        raise ValueError("layers must contain only return and/or partial.")
    partial_sign_mode = args.partial_sign_mode or cfg(config, "network", "partial_sign_mode", PARTIAL_SIGN_MODE)
    if partial_sign_mode not in PARTIAL_SIGN_MODES:
        raise ValueError(f"PARTIAL_SIGN_MODE must be one of {sorted(PARTIAL_SIGN_MODES)}.")

    return_file = args.return_input_file or cfg(config, "raw", "return_input_file")
    pe_file = args.pe_file or cfg(config, "raw", "pe_file")
    quarterly_return_file = args.quarterly_return_attributes_file or cfg(
        config,
        "raw",
        "quarterly_return_attributes_file",
    )
    reference_file = args.reference_file or cfg(config, "raw", "reference_file")

    reports: dict[str, Any] = {"layers": {}, "skipped_networks": []}
    matrices: dict[str, pd.DataFrame] = {}

    return_matrix, return_report = prepare_measure_matrix(
        measure="return",
        input_file=return_file,
        input_dir=None,
        pattern="*.csv",
        value_column=args.return_column,
        transform=args.return_transform or cfg(config, "network", "return_transform", "none"),
        max_ticker_missing_fraction=args.max_ticker_missing_fraction
        if args.max_ticker_missing_fraction is not None
        else cfg(config, "network", "max_ticker_missing_fraction", 0.2),
        max_date_missing_fraction=args.max_date_missing_fraction
        if args.max_date_missing_fraction is not None
        else cfg(config, "network", "max_date_missing_fraction", 0.2),
        imputation_method=args.imputation_method or cfg(config, "network", "imputation_method", "ffill_then_ticker_median"),
        ffill_limit=args.ffill_limit if args.ffill_limit is not None else cfg(config, "network", "ffill_limit", 5),
        min_variance=args.min_variance if args.min_variance is not None else cfg(config, "network", "min_variance", 1e-12),
    )
    matrices["return"] = return_matrix
    reports["layers"]["return"] = return_report
    if "partial" in layers:
        matrices["partial"] = return_matrix
        reports["layers"]["partial"] = {
            "source_layer": "return",
            "partial_sign_mode": partial_sign_mode,
        }

    common_index = common_trading_index([matrices[layer] for layer in layers])
    matrices = {layer: matrix.loc[common_index] for layer, matrix in matrices.items()}
    max_windows = args.max_windows if args.max_windows is not None else cfg(config, "network", "max_windows", 84)
    if max_windows == 0:
        max_windows = None
    window_sizes = split_ints(args.window_sizes or cfg(config, "network", "window_sizes", None))
    if not window_sizes:
        window_sizes = [int(args.window_size or cfg(config, "network", "window_size", 126))]
    windows: list[WindowSpec] = []
    window_counts: dict[int, int] = {}
    for window_size in window_sizes:
        selected = select_quarterly_windows(
            common_index,
            window_size=window_size,
            max_windows=max_windows,
            selection=args.window_selection or cfg(config, "network", "window_selection", "last"),
        )
        windows.extend(selected)
        window_counts[int(window_size)] = len(selected)

    reference = load_reference(reference_file)
    valuation = load_valuation_panel(pe_file)
    quarterly_returns = load_quarterly_return_attributes(quarterly_return_file)
    reports["reference_rows"] = int(len(reference))
    reports["valuation_rows"] = int(len(valuation))
    reports["quarterly_return_attribute_rows"] = int(len(quarterly_returns))
    reports["window_count"] = int(len(windows))
    reports["window_counts"] = window_counts

    edge_output_rows: list[dict[str, Any]] = []
    node_output_rows: list[dict[str, Any]] = []
    manifest_rows: list[dict[str, Any]] = []
    min_window_observations = args.min_window_observations or cfg(config, "network", "min_window_observations", 60)
    min_variance = args.min_variance if args.min_variance is not None else cfg(config, "network", "min_variance", 1e-12)

    for layer in layers:
        LOGGER.info("Building %s TMFG networks for %d quarterly windows", layer, len(windows))
        for spec in windows:
            layer_window = window_slice(matrices[layer], spec)
            returns_window = window_slice(matrices["return"], spec)
            try:
                if layer == "partial":
                    graph, _corr = build_partial_tmfg_network(
                        layer_window,
                        initial_tetra_candidates=args.initial_tetra_candidates
                        or cfg(config, "network", "initial_tetra_candidates", 40),
                        min_window_observations=min_window_observations,
                        min_variance=min_variance,
                        sign_mode=partial_sign_mode,
                    )
                else:
                    graph, _corr = build_tmfg_network(
                        layer_window,
                        initial_tetra_candidates=args.initial_tetra_candidates
                        or cfg(config, "network", "initial_tetra_candidates", 40),
                        min_window_observations=min_window_observations,
                        min_variance=min_variance,
                    )
                attach_node_attributes(
                    graph,
                    reference=reference,
                    valuation=valuation,
                    returns_window=returns_window,
                    end_date=spec.end_date,
                    valuation_stale_quarters=args.valuation_stale_quarters
                    if args.valuation_stale_quarters is not None
                    else cfg(config, "network", "valuation_stale_quarters", 8),
                )
                override_cumulative_returns(
                    graph,
                    quarterly_returns,
                    end_date=spec.end_date,
                    stale_quarters=args.quarterly_return_stale_quarters
                    if args.quarterly_return_stale_quarters is not None
                    else cfg(config, "network", "quarterly_return_stale_quarters", 2),
                )
            except Exception as exc:
                LOGGER.warning("Skipping %s window %s: %s", layer, spec.window_id, exc)
                reports["skipped_networks"].append(
                    {
                        "layer": layer,
                        "window_size": spec.window_size,
                        "window_id": spec.window_id,
                        "quarter": spec.quarter,
                        "end_date": spec.end_date,
                        "reason": str(exc),
                    }
                )
                continue

            edge_output_rows.extend(edge_rows(layer, spec, graph))
            node_output_rows.extend(node_attribute_rows(layer, spec, graph))
            manifest_rows.append(
                {
                    "layer": layer,
                    "window_size": spec.window_size,
                    "window_id": spec.window_id,
                    "quarter": spec.quarter,
                    "start_date": spec.start_date.date().isoformat(),
                    "end_date": spec.end_date.date().isoformat(),
                    "n_nodes": graph.number_of_nodes(),
                    "n_edges": graph.number_of_edges(),
                }
            )

    window_rows = [
        {
            "window_id": spec.window_id,
            "window_size": spec.window_size,
            "quarter": spec.quarter,
            "start_date": spec.start_date.date().isoformat(),
            "end_date": spec.end_date.date().isoformat(),
        }
        for spec in windows
    ]

    outputs = {
        "edge_list": networks_dir / "edge_list_temporal.csv",
        "node_attributes": networks_dir / "node_attributes_temporal.csv",
        "windows": networks_dir / "network_windows.csv",
        "manifest": networks_dir / "network_manifest.csv",
        "report": diagnostics_dir / "build_quarterly_networks_report.json",
    }
    pd.DataFrame(edge_output_rows).to_csv(outputs["edge_list"], index=False)
    pd.DataFrame(node_output_rows).to_csv(outputs["node_attributes"], index=False)
    pd.DataFrame(window_rows).to_csv(outputs["windows"], index=False)
    pd.DataFrame(manifest_rows).to_csv(outputs["manifest"], index=False)
    reports["output_rows"] = {
        "edge_list": len(edge_output_rows),
        "node_attributes": len(node_output_rows),
        "windows": len(window_rows),
        "manifest": len(manifest_rows),
    }
    write_stage_report(outputs["report"], reports)

    for label, path in outputs.items():
        LOGGER.info("Wrote %s checkpoint to %s", label, path)
    return outputs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage 1: build quarterly return TMFG networks.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument("--return-input-file", default=None)
    parser.add_argument("--pe-file", default=None)
    parser.add_argument("--quarterly-return-attributes-file", default=None)
    parser.add_argument("--reference-file", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--diagnostics-dir", default=None)
    parser.add_argument("--layers", default=None)
    parser.add_argument("--return-column", default=None)
    parser.add_argument("--window-size", type=int, default=None)
    parser.add_argument("--window-sizes", default=None, help="Comma-separated rolling window lengths.")
    parser.add_argument("--max-windows", type=int, default=None)
    parser.add_argument("--window-selection", choices=("first", "last", "all"), default=None)
    parser.add_argument("--return-transform", choices=("none", "log", "log1p", "pct_change", "log_diff"), default=None)
    parser.add_argument("--partial-sign-mode", choices=sorted(PARTIAL_SIGN_MODES), default=None)
    parser.add_argument("--max-ticker-missing-fraction", type=float, default=None)
    parser.add_argument("--max-date-missing-fraction", type=float, default=None)
    parser.add_argument("--imputation-method", default=None)
    parser.add_argument("--ffill-limit", type=int, default=None)
    parser.add_argument("--min-variance", type=float, default=None)
    parser.add_argument("--min-window-observations", type=int, default=None)
    parser.add_argument("--initial-tetra-candidates", type=int, default=None)
    parser.add_argument("--valuation-stale-quarters", type=int, default=None)
    parser.add_argument("--quarterly-return-stale-quarters", type=int, default=None)
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure_logging(args.verbose)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=FutureWarning)
        build_quarterly_networks(args)


if __name__ == "__main__":
    main()
