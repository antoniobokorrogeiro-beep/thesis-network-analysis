"""
Temporal S&P 500 TMFG network analysis.

Typical Colab setup:
    !pip install pandas numpy pyarrow networkx tqdm openpyxl plotly python-louvain igraph leidenalg

Typical run:
    !python temporal_sp500_tmfg.py \
        --return-input-dir /content/drive/MyDrive/xfinlink_temp_prices \
        --valuation-file /content/drive/MyDrive/sp500_valuation_preparation/clean_quarterly_valuation.parquet \
        --reference-file /content/drive/MyDrive/sp500_reference_audit/SP500_master_reference_checked.xlsx \
        --output-dir /content/drive/MyDrive/sp500_tmfg_outputs

The pipeline builds return and partial-correlation temporal networks by default:
    1. daily returns, 126-trading-day rolling correlations, quarterly anchors
    2. Ledoit-Wolf partial correlations from the same return windows

Each correlation matrix is filtered with a greedy TMFG construction, then the
script writes node, edge, graph, community, GICS-alignment, industry-distribution,
attribute-topology, and temporal-stability tables.
"""

from __future__ import annotations

import argparse
import heapq
import itertools
import json
import logging
import math
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import networkx as nx
import numpy as np
import pandas as pd

try:
    from tqdm.auto import tqdm
except ImportError:  # pragma: no cover - used only in minimal local runtimes.
    def tqdm(iterable=None, *args, **kwargs):
        del args, kwargs
        return iterable if iterable is not None else []


LOGGER = logging.getLogger("temporal_sp500_tmfg")

DEFAULT_INPUT_DIR = "/content/drive/MyDrive/xfinlink_temp_prices"
DEFAULT_OUTPUT_DIR = "/content/drive/MyDrive/sp500_tmfg_outputs"
DEFAULT_VALUATION_FILE = "/content/drive/MyDrive/sp500_valuation_preparation/clean_quarterly_valuation.parquet"
DEFAULT_REFERENCE_FILE = "outputs/sp500_reference_audit/SP500_master_reference_checked.xlsx"

DATE_ALIASES = (
    "date",
    "period",
    "trading_date",
    "as_of_date",
    "timestamp",
)
TICKER_ALIASES = (
    "ticker",
    "symbol",
    "security",
    "asset",
    "instrument",
)
RETURN_ALIASES = (
    "return_daily",
    "daily_return",
    "return",
    "returns",
    "ret",
    "simple_return",
    "pct_return",
)
PE_ALIASES = (
    "pe_ratio",
    "pe",
    "p_e",
    "p_e_ratio",
    "trailing_pe",
    "forward_pe",
    "price_earnings_ratio",
    "price_to_earnings",
)

NODE_METRIC_COLUMNS = (
    "degree",
    "degree_centrality",
    "strength",
    "betweenness_centrality",
    "closeness_centrality",
    "eigenvector_centrality",
    "clustering",
    "avg_neighbor_similarity",
    "avg_neighbor_correlation",
)
NODE_ATTRIBUTE_COLUMNS = ("pe_ratio", "cumulative_return")
PARTIAL_SIGN_MODE = "abs"
PARTIAL_SIGN_MODES = {"abs", "positive"}


@dataclass(frozen=True)
class WindowSpec:
    window_id: int
    window_size: int
    quarter: str
    start_date: pd.Timestamp
    end_date: pd.Timestamp


@dataclass(frozen=True)
class NetworkResult:
    layer: str
    window: WindowSpec
    graph: nx.Graph
    correlation: pd.DataFrame
    node_metrics: pd.DataFrame
    graph_metrics: dict[str, Any]


def configure_logging(verbose: bool = False) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )


def mount_google_drive_if_colab(paths: Sequence[str | Path | None], mount_point: str = "/content/drive") -> None:
    """Mount Google Drive when a Colab drive path is requested and not mounted."""

    requested_drive = any(str(path or "").startswith("/content/drive") for path in paths)
    if not requested_drive:
        return

    if Path(mount_point, "MyDrive").exists():
        LOGGER.info("Google Drive already appears to be mounted; continuing.")
        return

    try:
        from google.colab import drive  # type: ignore
    except ImportError:
        LOGGER.info("Not running in Colab; skipping Google Drive mount.")
        return

    try:
        from IPython import get_ipython  # type: ignore

        if get_ipython() is None:
            LOGGER.warning(
                "Cannot mount Google Drive from a non-notebook Python subprocess. "
                "Run this in a Colab cell first: "
                "from google.colab import drive; drive.mount('/content/drive')"
            )
            return
    except Exception:
        LOGGER.warning("Could not inspect the Colab kernel; mount Drive manually if needed.")
        return

    LOGGER.info("Mounting Google Drive at %s", mount_point)
    drive.mount(mount_point)


def snake_case(value: object) -> str:
    text = str(value).strip().replace("%", "pct")
    text = "".join(char if char.isalnum() else "_" for char in text)
    while "__" in text:
        text = text.replace("__", "_")
    return text.strip("_").lower()


def normalize_ticker(value: Any) -> str:
    if pd.isna(value):
        return ""
    return str(value).strip().upper().replace(".", "-")


def clean_text(value: Any) -> str:
    if pd.isna(value):
        return ""
    return str(value).strip()


def parse_date_series(series: pd.Series, quarter_labels_as_end: bool = False) -> pd.Series:
    """Parse ordinary dates and optional labels like 2004Q1."""

    labels = series.astype("string").str.strip()
    parsed = pd.Series(pd.NaT, index=series.index, dtype="datetime64[ns]")
    remaining = pd.Series(True, index=series.index)

    extracted = labels.str.extract(r"^(?P<year>\d{4})\s*[-_/ ]?\s*Q(?P<quarter>[1-4])$", expand=True)
    valid = extracted["year"].notna() & extracted["quarter"].notna()
    if quarter_labels_as_end and valid.any():
        periods = extracted.loc[valid, "year"] + "Q" + extracted.loc[valid, "quarter"]
        parsed.loc[valid] = pd.PeriodIndex(periods, freq="Q").to_timestamp(how="end").normalize().to_numpy()
        remaining.loc[valid] = False

    if remaining.any():
        ordinary = pd.to_datetime(labels.loc[remaining], errors="coerce", utc=True).dt.tz_convert(None)
        parsed.loc[remaining] = ordinary.to_numpy()
    return parsed


def split_csv_arg(value: str | Sequence[str] | None, default: Sequence[str]) -> list[str]:
    if value is None:
        return list(default)
    if isinstance(value, str):
        values = [part.strip() for part in value.split(",")]
    else:
        values = [str(part).strip() for part in value]
    return [part for part in values if part]


def split_int_arg(value: str | Sequence[int] | Sequence[str] | None, default: Sequence[int]) -> list[int]:
    if value is None:
        return [int(part) for part in default]
    if isinstance(value, str):
        values = [part.strip() for part in value.split(",")]
    else:
        values = [str(part).strip() for part in value]
    return [int(part) for part in values if part]


def find_first_column(columns: Sequence[str], aliases: Sequence[str]) -> str | None:
    available = {snake_case(column): str(column) for column in columns}
    for alias in aliases:
        clean = snake_case(alias)
        if clean in available:
            return available[clean]
    return None


def read_table(path: str | Path, sheet_name: str | int | None = None) -> pd.DataFrame:
    input_path = Path(path)
    suffix = input_path.suffix.lower()
    if suffix in {".parquet", ".pq"}:
        return pd.read_parquet(input_path)
    if suffix == ".csv":
        return pd.read_csv(input_path)
    if suffix == ".jsonl":
        return pd.read_json(input_path, lines=True)
    if suffix == ".json":
        try:
            return pd.read_json(input_path, lines=True)
        except ValueError:
            with input_path.open("r", encoding="utf-8") as handle:
                payload = json.load(handle)
            if isinstance(payload, list):
                return pd.DataFrame(payload)
            if isinstance(payload, dict) and "master_expanded" in payload:
                return pd.DataFrame(payload["master_expanded"])
            return pd.DataFrame(payload)
    if suffix in {".xlsx", ".xlsm", ".xls"}:
        return pd.read_excel(input_path, sheet_name=0 if sheet_name is None else sheet_name)
    raise ValueError(f"Unsupported table format: {input_path}")


def standardize_measure_frame(
    df: pd.DataFrame,
    measure: str,
    value_column: str | None = None,
) -> pd.DataFrame:
    """Convert a raw long-form frame to date/ticker/value columns."""

    renamed = df.copy()
    renamed.columns = [snake_case(column) for column in renamed.columns]

    date_col = find_first_column(renamed.columns, DATE_ALIASES)
    ticker_col = find_first_column(renamed.columns, TICKER_ALIASES)
    if value_column:
        requested = snake_case(value_column)
        value_col = requested if requested in renamed.columns else None
    elif measure == "return":
        value_col = find_first_column(renamed.columns, RETURN_ALIASES)
    else:
        raise ValueError(f"Unknown measure {measure!r}")

    missing = []
    if date_col is None:
        missing.append("date")
    if ticker_col is None:
        missing.append("ticker")
    if value_col is None:
        missing.append(value_column or measure)
    if missing:
        raise ValueError(
            f"Could not infer required columns for {measure}: {missing}. "
            f"Available columns: {list(renamed.columns)}"
        )

    out = pd.DataFrame(
        {
            "date": parse_date_series(renamed[date_col]),
            "ticker": renamed[ticker_col].map(normalize_ticker),
            "value": pd.to_numeric(renamed[value_col], errors="coerce").replace([np.inf, -np.inf], np.nan),
        }
    )
    valid = out["date"].notna() & (out["ticker"] != "") & out["value"].notna()
    return out.loc[valid].sort_values(["date", "ticker"]).reset_index(drop=True)


def standardize_wide_measure_frame(df: pd.DataFrame, measure: str) -> pd.DataFrame:
    """Convert a date x ticker matrix to date/ticker/value rows."""

    del measure
    original_columns = list(df.columns)
    clean_to_original = {snake_case(column): column for column in original_columns}
    date_key = next((snake_case(alias) for alias in DATE_ALIASES if snake_case(alias) in clean_to_original), None)
    if date_key is None:
        date_col = original_columns[0]
    else:
        date_col = clean_to_original[date_key]

    value_columns = [column for column in original_columns if column != date_col]
    if not value_columns:
        raise ValueError("Wide measure input must contain at least one ticker column.")

    wide = df.loc[:, [date_col, *value_columns]].copy()
    wide[date_col] = parse_date_series(wide[date_col])
    long = wide.melt(id_vars=date_col, var_name="ticker", value_name="value")
    long = long.rename(columns={date_col: "date"})
    long["ticker"] = long["ticker"].map(normalize_ticker)
    long["value"] = pd.to_numeric(long["value"], errors="coerce").replace([np.inf, -np.inf], np.nan)
    valid = long["date"].notna() & (long["ticker"] != "") & long["value"].notna()
    return long.loc[valid, ["date", "ticker", "value"]].sort_values(["date", "ticker"]).reset_index(drop=True)


def discover_files(input_dir: str | Path, pattern: str) -> list[Path]:
    input_path = Path(input_dir)
    files = sorted(input_path.glob(pattern))
    if not files:
        raise FileNotFoundError(f"No files matching {pattern!r} found in {input_path}")
    return files


def load_measure_source(
    measure: str,
    input_file: str | Path | None = None,
    input_dir: str | Path | None = None,
    pattern: str = "*.parquet",
    value_column: str | None = None,
) -> pd.DataFrame:
    """Load one return long-form source."""

    if input_file and input_dir:
        raise ValueError(f"Provide either {measure} input_file or input_dir, not both.")
    if input_file:
        LOGGER.info("Loading %s data from %s", measure, input_file)
        frame = read_table(input_file)
        try:
            return standardize_measure_frame(frame, measure=measure, value_column=value_column)
        except ValueError:
            return standardize_wide_measure_frame(frame, measure=measure)
    if input_dir is None:
        raise ValueError(f"Provide an input file or directory for {measure}.")

    frames: list[pd.DataFrame] = []
    files = discover_files(input_dir, pattern=pattern)
    LOGGER.info("Loading %d %s files from %s", len(files), measure, input_dir)
    for file_path in tqdm(files, desc=f"Loading {measure}", unit="file"):
        frame = read_table(file_path)
        try:
            frames.append(standardize_measure_frame(frame, measure=measure, value_column=value_column))
        except ValueError:
            frames.append(standardize_wide_measure_frame(frame, measure=measure))

    if not frames:
        raise FileNotFoundError(f"No usable {measure} files found in {input_dir}")
    return pd.concat(frames, ignore_index=True)


def pivot_measure_long(df: pd.DataFrame) -> pd.DataFrame:
    matrix = (
        df.pivot_table(
            index="date",
            columns="ticker",
            values="value",
            aggfunc="mean",
            observed=True,
        )
        .sort_index()
        .sort_index(axis=1)
    )
    matrix = matrix[~matrix.index.duplicated(keep="last")]
    matrix.columns = matrix.columns.astype(str)
    return matrix.astype(float)


def apply_transform(matrix: pd.DataFrame, transform: str) -> pd.DataFrame:
    transform = transform.lower().strip()
    current = matrix.copy()
    if transform == "none":
        return current
    if transform == "log":
        return np.log(current.mask(current <= 0))
    if transform == "log1p":
        return np.log1p(current.mask(current < 0))
    if transform == "pct_change":
        return current.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan)
    if transform == "log_diff":
        logged = np.log(current.mask(current <= 0))
        return logged.diff()
    raise ValueError("transform must be one of: none, log, log1p, pct_change, log_diff")


def filter_and_impute_matrix(
    raw_matrix: pd.DataFrame,
    transform: str,
    max_ticker_missing_fraction: float,
    max_date_missing_fraction: float,
    imputation_method: str,
    ffill_limit: int,
    min_variance: float,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    if not 0 <= max_ticker_missing_fraction < 1:
        raise ValueError("max_ticker_missing_fraction must be in [0, 1).")
    if not 0 <= max_date_missing_fraction < 1:
        raise ValueError("max_date_missing_fraction must be in [0, 1).")
    if ffill_limit < 0:
        raise ValueError("ffill_limit must be non-negative.")

    transformed = apply_transform(raw_matrix, transform=transform)
    transformed = transformed.dropna(axis=0, how="all")
    ticker_missing = transformed.isna().mean(axis=0)
    keep_tickers = ticker_missing[ticker_missing <= max_ticker_missing_fraction].index
    dropped_tickers = sorted(set(transformed.columns) - set(keep_tickers))
    filtered = transformed.loc[:, keep_tickers]
    if filtered.shape[1] < 4:
        raise ValueError("Fewer than four tickers remain after ticker missingness filtering.")

    date_missing = filtered.isna().mean(axis=1)
    keep_dates = date_missing[date_missing <= max_date_missing_fraction].index
    dropped_dates = filtered.index.difference(keep_dates)
    filtered = filtered.loc[keep_dates]
    if len(filtered) < 2:
        raise ValueError("Fewer than two dates remain after date missingness filtering.")

    method = imputation_method.lower().strip()
    missing_before = int(filtered.isna().sum().sum())
    if method == "none":
        imputed = filtered.copy()
    elif method == "drop":
        imputed = filtered.dropna(axis=0, how="any")
    elif method == "zero":
        imputed = filtered.fillna(0.0)
    elif method == "ticker_median":
        imputed = filtered.apply(lambda column: column.fillna(column.median()), axis=0)
    elif method == "ffill_then_zero":
        imputed = filtered.ffill(limit=ffill_limit).fillna(0.0)
    elif method == "ffill_then_ticker_median":
        imputed = filtered.ffill(limit=ffill_limit)
        imputed = imputed.apply(lambda column: column.fillna(column.median()), axis=0)
    else:
        raise ValueError(
            "imputation_method must be one of: none, drop, zero, ticker_median, "
            "ffill_then_zero, ffill_then_ticker_median"
        )

    if imputed.empty:
        raise ValueError("No rows remain after imputation.")

    variance = imputed.var(axis=0, skipna=True)
    keep_variance = variance[variance > min_variance].index
    dropped_low_variance = sorted(set(imputed.columns) - set(keep_variance))
    final = imputed.loc[:, keep_variance].sort_index().sort_index(axis=1)
    if final.shape[1] < 4:
        raise ValueError("Fewer than four tickers remain after low-variance filtering.")

    report = {
        "raw_dates": int(raw_matrix.shape[0]),
        "raw_tickers": int(raw_matrix.shape[1]),
        "transform": transform,
        "max_ticker_missing_fraction": max_ticker_missing_fraction,
        "max_date_missing_fraction": max_date_missing_fraction,
        "imputation_method": method,
        "ffill_limit": ffill_limit,
        "missing_cells_before_imputation": missing_before,
        "missing_cells_after_imputation": int(final.isna().sum().sum()),
        "n_dropped_tickers_missingness": len(dropped_tickers),
        "n_dropped_dates_missingness": int(len(dropped_dates)),
        "n_dropped_tickers_low_variance": len(dropped_low_variance),
        "final_dates": int(final.shape[0]),
        "final_tickers": int(final.shape[1]),
        "start_date": final.index.min(),
        "end_date": final.index.max(),
    }
    return final, report


def prepare_measure_matrix(
    measure: str,
    input_file: str | Path | None,
    input_dir: str | Path | None,
    pattern: str,
    value_column: str | None,
    transform: str,
    max_ticker_missing_fraction: float,
    max_date_missing_fraction: float,
    imputation_method: str,
    ffill_limit: int,
    min_variance: float,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    long = load_measure_source(
        measure=measure,
        input_file=input_file,
        input_dir=input_dir,
        pattern=pattern,
        value_column=value_column,
    )
    raw_matrix = pivot_measure_long(long)
    matrix, report = filter_and_impute_matrix(
        raw_matrix,
        transform=transform,
        max_ticker_missing_fraction=max_ticker_missing_fraction,
        max_date_missing_fraction=max_date_missing_fraction,
        imputation_method=imputation_method,
        ffill_limit=ffill_limit,
        min_variance=min_variance,
    )
    report["measure"] = measure
    return matrix, report


def common_trading_index(matrices: Sequence[pd.DataFrame]) -> pd.DatetimeIndex:
    if not matrices:
        raise ValueError("At least one matrix is required.")
    common = set(pd.DatetimeIndex(matrices[0].index))
    for matrix in matrices[1:]:
        common &= set(pd.DatetimeIndex(matrix.index))
    if not common:
        raise ValueError("No common trading dates across requested layers.")
    return pd.DatetimeIndex(sorted(common))


def select_quarterly_windows(
    trading_index: pd.DatetimeIndex,
    window_size: int,
    max_windows: int | None,
    selection: str,
) -> list[WindowSpec]:
    if window_size <= 1:
        raise ValueError("window_size must be greater than 1.")
    if len(trading_index) < window_size:
        raise ValueError(f"Only {len(trading_index)} common dates, fewer than window_size={window_size}.")

    dates = pd.Series(pd.DatetimeIndex(trading_index).sort_values(), name="date")
    by_quarter = dates.groupby(dates.dt.to_period("Q"), sort=True).max()
    anchors = list(by_quarter.items())

    specs: list[WindowSpec] = []
    for period, end_date in anchors:
        end_pos = trading_index.searchsorted(end_date, side="right")
        start_pos = end_pos - window_size
        if start_pos < 0:
            continue
        specs.append(
            WindowSpec(
                window_id=len(specs) + 1,
                window_size=window_size,
                quarter=str(period),
                start_date=pd.Timestamp(trading_index[start_pos]),
                end_date=pd.Timestamp(end_date),
            )
        )

    if selection not in {"first", "last", "all"}:
        raise ValueError("window_selection must be one of: first, last, all")
    if max_windows is not None and max_windows > 0 and len(specs) > max_windows:
        if selection == "first":
            specs = specs[:max_windows]
        elif selection == "last":
            specs = specs[-max_windows:]

    return [
        WindowSpec(
            window_id=idx,
            window_size=spec.window_size,
            quarter=spec.quarter,
            start_date=spec.start_date,
            end_date=spec.end_date,
        )
        for idx, spec in enumerate(specs, start=1)
    ]


def window_slice(matrix: pd.DataFrame, spec: WindowSpec) -> pd.DataFrame:
    return matrix.loc[(matrix.index >= spec.start_date) & (matrix.index <= spec.end_date)].copy()


def correlation_to_distance(corr: pd.DataFrame) -> pd.DataFrame:
    clean = corr.replace([np.inf, -np.inf], np.nan).fillna(0.0).clip(-1.0, 1.0)
    np.fill_diagonal(clean.values, 1.0)
    distance = np.sqrt(2.0 * (1.0 - clean))
    np.fill_diagonal(distance.values, 0.0)
    return distance


def correlation_to_similarity(corr: pd.DataFrame) -> pd.DataFrame:
    distance = correlation_to_distance(corr)
    similarity = 1.0 - (distance / 2.0)
    similarity = similarity.clip(lower=0.0, upper=1.0)
    np.fill_diagonal(similarity.values, 0.0)
    return similarity


def choose_initial_tetrahedron(similarity: np.ndarray, candidate_pool: int = 40) -> tuple[int, int, int, int]:
    n_nodes = similarity.shape[0]
    if n_nodes < 4:
        raise ValueError("TMFG requires at least four nodes.")
    if n_nodes == 4:
        return (0, 1, 2, 3)

    pool_size = min(max(4, candidate_pool), n_nodes)
    strength = similarity.sum(axis=1)
    candidates = np.argsort(strength)[-pool_size:]
    best_score = -math.inf
    best_combo: tuple[int, int, int, int] | None = None
    for combo in itertools.combinations(map(int, candidates), 4):
        score = 0.0
        for i, j in itertools.combinations(combo, 2):
            score += float(similarity[i, j])
        if score > best_score:
            best_score = score
            best_combo = combo
    if best_combo is None:
        raise RuntimeError("Could not initialize TMFG tetrahedron.")
    return best_combo


def add_weighted_edge(graph: nx.Graph, nodes: list[str], i: int, j: int, corr: np.ndarray, distance: np.ndarray, similarity: np.ndarray) -> None:
    graph.add_edge(
        nodes[i],
        nodes[j],
        correlation=float(corr[i, j]),
        distance=float(distance[i, j]),
        similarity=float(similarity[i, j]),
        weight=float(similarity[i, j]),
    )


def build_tmfg_from_correlation(
    corr: pd.DataFrame,
    initial_tetra_candidates: int = 40,
    distance: pd.DataFrame | None = None,
    similarity: pd.DataFrame | None = None,
) -> nx.Graph:
    """Build a greedy Triangulated Maximally Filtered Graph from correlations."""

    corr = corr.replace([np.inf, -np.inf], np.nan).fillna(0.0).clip(-1.0, 1.0)
    np.fill_diagonal(corr.values, 1.0)
    distance_df = (
        correlation_to_distance(corr)
        if distance is None
        else distance.reindex(index=corr.index, columns=corr.columns).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    )
    similarity_df = (
        correlation_to_similarity(corr)
        if similarity is None
        else similarity.reindex(index=corr.index, columns=corr.columns).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    )
    distance_df = distance_df.clip(lower=0.0)
    similarity_df = similarity_df.clip(lower=0.0, upper=1.0)
    np.fill_diagonal(distance_df.values, 0.0)
    np.fill_diagonal(similarity_df.values, 1.0)

    nodes = list(map(str, corr.columns))
    corr_np = corr.to_numpy(dtype=float)
    distance_np = distance_df.to_numpy(dtype=float)
    similarity_np = similarity_df.to_numpy(dtype=float)

    graph = nx.Graph()
    graph.add_nodes_from(nodes)
    n_nodes = len(nodes)

    if n_nodes < 4:
        for i in range(n_nodes):
            for j in range(i + 1, n_nodes):
                add_weighted_edge(graph, nodes, i, j, corr_np, distance_np, similarity_np)
        return graph

    tetra = choose_initial_tetrahedron(similarity_np, candidate_pool=initial_tetra_candidates)
    for i, j in itertools.combinations(tetra, 2):
        add_weighted_edge(graph, nodes, i, j, corr_np, distance_np, similarity_np)

    unused = np.ones(n_nodes, dtype=bool)
    unused[list(tetra)] = False
    faces: dict[int, tuple[int, int, int]] = {}
    active_faces: set[int] = set()
    heap: list[tuple[float, int, int]] = []
    next_face_id = 0

    def add_face(face: tuple[int, int, int]) -> None:
        nonlocal next_face_id
        face_id = next_face_id
        next_face_id += 1
        faces[face_id] = face
        active_faces.add(face_id)

        candidates = np.flatnonzero(unused)
        if candidates.size == 0:
            return
        face_vertices = np.asarray(face, dtype=int)
        scores = similarity_np[np.ix_(candidates, face_vertices)].sum(axis=1)
        for node_idx, score in zip(candidates, scores, strict=False):
            if math.isfinite(float(score)):
                heapq.heappush(heap, (-float(score), int(node_idx), face_id))

    a, b, c, d = tetra
    for face in ((a, b, c), (a, b, d), (a, c, d), (b, c, d)):
        add_face(face)

    while bool(unused.any()):
        chosen_node: int | None = None
        chosen_face_id: int | None = None
        while heap:
            _negative_score, node_idx, face_id = heapq.heappop(heap)
            if unused[node_idx] and face_id in active_faces:
                chosen_node = node_idx
                chosen_face_id = face_id
                break

        if chosen_node is None or chosen_face_id is None:
            active_face_ids = sorted(active_faces)
            if not active_face_ids:
                raise RuntimeError("TMFG has no active faces before all nodes were inserted.")
            chosen_node = int(np.flatnonzero(unused)[0])
            chosen_face_id = active_face_ids[0]

        face = faces[chosen_face_id]
        unused[chosen_node] = False
        active_faces.remove(chosen_face_id)

        for vertex in face:
            add_weighted_edge(graph, nodes, chosen_node, vertex, corr_np, distance_np, similarity_np)

        x, y, z = face
        add_face((x, y, chosen_node))
        add_face((x, z, chosen_node))
        add_face((y, z, chosen_node))

    return graph


def build_tmfg_network(
    layer_values: pd.DataFrame,
    initial_tetra_candidates: int,
    min_window_observations: int,
    min_variance: float,
) -> tuple[nx.Graph, pd.DataFrame]:
    window = filtered_network_window(layer_values, min_window_observations, min_variance)
    corr = window.corr(method="pearson").replace([np.inf, -np.inf], np.nan).fillna(0.0).clip(-1.0, 1.0)
    np.fill_diagonal(corr.values, 1.0)
    graph = build_tmfg_from_correlation(corr, initial_tetra_candidates=initial_tetra_candidates)
    return graph, corr


def filtered_network_window(
    layer_values: pd.DataFrame,
    min_window_observations: int,
    min_variance: float,
) -> pd.DataFrame:
    observations = layer_values.notna().sum(axis=0)
    variance = layer_values.var(axis=0, skipna=True)
    keep = observations[observations >= min_window_observations].index.intersection(
        variance[variance > min_variance].index
    )
    window = layer_values.loc[:, keep]
    if window.shape[1] < 4:
        raise ValueError("Fewer than four tickers have enough variation in this window.")
    return window


def build_partial_tmfg_network(
    layer_values: pd.DataFrame,
    initial_tetra_candidates: int,
    min_window_observations: int,
    min_variance: float,
    sign_mode: str = PARTIAL_SIGN_MODE,
) -> tuple[nx.Graph, pd.DataFrame]:
    if sign_mode not in PARTIAL_SIGN_MODES:
        raise ValueError(f"PARTIAL_SIGN_MODE must be one of {sorted(PARTIAL_SIGN_MODES)}.")

    try:
        from sklearn.covariance import LedoitWolf
    except ImportError as exc:  # pragma: no cover - depends on runtime environment.
        raise ImportError("sklearn is required for partial-correlation networks.") from exc

    window = filtered_network_window(layer_values, min_window_observations, min_variance)
    clean = window.replace([np.inf, -np.inf], np.nan)
    if clean.isna().any().any():
        medians = clean.median(axis=0, skipna=True)
        clean = clean.fillna(medians)
    values = clean.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Partial-correlation window contains non-finite values after imputation.")

    covariance = LedoitWolf().fit(values).covariance_
    if not np.isfinite(covariance).all():
        raise ValueError("Ledoit-Wolf covariance contains non-finite values.")

    try:
        precision = np.linalg.inv(covariance)
    except np.linalg.LinAlgError as exc:
        raise ValueError("Ledoit-Wolf covariance could not be inverted.") from exc

    diagonal = np.diag(precision)
    if (not np.isfinite(diagonal).all()) or np.any(diagonal <= 1e-12):
        raise ValueError("Precision matrix has non-finite or near-zero diagonal entries.")

    denominator = np.sqrt(np.outer(diagonal, diagonal))
    partial = -precision / denominator
    np.fill_diagonal(partial, 1.0)
    partial = np.clip(partial, -1.0, 1.0)
    if not np.isfinite(partial).all():
        raise ValueError("Partial-correlation matrix contains non-finite values.")

    signed = pd.DataFrame(partial, index=window.columns, columns=window.columns)
    if sign_mode == "abs":
        dependency = signed.abs()
    else:
        dependency = signed.clip(lower=0.0)
    np.fill_diagonal(dependency.values, 1.0)
    distance = correlation_to_distance(dependency)
    graph = build_tmfg_from_correlation(
        signed,
        initial_tetra_candidates=initial_tetra_candidates,
        distance=distance,
        similarity=dependency,
    )
    return graph, signed


def load_reference(reference_file: str | Path | None, sheet_name: str = "Master Expanded") -> pd.DataFrame:
    columns = [
        "ticker",
        "security",
        "gics_sector",
        "gics_sub_industry",
        "in_index_current",
        "ever_removed",
        "classification_status",
        "classification_confidence",
        "sector_change_flag",
    ]
    if reference_file is None:
        return pd.DataFrame(columns=columns)

    path = Path(reference_file)
    if not path.exists():
        LOGGER.warning("Reference file not found: %s", path)
        return pd.DataFrame(columns=columns)

    try:
        if path.suffix.lower() in {".xlsx", ".xlsm", ".xls"}:
            try:
                raw = pd.read_excel(path, sheet_name=sheet_name)
            except ValueError:
                raw = pd.read_excel(path, sheet_name=0)
        elif path.suffix.lower() == ".json":
            with path.open("r", encoding="utf-8") as handle:
                payload = json.load(handle)
            raw = pd.DataFrame(payload.get("master_expanded", payload if isinstance(payload, list) else []))
        else:
            raw = read_table(path)
    except Exception as exc:
        raise RuntimeError(f"Failed reading reference file {path}: {exc}") from exc

    renamed = raw.copy()
    renamed.columns = [snake_case(column) for column in renamed.columns]

    def col(*aliases: str) -> str | None:
        return find_first_column(renamed.columns, aliases)

    ticker_col = col("ticker", "symbol")
    if ticker_col is None:
        LOGGER.warning("Reference file has no ticker column: %s", path)
        return pd.DataFrame(columns=columns)

    out = pd.DataFrame({"ticker": renamed[ticker_col].map(normalize_ticker)})
    mapping = {
        "security": col("security", "company", "company_name", "entity_name"),
        "gics_sector": col("gics_sector", "sector"),
        "gics_sub_industry": col("gics_sub_industry", "gics_subindustry", "sub_industry"),
        "in_index_current": col("in_index_current", "currently_in_index"),
        "ever_removed": col("ever_removed"),
        "classification_status": col("classification_status", "gics_fill_status"),
        "classification_confidence": col("classification_confidence", "gics_fill_confidence"),
        "sector_change_flag": col("sector_change_flag"),
    }
    for target, source in mapping.items():
        out[target] = renamed[source].map(clean_text) if source else ""

    out = out[out["ticker"] != ""].drop_duplicates("ticker", keep="first")
    return out.loc[:, columns].reset_index(drop=True)


def load_valuation_panel(valuation_file: str | Path | None) -> pd.DataFrame:
    columns = ["date", "ticker", "pe_ratio"]
    if valuation_file is None:
        return pd.DataFrame(columns=columns)
    path = Path(valuation_file)
    if not path.exists():
        LOGGER.warning("Valuation file not found: %s", path)
        return pd.DataFrame(columns=columns)

    raw = read_table(path)
    renamed = raw.copy()
    renamed.columns = [snake_case(column) for column in renamed.columns]

    date_col = find_first_column(renamed.columns, DATE_ALIASES + ("quarter_end", "fiscal_quarter_end"))
    ticker_col = find_first_column(renamed.columns, TICKER_ALIASES)
    pe_col = find_first_column(renamed.columns, PE_ALIASES)
    if date_col is not None and (ticker_col is None or pe_col is None):
        value_columns = [column for column in renamed.columns if column != date_col]
        wide = renamed.loc[:, [date_col, *value_columns]].copy()
        wide[date_col] = parse_date_series(wide[date_col], quarter_labels_as_end=True)
        long = wide.melt(id_vars=date_col, var_name="ticker", value_name="pe_ratio")
        long = long.rename(columns={date_col: "date"})
        long["ticker"] = long["ticker"].map(normalize_ticker)
        long["pe_ratio"] = pd.to_numeric(long["pe_ratio"], errors="coerce").replace([np.inf, -np.inf], np.nan)
        valid = long["date"].notna() & (long["ticker"] != "") & long["pe_ratio"].notna()
        return long.loc[valid, ["date", "ticker", "pe_ratio"]].sort_values(["date", "ticker"]).reset_index(drop=True)

    if date_col is None or ticker_col is None or pe_col is None:
        try:
            from valuation_data_common import standardize_valuation_frame, valid_valuation_mask

            standardized, _ = standardize_valuation_frame(raw)
            standardized = standardized.loc[valid_valuation_mask(standardized)]
            renamed = standardized.copy()
            date_col, ticker_col, pe_col = "date", "ticker", "pe_ratio"
        except Exception as exc:
            raise ValueError(
                f"Could not infer date/ticker/PE columns in valuation file {path}. "
                f"Available columns: {list(raw.columns)}"
            ) from exc

    out = pd.DataFrame(
        {
            "date": parse_date_series(renamed[date_col], quarter_labels_as_end=True),
            "ticker": renamed[ticker_col].map(normalize_ticker),
            "pe_ratio": pd.to_numeric(renamed[pe_col], errors="coerce").replace([np.inf, -np.inf], np.nan),
        }
    )
    out = out[out["date"].notna() & (out["ticker"] != "") & out["pe_ratio"].notna()]
    return out.sort_values(["date", "ticker"]).reset_index(drop=True)


def valuation_asof(valuation: pd.DataFrame, tickers: Sequence[str], end_date: pd.Timestamp, stale_quarters: int) -> dict[str, float]:
    if valuation.empty:
        return {ticker: np.nan for ticker in tickers}

    current = valuation[valuation["date"] <= end_date].copy()
    if stale_quarters > 0:
        cutoff = end_date - pd.DateOffset(months=stale_quarters * 3 + 1)
        current = current[current["date"] >= cutoff]
    if current.empty:
        return {ticker: np.nan for ticker in tickers}

    latest = (
        current.sort_values(["ticker", "date"])
        .drop_duplicates("ticker", keep="last")
        .set_index("ticker")["pe_ratio"]
    )
    return {ticker: float(latest[ticker]) if ticker in latest.index else np.nan for ticker in tickers}


def cumulative_returns_for_window(returns_window: pd.DataFrame, tickers: Sequence[str]) -> dict[str, float]:
    out: dict[str, float] = {}
    for ticker in tickers:
        if ticker not in returns_window.columns:
            out[ticker] = np.nan
            continue
        series = pd.to_numeric(returns_window[ticker], errors="coerce").dropna()
        if series.empty:
            out[ticker] = np.nan
        else:
            out[ticker] = float((1.0 + series).prod() - 1.0)
    return out


def attach_node_attributes(
    graph: nx.Graph,
    reference: pd.DataFrame,
    valuation: pd.DataFrame,
    returns_window: pd.DataFrame,
    end_date: pd.Timestamp,
    valuation_stale_quarters: int,
) -> None:
    tickers = list(map(str, graph.nodes()))
    reference_map = reference.set_index("ticker").to_dict("index") if not reference.empty else {}
    pe_map = valuation_asof(valuation, tickers, end_date=end_date, stale_quarters=valuation_stale_quarters)
    cumulative_return_map = cumulative_returns_for_window(returns_window, tickers)

    for ticker in tickers:
        row = reference_map.get(ticker, {})
        graph.nodes[ticker].update(
            {
                "security": row.get("security", ""),
                "gics_sector": row.get("gics_sector", ""),
                "gics_sub_industry": row.get("gics_sub_industry", ""),
                "in_index_current": row.get("in_index_current", ""),
                "ever_removed": row.get("ever_removed", ""),
                "classification_status": row.get("classification_status", ""),
                "classification_confidence": row.get("classification_confidence", ""),
                "sector_change_flag": row.get("sector_change_flag", ""),
                "pe_ratio": pe_map.get(ticker, np.nan),
                "cumulative_return": cumulative_return_map.get(ticker, np.nan),
            }
        )


def average_shortest_path_length_safe(graph: nx.Graph, weight: str = "distance") -> float:
    if graph.number_of_nodes() <= 1:
        return float("nan")
    if nx.is_connected(graph):
        return float(nx.average_shortest_path_length(graph, weight=weight))

    total_weighted_length = 0.0
    total_pairs = 0
    for component_nodes in nx.connected_components(graph):
        component = graph.subgraph(component_nodes)
        n_nodes = component.number_of_nodes()
        if n_nodes <= 1:
            continue
        n_pairs = n_nodes * (n_nodes - 1)
        total_pairs += n_pairs
        total_weighted_length += nx.average_shortest_path_length(component, weight=weight) * n_pairs
    return float(total_weighted_length / total_pairs) if total_pairs else float("nan")


def safe_attribute_assortativity(graph: nx.Graph, attribute: str) -> float:
    try:
        if graph.number_of_edges() == 0:
            return float("nan")
        graph_copy = graph.copy()
        for node in graph_copy.nodes():
            value = graph_copy.nodes[node].get(attribute, "")
            graph_copy.nodes[node][attribute] = value if value else "Unknown"
        return float(nx.attribute_assortativity_coefficient(graph_copy, attribute))
    except Exception:
        return float("nan")


def graph_edge_summary(graph: nx.Graph) -> dict[str, float]:
    edges = list(graph.edges(data=True))
    if not edges:
        return {
            "mean_edge_correlation": float("nan"),
            "median_edge_correlation": float("nan"),
            "mean_edge_similarity": float("nan"),
            "median_edge_similarity": float("nan"),
            "mean_edge_distance": float("nan"),
        }
    corr = pd.Series([data.get("correlation", np.nan) for _, _, data in edges], dtype=float)
    sim = pd.Series([data.get("similarity", np.nan) for _, _, data in edges], dtype=float)
    dist = pd.Series([data.get("distance", np.nan) for _, _, data in edges], dtype=float)
    return {
        "mean_edge_correlation": float(corr.mean(skipna=True)),
        "median_edge_correlation": float(corr.median(skipna=True)),
        "mean_edge_similarity": float(sim.mean(skipna=True)),
        "median_edge_similarity": float(sim.median(skipna=True)),
        "mean_edge_distance": float(dist.mean(skipna=True)),
    }


def attribute_modularity(graph: nx.Graph, attribute: str, weight: str = "similarity") -> float:
    groups: dict[str, set[str]] = {}
    for node, data in graph.nodes(data=True):
        value = clean_text(data.get(attribute, ""))
        if value:
            groups.setdefault(value, set()).add(str(node))
    communities = [nodes for nodes in groups.values() if nodes]
    labelled_nodes = set().union(*communities) if communities else set()
    if len(labelled_nodes) < 2:
        return float("nan")
    subgraph = graph.subgraph(labelled_nodes)
    if subgraph.number_of_edges() == 0 or len(communities) <= 1:
        return float("nan")
    try:
        return float(nx.algorithms.community.modularity(subgraph, communities, weight=weight))
    except Exception:
        return float("nan")


def calculate_node_metrics(graph: nx.Graph) -> pd.DataFrame:
    degree = dict(graph.degree())
    degree_centrality = nx.degree_centrality(graph)
    strength = {
        node: sum(float(data.get("similarity", 0.0)) for _, _, data in graph.edges(node, data=True))
        for node in graph.nodes()
    }
    avg_neighbor_similarity = {
        node: (
            np.mean([float(data.get("similarity", np.nan)) for _, _, data in graph.edges(node, data=True)])
            if degree[node]
            else np.nan
        )
        for node in graph.nodes()
    }
    avg_neighbor_correlation = {
        node: (
            np.mean([float(data.get("correlation", np.nan)) for _, _, data in graph.edges(node, data=True)])
            if degree[node]
            else np.nan
        )
        for node in graph.nodes()
    }
    betweenness = nx.betweenness_centrality(graph, weight="distance", normalized=True)
    closeness = nx.closeness_centrality(graph, distance="distance")
    clustering = nx.clustering(graph, weight="similarity")
    try:
        eigenvector = nx.eigenvector_centrality(graph, weight="similarity", max_iter=1000, tol=1e-6)
    except Exception:
        eigenvector = {node: np.nan for node in graph.nodes()}

    rows: list[dict[str, Any]] = []
    for node, data in graph.nodes(data=True):
        rows.append(
            {
                "ticker": str(node),
                "security": data.get("security", ""),
                "gics_sector": data.get("gics_sector", ""),
                "gics_sub_industry": data.get("gics_sub_industry", ""),
                "in_index_current": data.get("in_index_current", ""),
                "ever_removed": data.get("ever_removed", ""),
                "classification_status": data.get("classification_status", ""),
                "classification_confidence": data.get("classification_confidence", ""),
                "sector_change_flag": data.get("sector_change_flag", ""),
                "pe_ratio": data.get("pe_ratio", np.nan),
                "cumulative_return": data.get("cumulative_return", np.nan),
                "degree": int(degree.get(node, 0)),
                "degree_centrality": float(degree_centrality.get(node, np.nan)),
                "strength": float(strength.get(node, np.nan)),
                "betweenness_centrality": float(betweenness.get(node, np.nan)),
                "closeness_centrality": float(closeness.get(node, np.nan)),
                "eigenvector_centrality": float(eigenvector.get(node, np.nan)),
                "clustering": float(clustering.get(node, np.nan)),
                "avg_neighbor_similarity": float(avg_neighbor_similarity.get(node, np.nan)),
                "avg_neighbor_correlation": float(avg_neighbor_correlation.get(node, np.nan)),
            }
        )
    return pd.DataFrame(rows).sort_values("ticker").reset_index(drop=True)


def calculate_graph_metrics(graph: nx.Graph) -> dict[str, Any]:
    return {
        "n_nodes": int(graph.number_of_nodes()),
        "n_edges": int(graph.number_of_edges()),
        "density": float(nx.density(graph)),
        "avg_shortest_path_length": average_shortest_path_length_safe(graph, weight="distance"),
        "avg_clustering": float(nx.average_clustering(graph, weight="similarity")),
        "transitivity": float(nx.transitivity(graph)),
        "is_connected": bool(nx.is_connected(graph)) if graph.number_of_nodes() else False,
        "gics_sector_assortativity": safe_attribute_assortativity(graph, "gics_sector"),
        "gics_sub_industry_assortativity": safe_attribute_assortativity(graph, "gics_sub_industry"),
        "gics_sector_modularity": attribute_modularity(graph, "gics_sector", weight="similarity"),
        "gics_sub_industry_modularity": attribute_modularity(graph, "gics_sub_industry", weight="similarity"),
        **graph_edge_summary(graph),
    }


def communities_to_mapping(communities: Iterable[set[str]]) -> dict[str, int]:
    mapping: dict[str, int] = {}
    for community_id, nodes in enumerate(communities):
        for node in nodes:
            mapping[str(node)] = community_id
    return mapping


def mapping_to_communities(mapping: dict[str, int]) -> list[set[str]]:
    grouped: dict[int, set[str]] = {}
    for node, community_id in mapping.items():
        grouped.setdefault(int(community_id), set()).add(str(node))
    return [grouped[key] for key in sorted(grouped)]


def detect_leiden_communities(graph: nx.Graph, seed: int, weight: str) -> dict[str, int]:
    try:
        import igraph as ig  # type: ignore
        import leidenalg  # type: ignore
    except ImportError as exc:
        raise ImportError("Leiden requires packages 'igraph' and 'leidenalg'.") from exc

    nodes = list(map(str, graph.nodes()))
    node_to_idx = {node: idx for idx, node in enumerate(nodes)}
    edges = [(node_to_idx[str(u)], node_to_idx[str(v)]) for u, v in graph.edges()]
    ig_graph = ig.Graph(n=len(nodes), edges=edges, directed=False)
    ig_graph.vs["name"] = nodes
    weights = [float(graph[u][v].get(weight, 1.0)) for u, v in graph.edges()]
    ig_graph.es[weight] = weights
    partition = leidenalg.find_partition(
        ig_graph,
        leidenalg.ModularityVertexPartition,
        weights=ig_graph.es[weight],
        seed=seed,
    )
    return communities_to_mapping({nodes[index] for index in community} for community in partition)


def detect_louvain_communities(graph: nx.Graph, seed: int, weight: str) -> dict[str, int]:
    try:
        import community as community_louvain  # type: ignore

        return {
            str(node): int(community_id)
            for node, community_id in community_louvain.best_partition(
                graph,
                weight=weight,
                random_state=seed,
            ).items()
        }
    except ImportError:
        pass

    louvain = getattr(nx.algorithms.community, "louvain_communities", None)
    if louvain is None:
        raise ImportError("Louvain requires python-louvain or a NetworkX version with louvain_communities.")
    communities = louvain(graph, weight=weight, seed=seed)
    return communities_to_mapping(set(map(str, community)) for community in communities)


def detect_greedy_modularity_communities(graph: nx.Graph, seed: int, weight: str) -> dict[str, int]:
    del seed
    communities = nx.algorithms.community.greedy_modularity_communities(graph, weight=weight)
    return communities_to_mapping(set(map(str, community)) for community in communities)


def detect_label_propagation_communities(graph: nx.Graph, seed: int, weight: str) -> dict[str, int]:
    communities = nx.algorithms.community.asyn_lpa_communities(graph, weight=weight, seed=seed)
    return communities_to_mapping(set(map(str, community)) for community in communities)


def calculate_modularity(graph: nx.Graph, mapping: dict[str, int], weight: str = "similarity") -> float:
    communities = mapping_to_communities(mapping)
    if graph.number_of_edges() == 0 or len(communities) <= 1:
        return float("nan")
    try:
        return float(nx.algorithms.community.modularity(graph, communities, weight=weight))
    except Exception:
        return float("nan")


def detect_communities(graph: nx.Graph, method: str, seed: int, weight: str = "similarity") -> dict[str, int]:
    normalized = method.lower().strip().replace("-", "_")
    aliases = {
        "label": "label_propagation",
        "lpa": "label_propagation",
        "greedy": "greedy_modularity",
        "greedy_mod": "greedy_modularity",
    }
    normalized = aliases.get(normalized, normalized)
    detectors = {
        "leiden": detect_leiden_communities,
        "louvain": detect_louvain_communities,
        "greedy_modularity": detect_greedy_modularity_communities,
        "label_propagation": detect_label_propagation_communities,
    }
    if normalized not in detectors:
        raise ValueError(f"Unknown community method {method!r}; choose from {sorted(detectors)}")
    return detectors[normalized](graph, seed=seed, weight=weight)


def contingency_metrics(labels_a: dict[str, Any], labels_b: dict[str, Any]) -> dict[str, float | int]:
    common = [
        node
        for node in sorted(set(labels_a) & set(labels_b))
        if clean_text(labels_a.get(node, "")) != "" and clean_text(labels_b.get(node, "")) != ""
    ]
    if not common:
        return {"n_labelled": 0, "purity": np.nan, "nmi": np.nan, "ari": np.nan}

    a = pd.Series([str(labels_a[node]) for node in common], dtype="string")
    b = pd.Series([str(labels_b[node]) for node in common], dtype="string")
    table = pd.crosstab(a, b)
    counts = table.to_numpy(dtype=float)
    n = float(counts.sum())
    if n == 0:
        return {"n_labelled": 0, "purity": np.nan, "nmi": np.nan, "ari": np.nan}

    purity = float(counts.max(axis=1).sum() / n)
    row_sums = counts.sum(axis=1)
    col_sums = counts.sum(axis=0)

    with np.errstate(divide="ignore", invalid="ignore"):
        expected = np.outer(row_sums, col_sums) / n
        valid = (counts > 0) & (expected > 0)
        mutual_info = float((counts[valid] / n * np.log(counts[valid] / expected[valid])).sum())
        probs_a = row_sums[row_sums > 0] / n
        probs_b = col_sums[col_sums > 0] / n
        entropy_a = float(-(probs_a * np.log(probs_a)).sum())
        entropy_b = float(-(probs_b * np.log(probs_b)).sum())
    nmi = float(2.0 * mutual_info / (entropy_a + entropy_b)) if (entropy_a + entropy_b) > 0 else np.nan

    def comb2(values: np.ndarray | float) -> np.ndarray | float:
        return values * (values - 1.0) / 2.0

    total_pairs = float(comb2(n))
    if total_pairs == 0:
        ari = np.nan
    else:
        sum_cells = float(comb2(counts).sum())
        sum_rows = float(comb2(row_sums).sum())
        sum_cols = float(comb2(col_sums).sum())
        expected_index = sum_rows * sum_cols / total_pairs
        max_index = 0.5 * (sum_rows + sum_cols)
        denom = max_index - expected_index
        ari = float((sum_cells - expected_index) / denom) if denom else np.nan

    return {"n_labelled": int(n), "purity": purity, "nmi": nmi, "ari": ari}


def gics_label_maps(graph: nx.Graph) -> tuple[dict[str, str], dict[str, str]]:
    sector = {
        str(node): clean_text(data.get("gics_sector", ""))
        for node, data in graph.nodes(data=True)
        if clean_text(data.get("gics_sector", ""))
    }
    sub_industry = {
        str(node): clean_text(data.get("gics_sub_industry", ""))
        for node, data in graph.nodes(data=True)
        if clean_text(data.get("gics_sub_industry", ""))
    }
    return sector, sub_industry


def community_summary_rows(
    layer: str,
    window: WindowSpec,
    method: str,
    mapping: dict[str, int],
    node_metrics: pd.DataFrame,
) -> list[dict[str, Any]]:
    enriched = node_metrics.merge(
        pd.DataFrame({"ticker": list(mapping.keys()), "community_id": list(mapping.values())}),
        on="ticker",
        how="inner",
    )
    rows: list[dict[str, Any]] = []
    for community_id, group in enriched.groupby("community_id", dropna=False):
        sector_counts = group["gics_sector"].replace("", np.nan).dropna().value_counts()
        sub_counts = group["gics_sub_industry"].replace("", np.nan).dropna().value_counts()
        top_sector = str(sector_counts.index[0]) if not sector_counts.empty else ""
        top_sub = str(sub_counts.index[0]) if not sub_counts.empty else ""
        rows.append(
            {
                "layer": layer,
                "window_size": window.window_size,
                "window_id": window.window_id,
                "quarter": window.quarter,
                "start_date": window.start_date.date().isoformat(),
                "end_date": window.end_date.date().isoformat(),
                "community_method": method,
                "community_id": int(community_id),
                "size": int(len(group)),
                "dominant_gics_sector": top_sector,
                "dominant_gics_sector_share": float(sector_counts.iloc[0] / len(group)) if not sector_counts.empty else np.nan,
                "dominant_gics_sub_industry": top_sub,
                "dominant_gics_sub_industry_share": float(sub_counts.iloc[0] / len(group)) if not sub_counts.empty else np.nan,
                "mean_pe_ratio": float(group["pe_ratio"].mean(skipna=True)),
                "median_pe_ratio": float(group["pe_ratio"].median(skipna=True)),
                "mean_cumulative_return": float(group["cumulative_return"].mean(skipna=True)),
                "median_cumulative_return": float(group["cumulative_return"].median(skipna=True)),
                "mean_degree": float(group["degree"].mean(skipna=True)),
                "mean_strength": float(group["strength"].mean(skipna=True)),
                "mean_betweenness_centrality": float(group["betweenness_centrality"].mean(skipna=True)),
            }
        )
    return rows


def analyze_one_network(
    layer: str,
    spec: WindowSpec,
    layer_window: pd.DataFrame,
    returns_window: pd.DataFrame,
    reference: pd.DataFrame,
    valuation: pd.DataFrame,
    initial_tetra_candidates: int,
    min_window_observations: int,
    min_variance: float,
    valuation_stale_quarters: int,
    partial_sign_mode: str = PARTIAL_SIGN_MODE,
) -> NetworkResult:
    if layer == "partial":
        graph, corr = build_partial_tmfg_network(
            layer_window,
            initial_tetra_candidates=initial_tetra_candidates,
            min_window_observations=min_window_observations,
            min_variance=min_variance,
            sign_mode=partial_sign_mode,
        )
    else:
        graph, corr = build_tmfg_network(
            layer_window,
            initial_tetra_candidates=initial_tetra_candidates,
            min_window_observations=min_window_observations,
            min_variance=min_variance,
        )
    attach_node_attributes(
        graph,
        reference=reference,
        valuation=valuation,
        returns_window=returns_window,
        end_date=spec.end_date,
        valuation_stale_quarters=valuation_stale_quarters,
    )
    node_metrics = calculate_node_metrics(graph)
    graph_metrics = calculate_graph_metrics(graph)
    return NetworkResult(
        layer=layer,
        window=spec,
        graph=graph,
        correlation=corr,
        node_metrics=node_metrics,
        graph_metrics=graph_metrics,
    )


def edge_rows_for_result(result: NetworkResult) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for source, target, data in result.graph.edges(data=True):
        left, right = sorted((str(source), str(target)))
        rows.append(
            {
                "layer": result.layer,
                "window_size": result.window.window_size,
                "window_id": result.window.window_id,
                "quarter": result.window.quarter,
                "start_date": result.window.start_date.date().isoformat(),
                "end_date": result.window.end_date.date().isoformat(),
                "source": left,
                "target": right,
                "correlation": float(data.get("correlation", np.nan)),
                "similarity": float(data.get("similarity", np.nan)),
                "distance": float(data.get("distance", np.nan)),
            }
        )
    return rows


def node_rows_for_result(result: NetworkResult) -> pd.DataFrame:
    out = result.node_metrics.copy()
    out.insert(0, "end_date", result.window.end_date.date().isoformat())
    out.insert(0, "start_date", result.window.start_date.date().isoformat())
    out.insert(0, "quarter", result.window.quarter)
    out.insert(0, "window_id", result.window.window_id)
    out.insert(0, "window_size", result.window.window_size)
    out.insert(0, "layer", result.layer)
    return out


def graph_row_for_method(
    result: NetworkResult,
    method: str,
    mapping: dict[str, int],
) -> dict[str, Any]:
    sector_labels, sub_labels = gics_label_maps(result.graph)
    community_labels = {node: community for node, community in mapping.items()}
    sector_alignment = contingency_metrics(community_labels, sector_labels)
    sub_alignment = contingency_metrics(community_labels, sub_labels)
    row = {
        "layer": result.layer,
        "window_size": result.window.window_size,
        "window_id": result.window.window_id,
        "quarter": result.window.quarter,
        "start_date": result.window.start_date.date().isoformat(),
        "end_date": result.window.end_date.date().isoformat(),
        "community_method": method,
        "n_communities": int(len(set(mapping.values()))),
        "community_modularity": calculate_modularity(result.graph, mapping, weight="similarity"),
        **result.graph_metrics,
        "gics_sector_labelled_nodes": sector_alignment["n_labelled"],
        "gics_sector_purity": sector_alignment["purity"],
        "gics_sector_nmi": sector_alignment["nmi"],
        "gics_sector_ari": sector_alignment["ari"],
        "gics_sub_industry_labelled_nodes": sub_alignment["n_labelled"],
        "gics_sub_industry_purity": sub_alignment["purity"],
        "gics_sub_industry_nmi": sub_alignment["nmi"],
        "gics_sub_industry_ari": sub_alignment["ari"],
    }
    return row


def community_assignment_rows(
    result: NetworkResult,
    method: str,
    mapping: dict[str, int],
) -> list[dict[str, Any]]:
    return [
        {
            "layer": result.layer,
            "window_size": result.window.window_size,
            "window_id": result.window.window_id,
            "quarter": result.window.quarter,
            "start_date": result.window.start_date.date().isoformat(),
            "end_date": result.window.end_date.date().isoformat(),
            "community_method": method,
            "ticker": ticker,
            "community_id": int(community_id),
        }
        for ticker, community_id in sorted(mapping.items())
    ]


def summarize_industry_distribution(node_metrics: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    if node_metrics.empty:
        return pd.DataFrame(), pd.DataFrame()

    metrics = [column for column in (*NODE_METRIC_COLUMNS, *NODE_ATTRIBUTE_COLUMNS) if column in node_metrics.columns]
    grouped = node_metrics[node_metrics["gics_sector"].fillna("") != ""].copy()
    if grouped.empty:
        return pd.DataFrame(), pd.DataFrame()

    agg_spec: dict[str, list[str]] = {column: ["mean", "std", "median", "min", "max"] for column in metrics}
    windowed = (
        grouped.groupby(["layer", "window_size", "window_id", "quarter", "end_date", "gics_sector"], dropna=False)
        .agg(node_count=("ticker", "nunique"), **{f"{metric}_{stat}": (metric, stat) for metric, stats in agg_spec.items() for stat in stats})
        .reset_index()
    )
    overall = (
        grouped.groupby(["layer", "window_size", "gics_sector"], dropna=False)
        .agg(node_window_count=("ticker", "size"), unique_tickers=("ticker", "nunique"), **{f"{metric}_{stat}": (metric, stat) for metric, stats in agg_spec.items() for stat in stats})
        .reset_index()
    )
    return windowed, overall


def safe_correlation(frame: pd.DataFrame, left: str, right: str, method: str, min_count: int) -> tuple[float, int]:
    pair = frame[[left, right]].replace([np.inf, -np.inf], np.nan).dropna()
    if len(pair) < min_count:
        return float("nan"), int(len(pair))
    if method == "spearman":
        left_values = pair[left].rank(method="average")
        right_values = pair[right].rank(method="average")
        return float(left_values.corr(right_values, method="pearson")), int(len(pair))
    return float(pair[left].corr(pair[right], method=method)), int(len(pair))


def attribute_topology_links(node_metrics: pd.DataFrame, min_group_size: int = 5) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    if node_metrics.empty:
        return pd.DataFrame()

    metric_columns = [column for column in NODE_METRIC_COLUMNS if column in node_metrics.columns]
    attribute_columns = [column for column in NODE_ATTRIBUTE_COLUMNS if column in node_metrics.columns]

    def add_rows(scope: str, group_key: dict[str, Any], group: pd.DataFrame) -> None:
        for attribute in attribute_columns:
            for metric in metric_columns:
                pearson, n = safe_correlation(group, attribute, metric, "pearson", min_group_size)
                spearman, _ = safe_correlation(group, attribute, metric, "spearman", min_group_size)
                rows.append(
                    {
                        "scope": scope,
                        **group_key,
                        "attribute": attribute,
                        "topology_metric": metric,
                        "n_observations": n,
                        "pearson_corr": pearson,
                        "spearman_corr": spearman,
                    }
                )

    for keys, group in node_metrics.groupby(["layer", "window_size", "window_id", "quarter", "end_date"], dropna=False):
        layer, window_size, window_id, quarter, end_date = keys
        add_rows(
            "all_nodes_window",
            {
                "layer": layer,
                "window_size": window_size,
                "window_id": window_id,
                "quarter": quarter,
                "end_date": end_date,
                "gics_sector": "",
            },
            group,
        )
        for sector, sector_group in group.groupby("gics_sector", dropna=False):
            if clean_text(sector) and len(sector_group) >= min_group_size:
                add_rows(
                    "industry_window",
                    {
                        "layer": layer,
                        "window_size": window_size,
                        "window_id": window_id,
                        "quarter": quarter,
                        "end_date": end_date,
                        "gics_sector": sector,
                    },
                    sector_group,
                )

    for (layer, window_size), group in node_metrics.groupby(["layer", "window_size"], dropna=False):
        add_rows(
            "all_nodes_overall",
            {
                "layer": layer,
                "window_size": window_size,
                "window_id": "",
                "quarter": "",
                "end_date": "",
                "gics_sector": "",
            },
            group,
        )
        for sector, sector_group in group.groupby("gics_sector", dropna=False):
            if clean_text(sector) and len(sector_group) >= min_group_size:
                add_rows(
                    "industry_overall",
                    {
                        "layer": layer,
                        "window_size": window_size,
                        "window_id": "",
                        "quarter": "",
                        "end_date": "",
                        "gics_sector": sector,
                    },
                    sector_group,
                )

    return pd.DataFrame(rows)


def community_stability(node_communities: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    if node_communities.empty:
        return pd.DataFrame()

    for (layer, window_size, method), group in node_communities.groupby(
        ["layer", "window_size", "community_method"],
        dropna=False,
    ):
        windows = sorted(group["window_id"].unique())
        by_window = {
            window_id: group[group["window_id"] == window_id].set_index("ticker")["community_id"].to_dict()
            for window_id in windows
        }
        date_by_window = group.drop_duplicates("window_id").set_index("window_id")["end_date"].to_dict()
        for previous_id, current_id in zip(windows[:-1], windows[1:], strict=False):
            previous = {ticker: str(value) for ticker, value in by_window[previous_id].items()}
            current = {ticker: str(value) for ticker, value in by_window[current_id].items()}
            common = set(previous) & set(current)
            union = set(previous) | set(current)
            scores = contingency_metrics(previous, current)
            rows.append(
                {
                    "comparison": "consecutive_windows",
                    "layer": layer,
                    "window_size": int(window_size),
                    "community_method": method,
                    "previous_window_id": int(previous_id),
                    "current_window_id": int(current_id),
                    "previous_end_date": date_by_window.get(previous_id, ""),
                    "current_end_date": date_by_window.get(current_id, ""),
                    "n_common_nodes": int(len(common)),
                    "node_jaccard": float(len(common) / len(union)) if union else np.nan,
                    "community_nmi": scores["nmi"],
                    "community_ari": scores["ari"],
                    "community_purity": scores["purity"],
                }
            )

    return pd.DataFrame(rows)


def cross_layer_community_stability(node_communities: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    if node_communities.empty or node_communities["layer"].nunique() < 2:
        return pd.DataFrame()

    for (window_size, window_id, method), group in node_communities.groupby(
        ["window_size", "window_id", "community_method"],
        dropna=False,
    ):
        layers = sorted(group["layer"].unique())
        for left_layer, right_layer in itertools.combinations(layers, 2):
            left = group[group["layer"] == left_layer].set_index("ticker")["community_id"].astype(str).to_dict()
            right = group[group["layer"] == right_layer].set_index("ticker")["community_id"].astype(str).to_dict()
            common = set(left) & set(right)
            union = set(left) | set(right)
            scores = contingency_metrics(left, right)
            end_date = group["end_date"].iloc[0] if "end_date" in group else ""
            rows.append(
                {
                    "comparison": "same_window_cross_layer",
                    "window_size": int(window_size),
                    "window_id": int(window_id),
                    "end_date": end_date,
                    "community_method": method,
                    "left_layer": left_layer,
                    "right_layer": right_layer,
                    "n_common_nodes": int(len(common)),
                    "node_jaccard": float(len(common) / len(union)) if union else np.nan,
                    "community_nmi": scores["nmi"],
                    "community_ari": scores["ari"],
                    "community_purity": scores["purity"],
                }
            )
    return pd.DataFrame(rows)


def edge_set(frame: pd.DataFrame) -> set[tuple[str, str]]:
    return {tuple(sorted((str(row.source), str(row.target)))) for row in frame.itertuples(index=False)}


def network_stability(edge_list: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    if edge_list.empty:
        return pd.DataFrame()

    for (layer, window_size), group in edge_list.groupby(["layer", "window_size"], dropna=False):
        windows = sorted(group["window_id"].unique())
        by_window = {window_id: edge_set(group[group["window_id"] == window_id]) for window_id in windows}
        date_by_window = group.drop_duplicates("window_id").set_index("window_id")["end_date"].to_dict()
        for previous_id, current_id in zip(windows[:-1], windows[1:], strict=False):
            left = by_window[previous_id]
            right = by_window[current_id]
            union = left | right
            intersection = left & right
            rows.append(
                {
                    "comparison": "consecutive_windows",
                    "layer": layer,
                    "window_size": int(window_size),
                    "previous_window_id": int(previous_id),
                    "current_window_id": int(current_id),
                    "previous_end_date": date_by_window.get(previous_id, ""),
                    "current_end_date": date_by_window.get(current_id, ""),
                    "previous_edges": int(len(left)),
                    "current_edges": int(len(right)),
                    "common_edges": int(len(intersection)),
                    "edge_jaccard": float(len(intersection) / len(union)) if union else np.nan,
                }
            )

    if edge_list["layer"].nunique() >= 2:
        for (window_size, window_id), group in edge_list.groupby(["window_size", "window_id"], dropna=False):
            layers = sorted(group["layer"].unique())
            for left_layer, right_layer in itertools.combinations(layers, 2):
                left = edge_set(group[group["layer"] == left_layer])
                right = edge_set(group[group["layer"] == right_layer])
                union = left | right
                intersection = left & right
                rows.append(
                    {
                        "comparison": "same_window_cross_layer",
                        "layer": f"{left_layer}_vs_{right_layer}",
                        "window_size": int(window_size),
                        "previous_window_id": int(window_id),
                        "current_window_id": int(window_id),
                        "previous_end_date": group["end_date"].iloc[0] if "end_date" in group else "",
                        "current_end_date": group["end_date"].iloc[0] if "end_date" in group else "",
                        "previous_edges": int(len(left)),
                        "current_edges": int(len(right)),
                        "common_edges": int(len(intersection)),
                        "edge_jaccard": float(len(intersection) / len(union)) if union else np.nan,
                    }
                )

    return pd.DataFrame(rows)


def json_ready(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [json_ready(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, pd.Timestamp):
        return None if pd.isna(value) else value.isoformat()
    if isinstance(value, np.ndarray):
        return json_ready(value.tolist())
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        value = float(value)
    if isinstance(value, float):
        return value if np.isfinite(value) else None
    if pd.isna(value):
        return None
    return value


def write_json(path: str | Path, payload: dict[str, Any]) -> Path:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(json_ready(payload), handle, indent=2, sort_keys=True)
        handle.write("\n")
    return output_path


def run_temporal_tmfg_pipeline(
    return_input_file: str | Path | None = None,
    return_input_dir: str | Path | None = DEFAULT_INPUT_DIR,
    valuation_file: str | Path | None = DEFAULT_VALUATION_FILE,
    reference_file: str | Path | None = DEFAULT_REFERENCE_FILE,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    return_pattern: str = "price_*.parquet",
    return_column: str | None = None,
    layers: Sequence[str] = ("return", "partial"),
    window_size: int = 126,
    window_sizes: Sequence[int] | None = None,
    max_windows: int | None = 84,
    window_selection: str = "last",
    return_transform: str = "none",
    partial_sign_mode: str = PARTIAL_SIGN_MODE,
    max_ticker_missing_fraction: float = 0.20,
    max_date_missing_fraction: float = 0.20,
    imputation_method: str = "ffill_then_ticker_median",
    ffill_limit: int = 5,
    min_variance: float = 1e-12,
    min_window_observations: int = 60,
    initial_tetra_candidates: int = 40,
    valuation_stale_quarters: int = 8,
    community_methods: Sequence[str] = ("leiden", "louvain", "greedy_modularity", "label_propagation"),
    seed: int = 42,
    fail_on_community_error: bool = False,
    min_industry_group_size: int = 5,
) -> dict[str, Path]:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    requested_layers = [layer.lower().strip() for layer in layers]
    if "return" not in requested_layers:
        raise ValueError("The return layer is required so cumulative return attributes can be calculated.")
    if any(layer not in {"return", "partial"} for layer in requested_layers):
        raise ValueError("layers must contain only return and/or partial.")
    if partial_sign_mode not in PARTIAL_SIGN_MODES:
        raise ValueError(f"PARTIAL_SIGN_MODE must be one of {sorted(PARTIAL_SIGN_MODES)}.")

    mount_google_drive_if_colab([return_input_file, return_input_dir, valuation_file, reference_file, output_dir])

    reports: dict[str, Any] = {"layers": {}, "skipped_windows": [], "community_errors": []}
    matrices: dict[str, pd.DataFrame] = {}

    return_matrix, return_report = prepare_measure_matrix(
        measure="return",
        input_file=return_input_file,
        input_dir=None if return_input_file else return_input_dir,
        pattern=return_pattern,
        value_column=return_column,
        transform=return_transform,
        max_ticker_missing_fraction=max_ticker_missing_fraction,
        max_date_missing_fraction=max_date_missing_fraction,
        imputation_method=imputation_method,
        ffill_limit=ffill_limit,
        min_variance=min_variance,
    )
    matrices["return"] = return_matrix
    reports["layers"]["return"] = return_report
    if "partial" in requested_layers:
        matrices["partial"] = return_matrix
        reports["layers"]["partial"] = {
            "source_layer": "return",
            "partial_sign_mode": partial_sign_mode,
        }

    reference = load_reference(reference_file)
    valuation = load_valuation_panel(valuation_file)
    reports["reference_rows"] = int(len(reference))
    reports["valuation_rows"] = int(len(valuation))

    common_index = common_trading_index([matrices[layer] for layer in requested_layers])
    matrices = {layer: matrix.loc[common_index] for layer, matrix in matrices.items()}
    effective_window_sizes = [int(size) for size in (window_sizes or [window_size])]
    windows: list[WindowSpec] = []
    window_counts: dict[int, int] = {}
    for effective_window_size in effective_window_sizes:
        selected_windows = select_quarterly_windows(
            common_index,
            window_size=effective_window_size,
            max_windows=max_windows,
            selection=window_selection,
        )
        windows.extend(selected_windows)
        window_counts[int(effective_window_size)] = len(selected_windows)
    if not windows:
        raise ValueError("No quarterly windows could be formed after the configured lookback requirements.")
    reports["window_count"] = len(windows)
    reports["window_counts"] = window_counts
    reports["first_window_end"] = windows[0].end_date
    reports["last_window_end"] = windows[-1].end_date

    node_metric_frames: list[pd.DataFrame] = []
    edge_rows: list[dict[str, Any]] = []
    graph_rows: list[dict[str, Any]] = []
    community_rows: list[dict[str, Any]] = []
    community_summary: list[dict[str, Any]] = []

    total_jobs = len(requested_layers) * len(windows)
    LOGGER.info("Building %d TMFG networks: %d layers x %d quarterly windows", total_jobs, len(requested_layers), len(windows))

    for layer in requested_layers:
        for spec in tqdm(windows, desc=f"TMFG {layer}", unit="network"):
            layer_window = window_slice(matrices[layer], spec)
            returns_window = window_slice(matrices["return"], spec)
            try:
                result = analyze_one_network(
                    layer=layer,
                    spec=spec,
                    layer_window=layer_window,
                    returns_window=returns_window,
                    reference=reference,
                    valuation=valuation,
                    initial_tetra_candidates=initial_tetra_candidates,
                    min_window_observations=min_window_observations,
                    min_variance=min_variance,
                    valuation_stale_quarters=valuation_stale_quarters,
                    partial_sign_mode=partial_sign_mode,
                )
            except Exception as exc:
                reports["skipped_windows"].append(
                        {
                            "layer": layer,
                            "window_size": spec.window_size,
                            "window_id": spec.window_id,
                            "quarter": spec.quarter,
                        "end_date": spec.end_date,
                        "reason": str(exc),
                    }
                )
                LOGGER.warning("Skipping %s window %s (%s): %s", layer, spec.window_id, spec.end_date.date(), exc)
                continue

            node_metric_frames.append(node_rows_for_result(result))
            edge_rows.extend(edge_rows_for_result(result))

            for method in community_methods:
                normalized_method = method.lower().strip().replace("-", "_")
                try:
                    mapping = detect_communities(result.graph, normalized_method, seed=seed, weight="similarity")
                except Exception as exc:
                    reports["community_errors"].append(
                        {
                            "layer": layer,
                            "window_size": spec.window_size,
                            "window_id": spec.window_id,
                            "community_method": normalized_method,
                            "error": str(exc),
                        }
                    )
                    LOGGER.warning(
                        "Community method %s failed for %s window %s: %s",
                        normalized_method,
                        layer,
                        spec.window_id,
                        exc,
                    )
                    if fail_on_community_error:
                        raise
                    continue

                graph_rows.append(graph_row_for_method(result, normalized_method, mapping))
                community_rows.extend(community_assignment_rows(result, normalized_method, mapping))
                community_summary.extend(
                    community_summary_rows(
                        layer=layer,
                        window=spec,
                        method=normalized_method,
                        mapping=mapping,
                        node_metrics=result.node_metrics,
                    )
                )

    node_metrics = pd.concat(node_metric_frames, ignore_index=True) if node_metric_frames else pd.DataFrame()
    edge_list = pd.DataFrame(edge_rows)
    graph_metrics = pd.DataFrame(graph_rows)
    node_communities = pd.DataFrame(community_rows)
    community_summary_frame = pd.DataFrame(community_summary)
    industry_windowed, industry_overall = summarize_industry_distribution(node_metrics)
    attribute_links = attribute_topology_links(node_metrics, min_group_size=min_industry_group_size)
    community_stability_frame = community_stability(node_communities)
    cross_layer_community_frame = cross_layer_community_stability(node_communities)
    network_stability_frame = network_stability(edge_list)

    outputs: dict[str, Path] = {}
    tables = {
        "node_metrics": (node_metrics, "node_metrics_temporal.csv"),
        "edge_list": (edge_list, "edge_list_temporal.csv"),
        "graph_metrics": (graph_metrics, "graph_metrics_temporal.csv"),
        "node_communities": (node_communities, "node_communities_temporal.csv"),
        "community_summary": (community_summary_frame, "community_summary_temporal.csv"),
        "industry_metric_distribution": (industry_windowed, "industry_metric_distribution.csv"),
        "industry_metric_distribution_overall": (industry_overall, "industry_metric_distribution_overall.csv"),
        "attribute_topology_links": (attribute_links, "attribute_topology_links.csv"),
        "community_temporal_stability": (community_stability_frame, "community_temporal_stability.csv"),
        "cross_layer_community_stability": (cross_layer_community_frame, "cross_layer_community_stability.csv"),
        "network_temporal_stability": (network_stability_frame, "network_temporal_stability.csv"),
    }
    for key, (frame, filename) in tables.items():
        path = output_path / filename
        frame.to_csv(path, index=False)
        outputs[key] = path
        LOGGER.info("Wrote %s rows to %s", f"{len(frame):,}", path)

    reports["output_rows"] = {key: int(len(frame)) for key, (frame, _filename) in tables.items()}
    reports["parameters"] = {
        "window_size": window_size,
        "window_sizes": effective_window_sizes,
        "max_windows": max_windows,
        "window_selection": window_selection,
        "layers": requested_layers,
        "return_transform": return_transform,
        "partial_sign_mode": partial_sign_mode,
        "community_methods": list(community_methods),
        "initial_tetra_candidates": initial_tetra_candidates,
        "min_window_observations": min_window_observations,
        "valuation_stale_quarters": valuation_stale_quarters,
    }
    report_path = write_json(output_path / "tmfg_pipeline_report.json", reports)
    outputs["report"] = report_path
    LOGGER.info("Wrote pipeline report to %s", report_path)
    return outputs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build temporal S&P 500 TMFG return networks.")
    return_source = parser.add_mutually_exclusive_group(required=False)
    return_source.add_argument("--return-input-file", default=None, help="Single long-form return parquet/csv/json file.")
    return_source.add_argument("--return-input-dir", default=DEFAULT_INPUT_DIR, help="Directory containing return files.")
    parser.add_argument("--valuation-file", default=DEFAULT_VALUATION_FILE, help="Clean quarterly valuation file with PE ratio.")
    parser.add_argument("--reference-file", default=DEFAULT_REFERENCE_FILE, help="S&P 500 reference workbook/json/csv with GICS.")
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR, help="Directory for analysis outputs.")
    parser.add_argument("--return-pattern", default="price_*.parquet", help="Glob pattern for return files.")
    parser.add_argument("--return-column", default=None, help="Explicit return column name when auto-detection is not enough.")
    parser.add_argument("--layers", default="return,partial", help="Comma-separated relations to build. Return is required.")
    parser.add_argument("--window-size", type=int, default=126, help="Rolling window length in trading days.")
    parser.add_argument("--window-sizes", default=None, help="Comma-separated rolling window lengths.")
    parser.add_argument(
        "--max-windows",
        type=int,
        default=84,
        help="Maximum quarterly windows. Use 0 with --window-selection all to process every possible quarter.",
    )
    parser.add_argument(
        "--window-selection",
        default="last",
        choices=("first", "last", "all"),
        help="Which windows to keep when more than --max-windows are available.",
    )
    parser.add_argument(
        "--return-transform",
        default="none",
        choices=("none", "log", "log1p", "pct_change", "log_diff"),
        help="Transform applied before return correlations.",
    )
    parser.add_argument(
        "--partial-sign-mode",
        default=PARTIAL_SIGN_MODE,
        choices=sorted(PARTIAL_SIGN_MODES),
        help="How partial correlations are converted to TMFG edge weights.",
    )
    parser.add_argument("--max-ticker-missing-fraction", type=float, default=0.20)
    parser.add_argument("--max-date-missing-fraction", type=float, default=0.20)
    parser.add_argument(
        "--imputation-method",
        default="ffill_then_ticker_median",
        choices=("none", "drop", "zero", "ticker_median", "ffill_then_zero", "ffill_then_ticker_median"),
    )
    parser.add_argument("--ffill-limit", type=int, default=5)
    parser.add_argument("--min-variance", type=float, default=1e-12)
    parser.add_argument(
        "--min-window-observations",
        type=int,
        default=60,
        help="Minimum non-null observations per ticker inside each 126-day window.",
    )
    parser.add_argument(
        "--initial-tetra-candidates",
        type=int,
        default=40,
        help="High-strength candidate pool used to choose the initial TMFG tetrahedron.",
    )
    parser.add_argument(
        "--valuation-stale-quarters",
        type=int,
        default=8,
        help="Latest PE can be this many quarters old. Use 0 to allow any past PE.",
    )
    parser.add_argument(
        "--community-methods",
        default="leiden,louvain,greedy_modularity,label_propagation",
        help="Comma-separated methods: leiden,louvain,greedy_modularity,label_propagation.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fail-on-community-error", action="store_true")
    parser.add_argument("--min-industry-group-size", type=int, default=5)
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure_logging(args.verbose)
    max_windows = None if args.max_windows == 0 else args.max_windows
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=FutureWarning)
        run_temporal_tmfg_pipeline(
            return_input_file=args.return_input_file,
            return_input_dir=None if args.return_input_file else args.return_input_dir,
            valuation_file=args.valuation_file,
            reference_file=args.reference_file,
            output_dir=args.output_dir,
            return_pattern=args.return_pattern,
            return_column=args.return_column,
            layers=split_csv_arg(args.layers, default=("return", "partial")),
            window_size=args.window_size,
            window_sizes=split_int_arg(args.window_sizes, default=(args.window_size,)),
            max_windows=max_windows,
            window_selection=args.window_selection,
            return_transform=args.return_transform,
            partial_sign_mode=args.partial_sign_mode,
            max_ticker_missing_fraction=args.max_ticker_missing_fraction,
            max_date_missing_fraction=args.max_date_missing_fraction,
            imputation_method=args.imputation_method,
            ffill_limit=args.ffill_limit,
            min_variance=args.min_variance,
            min_window_observations=args.min_window_observations,
            initial_tetra_candidates=args.initial_tetra_candidates,
            valuation_stale_quarters=args.valuation_stale_quarters,
            community_methods=split_csv_arg(
                args.community_methods,
                default=("leiden", "louvain", "greedy_modularity", "label_propagation"),
            ),
            seed=args.seed,
            fail_on_community_error=args.fail_on_community_error,
            min_industry_group_size=args.min_industry_group_size,
        )


if __name__ == "__main__":
    main()
