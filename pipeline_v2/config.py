from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/all_price_chunks_and_rescue.csv"
GICS_REF = ROOT / "data/raw/GICS_Master_list.csv"
LEVERAGE = ROOT / "data/raw/quarterly_total_debt_total_assets_2004_2024_requested_ticker_safe_raw.csv"
OVERRIDES = ROOT / "configs/v2_label_overrides.csv"
V2 = ROOT / "data/processed/v2"
NET = V2 / "networks"
TAB = V2 / "tables"
FIG = ROOT / "outputs/v2/figures"
HORIZONS = (63, 126, 252)
CANONICAL = 126
LAYERS = ("pearson", "resid", "partial", "null")
N_SEEDS = 20
GAP_DAYS = 20            # an interior gap longer than this splits an entity into segments
RE_FIRST_Q = "2016Q3"    # first quarter-end at which Real Estate is its own sector
CS_FIRST_Q = "2018Q4"    # first quarter-end at which Communication Services exists
SECTORS = ["Communication Services", "Consumer Discretionary", "Consumer Staples", "Energy", "Financials", "Health Care",
           "Industrials", "Information Technology", "Materials", "Real Estate", "Utilities"]
TELECOM = "Telecommunication Services"
LEGACY_BY_SUB = {
    "Integrated Telecommunication Services": TELECOM, "Alternative Carriers": TELECOM, "Wireless Telecommunication Services": TELECOM,
    "Interactive Media & Services": "Information Technology", "Interactive Home Entertainment": "Information Technology",
    "Cable & Satellite": "Consumer Discretionary", "Movies & Entertainment": "Consumer Discretionary", "Broadcasting": "Consumer Discretionary",
    "Publishing": "Consumer Discretionary", "Advertising": "Consumer Discretionary",
}
# NBER recession months -> stress quarters (quarter-end snapshots whose quarter overlaps a recession)
CRISIS_QUARTERS = ["2008Q1", "2008Q2", "2008Q3", "2008Q4", "2009Q1", "2009Q2", "2020Q1", "2020Q2"]
