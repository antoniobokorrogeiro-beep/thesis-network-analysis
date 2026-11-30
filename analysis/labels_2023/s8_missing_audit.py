"""Audit of S&P 500 constituents (2004-2024) that are not represented by a kept node. Company and sector assigned by hand
(GICS sector at the time, approximate for a few). status: missing = company absent from the vendor file for that span;
alias = the company is in the panel under another ticker or share class."""
from common import *
import collections
from pipeline_v2 import membership as MB
M = {  # ticker: (company, sector, status)
 "OMC": ("Omnicom", "Consumer Discretionary", "missing"), "BAC": ("Bank of America", "Financials", "missing"), "MRO": ("Marathon Oil", "Energy", "missing"),
 "GOOGL": ("Alphabet class A", "", "alias"), "ANTM": ("Anthem / Elevance Health", "Health Care", "missing"), "WLP": ("WellPoint / Elevance Health", "Health Care", "missing"),
 "ELV": ("Elevance Health", "Health Care", "missing"), "GT": ("Goodyear", "Consumer Discretionary", "missing"), "CA": ("CA Inc", "Information Technology", "missing"),
 "PX": ("Praxair", "Materials", "missing"), "XL": ("XL Group", "Financials", "missing"), "LLL": ("L3 Technologies", "Industrials", "missing"),
 "TWX": ("Time Warner", "Consumer Discretionary", "missing"), "MON": ("Monsanto", "Materials", "missing"), "VIAB": ("Viacom", "Consumer Discretionary", "missing"),
 "EMC": ("EMC Corp", "Information Technology", "missing"), "ALTR": ("Altera", "Information Technology", "missing"), "FRX": ("Forest Laboratories", "Health Care", "missing"),
 "IGT": ("International Game Technology", "Consumer Discretionary", "missing"), "BEAM": ("Beam Inc / Fortune Brands", "Consumer Staples", "missing"),
 "PGN": ("Progress Energy", "Utilities", "missing"), "NVLS": ("Novellus", "Information Technology", "missing"), "UAA": ("Under Armour class A", "", "alias"),
 "MWW": ("Monster Worldwide", "Information Technology", "missing"), "IT": ("Gartner", "Information Technology", "missing"), "NSM": ("National Semiconductor", "Information Technology", "missing"),
 "SHLD": ("Sears Holdings", "Consumer Discretionary", "missing"), "EKDKQ": ("Eastman Kodak", "Consumer Discretionary", "missing"), "MIL": ("Millipore", "Health Care", "missing"),
 "JAVA": ("Sun Microsystems", "Information Technology", "missing"), "CVC": ("Cablevision", "Consumer Discretionary", "missing"), "MTLQQ": ("General Motors (old)", "Consumer Discretionary", "missing"),
 "LIFE": ("Life Technologies", "Health Care", "missing"), "TFC": ("Truist (formerly BB&T)", "Financials", "missing"), "STE": ("Steris", "Health Care", "missing"),
 "UST": ("UST Inc", "Consumer Staples", "missing"), "WB": ("Wachovia", "Financials", "missing"), "UIS": ("Unisys", "Information Technology", "missing"),
 "WAMUQ": ("Washington Mutual", "Financials", "missing"), "INFO": ("IHS Markit", "Industrials", "missing"), "EDS": ("Electronic Data Systems", "Information Technology", "missing"),
 "WST": ("West Pharmaceutical", "Health Care", "missing"), "SUNEQ": ("MEMC / SunEdison", "Information Technology", "missing"), "HET": ("Harrah's", "Consumer Discretionary", "missing"),
 "AT": ("Alltel", "Telecommunication Services", "missing"), "TEK": ("Tektronix", "Information Technology", "missing"), "HCR": ("Manor Care", "Health Care", "missing"),
 "AV": ("Avaya", "Information Technology", "missing"), "MEDI": ("MedImmune", "Health Care", "missing"), "TSG": ("Sabre Holdings", "Consumer Discretionary", "missing"),
 "PD": ("Phelps Dodge", "Materials", "missing"), "BBWI": ("Bath & Body Works", "Consumer Discretionary", "missing"), "PGL": ("Peoples Energy", "Utilities", "missing"),
 "NAV": ("Navistar", "Industrials", "missing"), "MEE": ("Massey Energy", "Energy", "missing"), "PARA": ("Paramount Global", "Communication Services", "missing"),
 "HMA": ("Health Management Associates", "Health Care", "missing"), "CHIR": ("Chiron", "Health Care", "missing"), "JP": ("Jefferson-Pilot", "Financials", "missing"),
 "MYG": ("Maytag", "Consumer Discretionary", "missing"), "VIAC": ("ViacomCBS", "Communication Services", "missing"), "TEX": ("Terex", "Industrials", "missing"),
 "CBH": ("Commerce Bancorp", "Financials", "missing"), "G": ("Gillette", "Consumer Staples", "missing"), "IAC": ("IAC/InterActiveCorp", "Consumer Discretionary", "missing"),
 "MAY": ("May Department Stores", "Consumer Discretionary", "missing"), "SDS": ("SunGard Data Systems", "Information Technology", "missing"), "UCL": ("Unocal", "Energy", "missing"),
 "PWER": ("Power-One", "Information Technology", "missing"), "PSFT": ("PeopleSoft", "Information Technology", "missing"), "CR": ("Crane", "Industrials", "missing"),
 "DLX": ("Deluxe", "Industrials", "missing"), "WOR": ("Worthington Industries", "Materials", "missing"), "WNDXQ": ("Winn-Dixie", "Consumer Staples", "missing"),
 "SOTR": ("SouthTrust", "Financials", "missing"), "AWE": ("AT&T Wireless", "Telecommunication Services", "missing"), "TNB": ("Thomas & Betts", "Industrials", "missing"),
 "ONE": ("Bank One", "Financials", "missing"), "UPC": ("Union Planters", "Financials", "missing"), "AM": ("American Greetings", "Consumer Discretionary", "missing"),
 "JHF": ("John Hancock Financial", "Financials", "missing"), "FBF": ("FleetBoston Financial", "Financials", "missing"), "CMCSK": ("Comcast class K", "", "alias"),
 "TUP": ("Tupperware", "Consumer Discretionary", "missing"), "AMTM": ("Amentum", "Industrials", "missing"), "FCPT": ("Four Corners Property (one day)", "", "alias"),
}
CS_AFTER_2018 = {"OMC"}   # media names that move to Communication Services in 2018Q4
R, meta = U.load(); dates, sets, spans = MB.load_history(); dates_arr = np.array(dates, dtype="datetime64[ns]"); m = meta[meta.kept].set_index("node")
tick = {n: [t.replace("-", ".") for t in str(a).split("/")] + ([b] if isinstance(b, str) and c == "member_alias" else []) for n, a, b, c in zip(m.index, m.node_tickers, m.file_ticker, m.membership)}
d = pd.read_csv(OUT / "unmatched_constituents.csv"); unk = sorted(set(d.ticker) - set(M)); print("unclassified:", unk)
rows = []
for h, q, pos in U.units(R.index):
    if h != 126: continue
    dd = R.index[pos - 1]; cur = sets[int(np.searchsorted(dates_arr, np.datetime64(dd), side="right")) - 1]
    lab = pit_labels_2023(meta, q); present = collections.Counter() if False else {}
    allnodes = [n for n in m.index if m.at[n, "start"] <= dd <= m.at[n, "end"]]
    pres = pd.Series([lab.get(n) for n in allnodes if any(t in cur for t in tick[n])]).value_counts()
    miss = {}
    for t in cur:
        if t in M and M[t][2] == "missing":
            s = M[t][1]
            if t in CS_AFTER_2018 and q >= "2018Q4": s = "Communication Services"
            if s == "Telecommunication Services" and q >= "2018Q4": s = "Communication Services"
            miss[s] = miss.get(s, 0) + 1
    for s in set(pres.index) | set(miss):
        rows.append(dict(quarter=q, sector=s, present=int(pres.get(s, 0)), missing=miss.get(s, 0)))
x = pd.DataFrame(rows); x.to_csv(OUT / "coverage_by_sector.csv", index=False)
g = x.groupby("sector")[["present", "missing"]].mean(); g["coverage"] = g.present / (g.present + g.missing)
print(g.sort_values("coverage").round(3).to_string())
f = x[x.sector == "Financials"].set_index("quarter"); print(f.loc["2007Q4":"2009Q4"].to_string())
t = x.groupby("quarter")[["present", "missing"]].sum(); t["coverage"] = t.present / (t.present + t.missing); print("overall coverage (company-level, ex aliases): mean %.3f, min %.3f (%s), max %.3f" % (t.coverage.mean(), t.coverage.min(), t.coverage.idxmin(), t.coverage.max()))
dm = d.copy(); dm["company"] = dm.ticker.map(lambda t: M.get(t, ("", "", ""))[0]); dm["sector"] = dm.ticker.map(lambda t: M.get(t, ("", "", ""))[1]); dm["status"] = dm.ticker.map(lambda t: M.get(t, ("", "", "?"))[2])
dm.to_csv(OUT / "unmatched_constituents_classified.csv", index=False)
print(dm[dm.status == "missing"].sort_values("index_days", ascending=False).head(25)[["ticker", "company", "sector", "index_from", "index_to", "index_days"]].to_string(index=False))
