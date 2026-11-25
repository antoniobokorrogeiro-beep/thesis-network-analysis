# Hidden-splice check (no gap, no visible ticker change)

Run on 2026-11-22 from local data only, without the vendor API. The scripts and outputs are in `experiments/hidden_splices_2026-11-22/` on your Mac. No pipeline code or config was changed.

## Answer

- **No hidden swap to a company in a different industry turned up.** Every candidate from the co-movement scan has an ordinary explanation.
- **Four handovers were missed by the earlier audit.** Three show a visible ticker change. All four are between companies in the **same sector**:

| node | date | before → after | sector (label stays right) |
|---|---|---|---|
| 11976_1 | 2013-07-01 | old News Corp class B (NWS) → spun-off new News Corp (NWSA) | Communication Services |
| 15357_0 | 2015-11-19 | IAC/InterActiveCorp (IACI) → Match Group, IAC's listed subsidiary (MTCH) | Communication Services |
| 27644_0 | 2013-08-14 | AmSurg (AMSG) → Envision Healthcare Holdings (EVHC), a separate company until the Dec 2016 merger | Health Care |
| 19187_0 | 2019-03-19 | 21st Century Fox → Fox Corp (spin-off), **same ticker FOXA** | Communication Services |

  The Fox case is the only true "no gap, no ticker change" handover found. Fox Corp took over 21CF's broadcast and news business when Disney bought the rest, so it is a borderline case and not a clear mismatch.

- **No effect on the locked results.** On each of these four handover days the vendor's return is missing. Because of the complete-case window rule, no 63-, 126- or 252-day window contains both companies. In 0 of about 54,000 node-windows does one series mix two companies. Each node stands for company A before the handover and company B after it, with a sector label that is correct for both. The only thing that is wrong is the company name on those nodes in stock-level tables.

## Method

There are no price levels in the panel, only `return_daily`. The vendor computes each return within one security: the return on a known splice day looks normal, for example +1.4% when Valspar becomes Ensco. So a price-jump test cannot work, and two other signals were used.

1. **Missing return inside a series (vendor "new security" marker).** There are 101 rows where the return is missing but the series keeps going. 73 of them come right after a gap of more than 20 trading days, which the gap rule already handles. That leaves 28: 15 with a ticker change and 13 without. All 28 were checked by hand (table below).
2. **Co-movement break.** At every month end t, for each node I took its 10 most correlated stocks over [t−252, t−126). I then compared its correlation with that same group over [t−126, t) and over [t, t+126). Correlations use market-demeaned returns, and scores are standardised across stocks at each date, so crises that hit everyone do not count. 109 nodes reach z ≥ 3. Each of those was then tested for **persistence**. A company swap looks like this:
   - correlation with the old neighbours stays near zero 6–12 and 12–18 months later;
   - the new top-10 neighbours share at most one name with the old ones.

   32 nodes pass that filter, and each was hand-checked.

**Calibration on the 31 known splices (35 handover boundaries).** The co-movement test catches 16 boundaries and the missing-return marker catches 9. Together they catch 21 of 35. Most of the misses are the end of a masked stretch, where the right company comes back, or a handover between near-identical businesses such as BB&T → Berkshire Hills. **A same-sector handover with no missing return can still slip through.** Such a case would leave the sector label correct.

## The 13 missing-return days with no ticker change

| node | date | event | verdict |
|---|---|---|---|
| 942_0 BRK | 2024-12-31 | last day of the sample | data glitch, harmless |
| 3648 HOT | 2006-04-10 | Starwood paired-share restructuring | same company |
| 5764 PNR | 2012-10-01 | Pentair + Tyco Flow Control, redomiciled | same company |
| 7379 TPL | 2021-01-11 | trust converted to a corporation | same company |
| 8458 NE | 2022-09-30 | Noble + Maersk Drilling, new holding company | same company |
| 11085 SIG | 2008-09-11 | Signet moves from ADR to ordinary shares | same company |
| 17180 IVZ | 2007-12-04 | Invesco redomicile and NYSE listing | same company |
| 17836 FTI | 2017-01-17 | FMC Technologies + Technip → TechnipFMC | merger successor, kept |
| 19187 FOXA | 2019-03-19 | 21st Century Fox → Fox Corp | **company change, same sector** |
| 20506 S | 2013-07-12 | Sprint Nextel → Sprint Corp (SoftBank) | same company |
| 31223 GOOG | 2014-04-03 | share-class split (GOOG becomes class C) | same company |
| 31745 UA | 2016-04-08 | share-class split (UA becomes class C) | same company |
| 34878 PLL | 2021-05-18 | Piedmont Lithium redomicile | in a dropped segment |

## The 15 missing-return days with a ticker change and no gap

Ten are already masked in `v2_splice_drops.csv`. The other five:

- **DuPont, DD → DWDP (2017-09-01):** this is DowDuPont, the successor of both companies. Kept as a continuation.
- **SLM → NAVI (2014-05-01):** Navient is legally old SLM. Kept as a continuation.
- **NFT Ltd, MI (2023):** in a segment that is already dropped.
- **News Corp, Match and Envision:** genuine splices, listed in the first table above.

## The 32 persistent co-movement breaks

None of them is a company swap. Each company traded continuously under that ticker across the break.

- **16 acquisition targets trading near the deal price until the deal closed:** Kinder Morgan (2006 buyout), Heinz, Kerr-McGee, Joy Global, XTO, Archstone, Compass Bancshares, Plum Creek, Anadarko, Engelhard, Safeco, Legg Mason, C.R. Bard, Red Hat, Activision, Capri.
- **2 deals that fell through:** First Horizon (TD, 2023) and NXP (Qualcomm, 2018). Before the break, the stock had been tracking low-volatility names while the deal was pending.
- **14 genuine changes in how the business trades:**
  - Spectra and ONEOK (2014 oil crash)
  - Sysco (COVID)
  - E.W. Scripps (2008 spin-off of Scripps Networks)
  - Garmin, Ball, Lexmark, R.R. Donnelley, Oracle, NCR, Jack Henry, Monster, Axon, Air Products

  These calls come from public corporate history and were not checked against filings.

## Side finding: two companies counted twice

`near_duplicate_pairs.csv` lists pairs of kept nodes whose returns correlate above 0.9:

- **Discovery DISCA (84081_0) and DISCK (39097_0):** two share classes of one company, both kept for 2005–2022 (correlation 0.94).
- **Old News Corp 2009–2013:** class A sits in 19187_0 and class B in 11976_1 (correlation 0.975 over those years).

Each pair puts the same company into the network twice. That adds a near-certain edge inside Communication Services. With about 670 nodes the effect on sector numbers is tiny. If you want it fixed, the clean fix is to drop one share class, a config change that would move the locked numbers slightly.

## Thesis wording (suggested)

> Because returns were retrieved per ticker, a series could change company without a gap or a ticker change. We checked for this in two ways from the return data alone: missing returns inside a series, which the vendor records on the first day of a new security, and persistent breaks in a stock's correlation with its prior neighbours. Calibrated on the known cases, the two checks together recover 21 of 35 known handovers. They found four further handovers. All four were between companies in the same sector, and none falls inside an estimation window, because the missing return on the handover day excludes the node from any window that spans it. Other flagged breaks are explained by pending acquisitions and genuine business changes.

## Files

All in `experiments/hidden_splices_2026-11-22/` on your Mac:

- `interior_nan_returns.csv`
- `candidates_masked.csv` (all nodes, ranked)
- `verify_cands_flagged.csv`
- `verify_known_flagged.csv`
- `near_duplicate_pairs.csv`
- scripts: `breaks.py`, `nbr_oos.py`, `verify.py`, `calib*.py`

`breaks.py` is a first detector that calibrated poorly and was not used for the conclusions.
