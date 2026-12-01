"""
audit_fundamentals.py
Read-only audit of the fundamentals metrics that feed Stage 2a/2b.

Never writes to Supabase. Two parts:
  1. Universe checks (Supabase only): TTM completeness, negative equity, odd tax
     rates, dividend-yield units, extreme outliers, and the rule 2.1 basis
     mismatch (net debt/EBITDA vs a gross debt/EBITDA sector median).
  2. Reference tickers (live yfinance): stored snapshot vs yfinance's own
     `.info` figures, plus which raw statement rows were used.

Usage:
    python3 audit_fundamentals.py                    # both parts
    python3 audit_fundamentals.py --skip-reference   # universe checks only
    python3 audit_fundamentals.py --tickers AAPL,KO  # custom reference set
    python3 audit_fundamentals.py --csv out_dir/     # also dump CSVs
"""
from __future__ import annotations

import argparse
import os
from collections import Counter

import numpy as np
import pandas as pd

from sector_stats import fetch_all, POSITIVE_ONLY, METRICS

REFERENCE_TICKERS = ["AAPL", "MSFT", "KO", "JNJ", "XOM", "JPM", "MCD", "NEE", "AMT", "TSLA"]

SNAP_COLS = [
    "ticker", "snapshot_date", "market_cap", "enterprise_value", "revenue_ttm",
    "gross_profit_ttm", "ebitda_ttm", "net_income_ttm", "operating_income_ttm",
    "interest_expense_ttm", "cfo_ttm", "fcf_ttm", "dividends_paid_ttm", "cash",
    "total_debt", "net_debt", "total_equity", "total_assets", "tax_rate",
    "pe_ratio", "pb_ratio", "ev_ebitda", "ev_revenue", "fcf_yield", "dividend_yield",
    "gross_margin", "operating_margin", "fcf_margin", "roe", "roa", "roic",
    "fcf_conversion", "debt_ebitda", "dividend_coverage", "revenue_cagr_3yr",
    "rule_of_40",
]


def hdr(title: str) -> None:
    print("\n" + "=" * 78 + f"\n{title}\n" + "=" * 78)


def load_snapshots() -> pd.DataFrame:
    df = pd.DataFrame(fetch_all("fundamentals_snapshot", ",".join(SNAP_COLS)))
    df = (df.sort_values("snapshot_date", ascending=False)
            .drop_duplicates("ticker", keep="first"))
    comps = pd.DataFrame(fetch_all("companies", "ticker,sector,is_active"))
    comps = comps[comps["is_active"] == True][["ticker", "sector"]]   # noqa: E712
    df = df.merge(comps, on="ticker", how="inner")
    for c in SNAP_COLS[2:]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


# ── Part 1: universe checks ────────────────────────────────────────────────────
def ttm_completeness(tickers: set[str]) -> pd.DataFrame:
    """For each ticker: of the 4 most recent quarterly periods, how many have each
    TTM input, and whether the 4 periods are contiguous (~quarterly spacing)."""
    inc = pd.DataFrame(fetch_all(
        "income_statements",
        "ticker,period_end,period_type,revenue,net_income,ebitda,operating_income"))
    cf = pd.DataFrame(fetch_all(
        "cash_flows", "ticker,period_end,period_type,free_cash_flow,operating_cash_flow"))
    inc = inc[inc.period_type == "quarterly"]
    cf = cf[cf.period_type == "quarterly"]

    out = []
    for t in sorted(tickers):
        i = inc[inc.ticker == t].sort_values("period_end", ascending=False).head(4)
        c = cf[cf.ticker == t].sort_values("period_end", ascending=False).head(4)
        dates = pd.to_datetime(i.period_end)
        gaps = dates.diff(-1).dt.days.dropna()
        contiguous = bool(len(gaps) == 3 and gaps.between(80, 100).all())
        out.append({
            "ticker": t,
            "inc_quarters": len(i),
            "revenue_q": int(i.revenue.notna().sum()),
            "net_income_q": int(i.net_income.notna().sum()),
            "ebitda_q": int(i.ebitda.notna().sum()),
            "op_income_q": int(i.operating_income.notna().sum()),
            "fcf_q": int(c.free_cash_flow.notna().sum()),
            "cfo_q": int(c.operating_cash_flow.notna().sum()),
            "contiguous": contiguous,
        })
    return pd.DataFrame(out)


def robust_outliers(df: pd.DataFrame, z: float = 10.0) -> pd.DataFrame:
    rows = []
    for m in METRICS:
        if m not in df.columns:
            continue
        for sector, g in df.groupby("sector"):
            v = g[m].dropna()
            if m in POSITIVE_ONLY:
                v = v[v > 0]
            if len(v) < 10:
                continue
            med = v.median()
            mad = (v - med).abs().median()
            if mad == 0:
                continue
            zs = (v - med).abs() / (1.4826 * mad)
            for idx in zs[zs > z].index:
                rows.append({"metric": m, "sector": sector, "ticker": g.loc[idx, "ticker"],
                             "value": g.loc[idx, m], "sector_median": med,
                             "robust_z": round(zs[idx], 1)})
    return pd.DataFrame(rows)


def rule_2_1_impact(df: pd.DataFrame) -> dict:
    """Compare current rule 2.1 (net debt/EBITDA vs gross median) against a
    consistent version (net vs net-median)."""
    d = df[(df.sector != "Financials") & df.net_debt.notna() & (df.ebitda_ttm > 0)].copy()
    d["nd_ebitda"] = d.net_debt / d.ebitda_ttm
    gross_med = (df[df.debt_ebitda > 0].groupby("sector").debt_ebitda.median())
    net_med = d.groupby("sector").nd_ebitda.median()
    d["gross_med"] = d.sector.map(gross_med)
    d["net_med"] = d.sector.map(net_med)
    d["pass_current"] = d.nd_ebitda <= d.gross_med * 1.25
    d["pass_consistent"] = d.nd_ebitda <= d.net_med * 1.25
    flips = d[d.pass_current != d.pass_consistent]
    per_sector = d.groupby("sector").agg(
        n=("ticker", "size"), gross_median=("gross_med", "first"),
        net_median=("net_med", "first"),
        pass_current=("pass_current", "mean"), pass_consistent=("pass_consistent", "mean"))
    return {"evaluated": len(d), "pass_current": int(d.pass_current.sum()),
            "pass_consistent": int(d.pass_consistent.sum()),
            "flips": flips[["ticker", "sector", "nd_ebitda", "gross_med", "net_med"]],
            "per_sector": per_sector}


def part1(csv_dir: str | None) -> pd.DataFrame:
    hdr("PART 1 — Universe checks (latest snapshot, Supabase)")
    df = load_snapshots()
    n = len(df)
    print(f"Active tickers with a snapshot: {n}  (latest date {df.snapshot_date.max()})")

    # 1. TTM completeness
    comp = ttm_completeness(set(df.ticker))
    keys = ["revenue_q", "net_income_q", "ebitda_q", "op_income_q", "fcf_q", "cfo_q"]
    print("\n[1] TTM completeness — tickers whose last 4 quarters are missing values")
    print("    (ttm_sum silently sums whatever is present → understated TTM):")
    for k in keys:
        partial = comp[(comp[k] > 0) & (comp[k] < 4)]
        print(f"    {k:14} partial (1–3 of 4): {len(partial):4d}   none: {(comp[k] == 0).sum():4d}")
    nc = comp[~comp.contiguous]
    print(f"    non-contiguous / <4 quarterly periods: {len(nc)}")
    bad = comp[(comp[keys].lt(4) & comp[keys].gt(0)).any(axis=1)]
    if len(bad):
        print("    examples:", ", ".join(bad.ticker.head(15)))

    # 2. Negative equity / invested capital
    neg_eq = df[df.total_equity <= 0]
    inv = df.total_equity + df.total_debt - df.cash
    neg_ic = df[inv <= 0]
    print(f"\n[2] Equity ≤ 0: {len(neg_eq)} tickers → ROE/P/B meaningless "
          f"(ROE stored for {neg_eq.roe.notna().sum()}, P/B for {neg_eq.pb_ratio.notna().sum()})")
    if len(neg_eq):
        print("    ", ", ".join(neg_eq.ticker))
    print(f"    Invested capital ≤ 0: {len(neg_ic)} (ROIC stored for {neg_ic.roic.notna().sum()})")

    # 3. Tax rate
    tr = df.tax_rate
    odd = df[(tr < 0) | (tr > 0.5)]
    print(f"\n[3] tax_rate (single latest quarter) outside [0, 0.5]: {len(odd)}; "
          f"missing: {tr.isna().sum()}; distribution p10/p50/p90 = "
          f"{tr.quantile(.1):.3f}/{tr.median():.3f}/{tr.quantile(.9):.3f}")
    if len(odd):
        print("    ", ", ".join(f"{r.ticker}({r.tax_rate:.2f})" for r in odd.itertuples()))

    # 4. Negative net income → fcf_conversion meaningless
    neg_ni = df[(df.net_income_ttm <= 0) & df.fcf_conversion.notna()]
    print(f"\n[4] fcf_conversion computed with net income ≤ 0: {len(neg_ni)}")

    # 5. Dividend yield units
    dy = df.dividend_yield.dropna()
    dy = dy[dy > 0]
    print(f"\n[5] dividend_yield (expected PERCENT): n={len(dy)}  "
          f"min={dy.min():.3f}  median={dy.median():.3f}  max={dy.max():.3f}")
    print(f"    values < 0.2 (possibly decimal units): {(dy < 0.2).sum()}   "
          f"values > 15: {(dy > 15).sum()}")
    # Cross-check: dividends_paid_ttm / market_cap (in percent)
    cross = (-df.dividends_paid_ttm / df.market_cap * 100)
    ratio = (df.dividend_yield / cross).replace([np.inf, -np.inf], np.nan).dropna()
    ratio = ratio[(cross > 0.1)]
    print(f"    dividend_yield / (dividends_paid_ttm / mcap %) median={ratio.median():.2f} "
          f"(≈1 means consistent); >2x off: {((ratio > 2) | (ratio < 0.5)).sum()}")

    # 6. Interest expense sanity (non-financials): interest > operating income*5?
    nf = df[df.sector != "Financials"]
    ie_vs_debt = nf.interest_expense_ttm / nf.total_debt
    weird = nf[(ie_vs_debt > 0.20) | (nf.interest_expense_ttm < 0)]
    print(f"\n[6] Non-financials with implied interest rate > 20% or negative interest: "
          f"{len(weird)}")
    if len(weird):
        print("    ", ", ".join(weird.ticker.head(20)))

    # 7. Recompute stored ratios from stored inputs (internal consistency)
    print("\n[7] Internal consistency (ratio recomputed from stored inputs, >1% off):")
    checks = {
        "pe_ratio": df.market_cap / df.net_income_ttm,
        "pb_ratio": df.market_cap / df.total_equity,
        "ev_ebitda": df.enterprise_value / df.ebitda_ttm,
        "fcf_yield": df.fcf_ttm / df.market_cap,
        "gross_margin": df.gross_profit_ttm / df.revenue_ttm,
        "operating_margin": df.operating_income_ttm / df.revenue_ttm,
        "fcf_margin": df.fcf_ttm / df.revenue_ttm,
        "roe": df.net_income_ttm / df.total_equity,
        "debt_ebitda": df.total_debt / df.ebitda_ttm,
    }
    for m, rec in checks.items():
        diff = ((df[m] - rec).abs() / rec.abs()).replace([np.inf], np.nan)
        print(f"    {m:18} mismatches: {(diff > 0.01).sum()}")

    # 8. Outliers
    out = robust_outliers(df)
    print(f"\n[8] Extreme outliers (robust z > 10 within sector): {len(out)}")
    if len(out):
        print(out.groupby("metric").size().sort_values(ascending=False).to_string())

    # 9. Rule 2.1 basis mismatch
    r = rule_2_1_impact(df)
    print(f"\n[9] Rule 2.1 — net debt/EBITDA compared against GROSS debt/EBITDA median")
    print(f"    evaluated: {r['evaluated']}   pass now: {r['pass_current']}   "
          f"pass with consistent (net vs net) median: {r['pass_consistent']}   "
          f"flips: {len(r['flips'])}")
    print(r["per_sector"].round(2).to_string())

    if csv_dir:
        os.makedirs(csv_dir, exist_ok=True)
        comp.to_csv(f"{csv_dir}/ttm_completeness.csv", index=False)
        out.to_csv(f"{csv_dir}/outliers.csv", index=False)
        r["flips"].to_csv(f"{csv_dir}/rule_2_1_flips.csv", index=False)
    return df


# ── Part 2: reference tickers vs yfinance .info ───────────────────────────────
def part2(snap: pd.DataFrame, tickers: list[str], csv_dir: str | None) -> None:
    import yfinance as yf
    from fundamentals import FundamentalsExtractor

    hdr("PART 2 — Reference tickers: stored snapshot vs yfinance .info")
    pairs = [  # (stored column, yf.info key, scale applied to info value)
        ("pe_ratio", "trailingPE", 1), ("roe", "returnOnEquity", 1),
        ("gross_margin", "grossMargins", 1), ("operating_margin", "operatingMargins", 1),
        ("ebitda_ttm", "ebitda", 1), ("fcf_ttm", "freeCashflow", 1),
        ("revenue_ttm", "totalRevenue", 1), ("enterprise_value", "enterpriseValue", 1),
        ("total_debt", "totalDebt", 1), ("dividend_yield", "dividendYield", 1),
    ]
    rows = []
    for t in tickers:
        s = snap[snap.ticker == t]
        if s.empty:
            print(f"  {t}: no snapshot")
            continue
        s = s.iloc[0]
        try:
            info = yf.Ticker(t).info or {}
        except Exception as e:
            print(f"  {t}: yfinance error {e}")
            continue
        for col, key, scale in pairs:
            ref = info.get(key)
            ours = s.get(col)
            if ref is None or pd.isna(ours):
                diff = None
            else:
                ref = float(ref) * scale
                diff = (ours - ref) / abs(ref) if ref else None
            rows.append({"ticker": t, "metric": col, "ours": ours, "yfinance": ref,
                         "diff_pct": None if diff is None else round(diff * 100, 1)})

        # Which raw rows did we use?
        fx = FundamentalsExtractor(t)
        q = fx._stmt("income", "quarterly")
        ie_src = next((n for n in fx._ROWS["interest_expense"] if n in q.index), None)
        tax = [round(v, 3) if v is not None else None
               for v in (fx._val(q, "tax_rate", i) for i in range(min(4, len(q.columns))))]
        bal = fx._stmt("balance", "quarterly")
        cash_src = next((n for n in fx._ROWS["cash"] if n in bal.index), None)
        sti = None
        if "Cash Cash Equivalents And Short Term Investments" in bal.index:
            sti = fx._val(bal, "Cash Cash Equivalents And Short Term Investments", 0)
        print(f"  {t:5} interest row='{ie_src}'  quarterly tax rates={tax}  "
              f"cash row='{cash_src}' cash={s.cash/1e9 if pd.notna(s.cash) else None:.1f}B"
              + (f" (incl. ST inv: {sti/1e9:.1f}B)" if sti else ""))

    res = pd.DataFrame(rows)
    flagged = res[res.diff_pct.abs() > 10]
    print(f"\n  Comparisons: {res.diff_pct.notna().sum()}   >10% off: {len(flagged)}")
    if len(flagged):
        pd.set_option("display.width", 160)
        print(flagged.to_string(index=False, float_format=lambda v: f"{v:,.4g}"))
    if csv_dir:
        res.to_csv(f"{csv_dir}/reference_vs_yfinance.csv", index=False)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tickers", help="comma-separated reference tickers")
    ap.add_argument("--skip-reference", action="store_true")
    ap.add_argument("--csv", help="directory to write CSV outputs")
    a = ap.parse_args()
    snap = part1(a.csv)
    if not a.skip_reference:
        tickers = a.tickers.split(",") if a.tickers else REFERENCE_TICKERS
        part2(snap, tickers, a.csv)


if __name__ == "__main__":
    main()
