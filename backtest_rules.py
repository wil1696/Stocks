"""
backtest_rules.py
Point-in-time backtest of the Stage 2b rule filter using only data already in
Supabase (no new downloads besides SPY as a benchmark).

For each formation date D:
  1. Rebuild a snapshot per ticker from statements that would have been PUBLIC
     at D (quarterly period_end + 45d, annual period_end + 75d ≤ D).
     TTM = 4 of the latest 5 available quarters, else the latest annual figure.
  2. Market cap at D = current snapshot market_cap × (adj. price_D / adj. price
     at snapshot date) × (diluted shares_D / shares_latest), the share ratio only
     applied when it is in [0.8, 1.25] (outside that it is almost always a split,
     which the adjusted prices already handle).
  3. Recompute the sector medians at D and run the exact rule functions from
     rule_engine.py → shortlist / watchlist / rejected.
  4. Measure equal-weight forward returns (adjusted close, so incl. dividends)
     at +3m, +6m, +12m and to the latest price, vs the equal-weight universe and SPY.

Known biases (read the numbers with these in mind):
  - Survivorship: the universe is TODAY's S&P 500; names that left the index
    since D are missing, names that joined are included.
  - Rule 1.1 (operating history) is evaluated on the full stored annual history,
    because yfinance only keeps ~5 years — truncating it at D would fail healthy
    companies for a data artefact, not a business reason.
  - Statements are as yfinance reports them today (possibly restated).

Usage:
    python3 backtest_rules.py                     # default quarterly dates
    python3 backtest_rules.py --dates 2025-05-15,2025-11-14
    python3 backtest_rules.py --validate          # reconstruct "now" (no lag) vs latest rule_results
    python3 backtest_rules.py --out results.csv   # per-ticker per-date detail
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import date, timedelta
from typing import Optional

import pandas as pd

from rule_engine import (Ctx, RULE_COL, RULE_IDS, add_net_debt_ebitda_medians,
                         categorise, evaluate, _f)
from sector_stats import BENCHMARK_INDEX, client, fetch_all, load_companies

LAG_Q = 45     # days after quarter end before a 10-Q is assumed public
LAG_A = 75     # days after fiscal year end before a 10-K is assumed public
STALE_Q = 200  # latest public quarter older than this → don't use quarterly TTM

DEFAULT_DATES = ["2025-05-15", "2025-08-15", "2025-11-14",
                 "2026-02-13", "2026-05-15", "2026-08-14"]
HORIZONS = {"3m": 91, "6m": 182, "12m": 365}

INC_COLS = ["revenue", "gross_profit", "operating_income", "ebitda", "net_income",
            "interest_expense", "tax_rate", "shares_diluted", "shares_basic"]
BAL_COLS = ["total_equity", "total_debt", "cash_and_equivalents"]
CF_COLS = ["operating_cash_flow", "capex", "free_cash_flow", "dividends_paid"]


# ── Loading ──────────────────────────────────────────────────────────────────
def load_statements(table: str, cols: list[str]) -> dict[tuple[str, str], list[dict]]:
    """{(ticker, period_type): rows newest first}, values coerced to float."""
    out: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in fetch_all(table, "ticker,period_end,period_type," + ",".join(cols)):
        rec = {"period_end": r["period_end"],
               "_d": date.fromisoformat(r["period_end"])}
        for c in cols:
            rec[c] = _f(r.get(c))
        out[(r["ticker"], r["period_type"])].append(rec)
    for k in out:
        out[k].sort(key=lambda x: x["_d"], reverse=True)
    return out


def prices_on(d: date, window: int = 10) -> dict[str, float]:
    """Last adjusted close on or before d (within `window` days) per ticker."""
    lo = (d - timedelta(days=window)).isoformat()
    rows, start = [], 0
    while True:
        batch = (client.table("stock_prices").select("ticker,date,close")
                 .gte("date", lo).lte("date", d.isoformat())
                 .order("date").range(start, start + 999).execute().data or [])
        rows += batch
        if len(batch) < 1000:
            break
        start += 1000
    out: dict[str, float] = {}
    for r in rows:                       # ascending → last write wins
        if r["close"] is not None:
            out[r["ticker"]] = float(r["close"])
    return out


def latest_price_date() -> date:
    r = client.table("stock_prices").select("date").order("date", desc=True).limit(1).execute().data
    return date.fromisoformat(r[0]["date"])


def spy_returns(start: date, ends: dict[str, date]) -> dict[str, Optional[float]]:
    import yfinance as yf
    px = yf.download("SPY", start=(start - timedelta(days=10)).isoformat(),
                     end=(max(ends.values()) + timedelta(days=2)).isoformat(),
                     auto_adjust=True, progress=False)["Close"].squeeze()
    px.index = px.index.date

    def at(d):
        s = px[[i <= d for i in px.index]]
        return float(s.iloc[-1]) if len(s) else None

    p0 = at(start)
    return {k: (at(e) / p0 - 1 if p0 and at(e) else None) for k, e in ends.items()}


# ── Point-in-time snapshot ───────────────────────────────────────────────────
def _asof(rows: list[dict], d: date, lag: int) -> list[dict]:
    cut = d - timedelta(days=lag)
    return [r for r in rows if r["_d"] <= cut]


def _ttm(q: list[dict], a: list[dict], key: str, d: date) -> Optional[float]:
    """4 of the latest 5 public quarters; else latest public annual value."""
    if q and (d - q[0]["_d"]).days <= STALE_Q:
        vals = [r[key] for r in q[:5] if r.get(key) is not None]
        if len(vals) >= 4:
            return sum(vals[:4])
    if a and a[0].get(key) is not None:
        return a[0][key]
    return None


def _latest(rows_q: list[dict], rows_a: list[dict], key: str) -> Optional[float]:
    """Most recent non-null value across quarterly and annual rows."""
    merged = sorted(rows_q + rows_a, key=lambda r: r["_d"], reverse=True)
    for r in merged:
        if r.get(key) is not None:
            return r[key]
    return None


def _fcf_row(r: dict) -> dict:
    r = dict(r)
    if r.get("free_cash_flow") is None and r.get("operating_cash_flow") is not None \
            and r.get("capex") is not None:
        r["free_cash_flow"] = r["operating_cash_flow"] + r["capex"]
    return r


def build_universe_at(d: date, lag_q: int, lag_a: int, S: dict, companies: dict,
                      now_snap: dict, px_d: dict, px_snapdate: dict,
                      lookback: int = 3) -> dict[str, dict]:
    """Return {ticker: ctx_inputs} with a rebuilt snapshot as of d."""
    inc, bal, cf = S["inc"], S["bal"], S["cf"]
    out = {}
    for t, comp in companies.items():
        iq, ia = _asof(inc[(t, "quarterly")], d, lag_q), _asof(inc[(t, "annual")], d, lag_a)
        bq, ba = _asof(bal[(t, "quarterly")], d, lag_q), _asof(bal[(t, "annual")], d, lag_a)
        cq = [_fcf_row(r) for r in _asof(cf[(t, "quarterly")], d, lag_q)]
        ca = [_fcf_row(r) for r in _asof(cf[(t, "annual")], d, lag_a)
              if r.get("operating_cash_flow") is not None]
        if not (iq or ia):
            continue

        rev = _ttm(iq, ia, "revenue", d)
        ebitda = _ttm(iq, ia, "ebitda", d)
        op = _ttm(iq, ia, "operating_income", d)
        ie = _ttm(iq, ia, "interest_expense", d)
        fcf = _ttm(cq, ca, "free_cash_flow", d)
        tax = _latest(iq, ia, "tax_rate")
        cash = _latest(bq, ba, "cash_and_equivalents")
        debt = _latest(bq, ba, "total_debt")
        eq = _latest(bq, ba, "total_equity")

        # Market cap at d.
        mcap = None
        ns = now_snap.get(t)
        if ns and ns.get("market_cap") and t in px_d and px_snapdate.get(t):
            mcap = ns["market_cap"] * px_d[t] / px_snapdate[t]
            sh_d = _latest(iq, ia, "shares_diluted")
            sh_now = _latest(inc[(t, "quarterly")], inc[(t, "annual")], "shares_diluted")
            if sh_d and sh_now and 0.8 <= sh_d / sh_now <= 1.25:
                mcap *= sh_d / sh_now

        ev = mcap + debt - cash if (mcap is not None and debt is not None and cash is not None) else None
        net_debt = (debt or 0) - (cash or 0) if (debt is not None or cash is not None) else None

        roic = None
        if op is not None and tax is not None and None not in (eq, debt, cash):
            ic = eq + debt - cash
            if ic > 0:
                roic = op * (1 - tax) / ic

        # Annual rows with no revenue (yfinance leaves the oldest year empty) are dropped.
        ia = [r for r in ia if r.get("revenue") is not None]
        cagr = None
        if len(ia) > lookback:
            r0, rn = ia[0].get("revenue"), ia[lookback].get("revenue")
            if r0 and rn and rn > 0 and r0 > 0:
                cagr = (r0 / rn) ** (1 / lookback) - 1

        snap = {
            "ticker": t, "sector": comp["sector"], "company_name": comp.get("company_name"),
            "index_name": comp["index_name"],
            "roic": roic, "operating_income_ttm": op, "interest_expense_ttm": ie,
            "ebitda_ttm": ebitda, "net_debt": net_debt, "total_debt": debt,
            "fcf_yield": (fcf / mcap) if (fcf is not None and mcap) else None,
            "ev_ebitda": (ev / ebitda) if (ev is not None and ebitda) else None,
            "revenue_cagr_3yr": cagr, "_mcap": mcap, "_rev": rev,
        }
        out[t] = {"snap": snap, "inc_a": ia, "inc_q": iq, "bal_a": ba,
                  "cf_a": ca, "cf_q": cq,
                  "_n_annual_full": len(inc[(t, "annual")])}
    return out


def sector_medians(uni: dict[str, dict]) -> dict[str, dict[str, float]]:
    """Same cleaning as sector_stats: drop nulls; ev_ebitda positive-only; only
    BENCHMARK_INDEX members set the medians."""
    vals: dict[tuple[str, str], list[float]] = defaultdict(list)
    for u in uni.values():
        s = u["snap"]
        if s["index_name"] != BENCHMARK_INDEX:
            continue
        for m in ("roic", "fcf_yield", "ev_ebitda", "revenue_cagr_3yr"):
            v = s.get(m)
            if v is None or (m == "ev_ebitda" and v <= 0):
                continue
            vals[(s["sector"], m)].append(v)
    med: dict[str, dict[str, float]] = defaultdict(dict)
    for (sec, m), v in vals.items():
        med[sec][m] = float(pd.Series(v).median())
    add_net_debt_ebitda_medians({t: u["snap"] for t, u in uni.items()}, med)
    return med


def _short_1_4(u: dict, lb: int) -> Optional[bool]:
    ia = u["inc_a"]
    if len(ia) <= lb:
        return None
    gm = lambda r: (r["gross_profit"] / r["revenue"]) if (r.get("gross_profit") is not None and r.get("revenue")) else None
    g0, gn = gm(ia[0]), gm(ia[lb])
    return None if (g0 is None or gn is None) else g0 >= gn


def _short_4_2(u: dict, lb: int) -> Optional[bool]:
    ca, ia = u["cf_a"], u["inc_a"]
    paid = [(r.get("dividends_paid") is not None and r["dividends_paid"] < 0) for r in ca[:lb + 1]]
    div = all(paid) if len(ca) >= lb + 1 else (None if all(paid) else False)
    sh = lambda r: r.get("shares_diluted") or r.get("shares_basic")
    buy = None
    if len(ia) > lb and sh(ia[0]) and sh(ia[lb]):
        buy = sh(ia[0]) < sh(ia[lb])
    if div is True or buy is True:
        return True
    return None if (div is None or buy is None) else False


def classify(uni: dict[str, dict], full_history_1_1: bool = True,
             lookback: int = 3) -> pd.DataFrame:
    med = sector_medians(uni)
    ex, miss = defaultdict(int), defaultdict(int)
    rows = []
    for t, u in uni.items():
        c = Ctx(u["snap"], u["inc_a"], u["inc_q"], u["bal_a"], u["cf_a"], u["cf_q"], med)
        res = evaluate(c, ex, miss)
        if full_history_1_1:
            res["1.1"] = u["_n_annual_full"] >= 4
        if lookback != 3 and c.sector:     # same rules, shorter t-N comparison
            res["1.4"] = None if c.sector == "Financials" else _short_1_4(u, lookback)
            res["4.2"] = _short_4_2(u, lookback)
        passed, appl, pct, cat, missing, note = categorise(res, c.sector)
        row = {"ticker": t, "sector": c.sector, "index_name": u["snap"]["index_name"],
               "category": cat,
               "passed": passed, "applicable": appl, "pass_pct": pct,
               "missing_rules": ",".join(missing) or None, "category_note": note}
        row.update({RULE_COL[r]: res[r] for r in RULE_IDS})
        rows.append(row)
    return pd.DataFrame(rows)


def recategorise(df: pd.DataFrame, drop: tuple[str, ...] = (),
                 gates: bool = True) -> pd.DataFrame:
    """Re-derive category/passed/applicable from the stored rule columns, treating
    the rules in `drop` as not applicable (None) — a filter variant without them.
    gates=False drops the shortlist gates (min applicable / missing data)."""
    df = df.copy()
    out = []
    for _, r in df.iterrows():
        res = {rid: (None if (rid in drop or pd.isna(r[RULE_COL[rid]])) else bool(r[RULE_COL[rid]]))
               for rid in RULE_IDS}
        p, a, pct, cat, missing, note = categorise(res, r["sector"], not_applicable=drop)
        if not gates and note:          # variant without the shortlist gates
            cat, note = "shortlist", None
        out.append((p, a, pct, cat, ",".join(missing) or None, note))
    (df["passed"], df["applicable"], df["pass_pct"], df["category"],
     df["missing_rules"], df["category_note"]) = zip(*out)
    return df


VARIANTS: dict[str, tuple[str, ...]] = {
    "base": (),
    "sin gates (antes de 011)": (),
    "sin 1.1 (control)": ("1.1",),
    "sin 4.1": ("4.1",),
    "sin 3.1": ("3.1",),
    "sin 4.1+3.1": ("4.1", "3.1"),
    "sin 4.1+3.1+2.2": ("4.1", "3.1", "2.2"),
}


def variant_report(detail: list[pd.DataFrame], horizons: list[str]) -> pd.DataFrame:
    """Compare shortlist performance of each filter variant across formation dates."""
    rows = []
    for name, drop in VARIANTS.items():
        for df in detail:
            v = recategorise(df, drop, gates=not name.startswith("sin gates"))
            sl = v[v.category == "shortlist"]
            for h in horizons:
                if h not in v or v[h].isna().all():
                    continue
                ret = pd.to_numeric(v[h], errors="coerce")
                sec_mean = ret.groupby(v["sector"]).transform("mean")
                r_sl = ret[sl.index]
                rows.append({
                    "variant": name, "formation_date": v["formation_date"].iloc[0], "horizon": h,
                    "n_shortlist": len(sl), "n_fin": int((sl.sector == "Financials").sum()),
                    "mean": r_sl.mean(), "median": r_sl.median(),
                    "excess_vs_universe": r_sl.mean() - ret.mean(),
                    "excess_median": r_sl.median() - ret.median(),
                    "excess_vs_sector": (ret - sec_mean)[sl.index].mean(),
                })
    rep = pd.DataFrame(rows)
    print("\n\n══ Variantes del filtro — shortlist vs universo (promedio entre fechas) ══")
    for h in horizons:
        s = rep[rep.horizon == h]
        if s.empty:
            continue
        g = s.groupby("variant", sort=False).agg(
            fechas=("formation_date", "count"),
            n_SL=("n_shortlist", "mean"), n_Fin=("n_fin", "mean"),
            media=("mean", "mean"),
            exceso=("excess_vs_universe", "mean"),
            gana=("excess_vs_universe", lambda x: f"{int((x > 0).sum())}/{len(x)}"),
            exceso_mediana=("excess_median", "mean"),
            exceso_sector=("excess_vs_sector", "mean"),
        )
        for c in ["media", "exceso", "exceso_mediana", "exceso_sector"]:
            g[c] = (g[c] * 100).round(1)
        g[["n_SL", "n_Fin"]] = g[["n_SL", "n_Fin"]].round(0).astype(int)
        print(f"\n  Horizonte {h}  (retornos en %, exceso en puntos)")
        print(g.to_string())
    return rep


# ── Size ("too big to fail") analysis ────────────────────────────────────────
# Second share class of a company already in the universe: yfinance reports the
# whole company's market cap on both, so ranking both would double-count it.
DUPLICATE_SHARE_CLASSES = {"GOOG", "FOX", "NWS"}
SIZE_BUCKETS = [("Top 10", 0, 10), ("Top 11-50", 10, 50), ("Resto", 50, None)]


def _size_bucket(rank: int) -> str:
    for name, lo, hi in SIZE_BUCKETS:
        if rank > lo and (hi is None or rank <= hi):
            return name
    return "Resto"


def _month_ends(d: date, end: date) -> list[date]:
    out, k = [], 1
    while True:
        m = d + timedelta(days=round(30.44 * k))
        if m >= end:
            out.append(end)
            return out
        out.append(m)
        k += 1


def size_report(detail: list[pd.DataFrame], px, last: date,
                horizons: list[str]) -> pd.DataFrame:
    """Do the biggest companies AT THE FORMATION DATE (point-in-time market cap,
    no look-ahead) beat the rest, and do they fall less?"""
    rows, dd_rows, cross = [], [], []
    for df in detail:
        d = date.fromisoformat(df["formation_date"].iloc[0])
        v = df[df["mcap"].notna() & ~df["ticker"].isin(DUPLICATE_SHARE_CLASSES)].copy()
        v["size_rank"] = v["mcap"].rank(ascending=False, method="first").astype(int)
        v["bucket"] = v["size_rank"].map(_size_bucket)
        v["decile"] = pd.qcut(v["size_rank"], 10, labels=[f"D{i}" for i in range(1, 11)])
        for h in horizons:
            if h not in v or v[h].isna().all():
                continue
            ret = pd.to_numeric(v[h], errors="coerce")
            uni = ret.mean()
            for col in ("bucket", "decile"):
                for g, r in ret.groupby(v[col], observed=True):
                    rows.append({"formation_date": d.isoformat(), "horizon": h, "kind": col,
                                 "group": g, "n": int(r.notna().sum()), "mean": r.mean(),
                                 "median": r.median(), "excess": r.mean() - uni})
            if h == "to_date":
                for (b, c), r in ret.groupby([v["bucket"], v["category"]]):
                    cross.append({"formation_date": d.isoformat(), "bucket": b, "category": c,
                                  "n": int(r.notna().sum()), "excess": r.mean() - uni})

        # Drawdowns over the 12 months after d (or to date), monthly resolution.
        end = min(d + timedelta(days=365), last)
        p0 = px(d)
        path = [px(m) for m in _month_ends(d, end)]
        groups = {b: v[v.bucket == b].ticker for b, _, _ in SIZE_BUCKETS}
        groups["Universo EW"] = v.ticker
        for g, tick in groups.items():
            tick = [t for t in tick if t in p0 and all(t in p for p in path)]
            if not tick:
                continue
            rel = pd.DataFrame([[p[t] / p0[t] for t in tick] for p in path], columns=tick)
            rel = pd.concat([pd.DataFrame([[1.0] * len(tick)], columns=tick), rel], ignore_index=True)
            port = rel.mean(axis=1)                              # EW portfolio index
            port_dd = (port / port.cummax() - 1).min()
            stock_dd = (rel / rel.cummax() - 1).min()            # per-stock max drawdown
            dd_rows.append({"formation_date": d.isoformat(), "group": g, "n": len(tick),
                            "dd_cartera": port_dd, "dd_accion_mediana": stock_dd.median(),
                            "pct_caida_30": (stock_dd <= -0.30).mean(),
                            "pct_caida_50": (stock_dd <= -0.50).mean()})

    rep = pd.DataFrame(rows)
    order = [b for b, _, _ in SIZE_BUCKETS]
    print("\n\n══ Tamaño point-in-time — exceso vs universo EW (promedio entre fechas) ══")
    for h in horizons:
        s = rep[(rep.horizon == h) & (rep.kind == "bucket")]
        if s.empty:
            continue
        g = s.groupby("group").agg(fechas=("formation_date", "count"), n=("n", "mean"),
                                   media=("mean", "mean"), exceso=("excess", "mean"),
                                   gana=("excess", lambda x: f"{int((x > 0).sum())}/{len(x)}"))
        g = g.reindex(order)
        g[["media", "exceso"]] = (g[["media", "exceso"]] * 100).round(1)
        g["n"] = g["n"].round(0).astype(int)
        print(f"\n  Horizonte {h}  (retornos en %, exceso en puntos)")
        print(g.to_string())

    s = rep[(rep.horizon == "to_date") & (rep.kind == "decile")]
    if not s.empty:
        g = s.groupby("group", observed=True)["excess"].mean().mul(100).round(1)
        g = g.reindex([f"D{i}" for i in range(1, 11)])
        print("\n  Deciles por tamaño (D1 = más grandes), exceso 'a la fecha' promedio:")
        print("   " + "  ".join(f"{k}: {v:+.1f}" for k, v in g.items()))

    dd = pd.DataFrame(dd_rows)
    if not dd.empty:
        g = dd.groupby("group").agg(fechas=("formation_date", "count"), n=("n", "mean"),
                                    dd_cartera=("dd_cartera", "mean"),
                                    dd_accion_mediana=("dd_accion_mediana", "mean"),
                                    pct_caida_30=("pct_caida_30", "mean"),
                                    pct_caida_50=("pct_caida_50", "mean"))
        g = g.reindex(order + ["Universo EW"])
        for c in ["dd_cartera", "dd_accion_mediana", "pct_caida_30", "pct_caida_50"]:
            g[c] = (g[c] * 100).round(1)
        g["n"] = g["n"].round(0).astype(int)
        print("\n  Caídas en los 12m siguientes (resolución mensual, en %):")
        print("   dd_cartera = peor caída de la cartera EW del grupo; dd_accion_mediana = peor")
        print("   caída de la acción típica; pct_caida_30/50 = % de acciones que cayeron ≥30%/≥50%")
        print(g.to_string())
        for dt, sub in dd.groupby("formation_date"):
            print(f"   {dt}: " + "  ".join(f"{r.group}: {r.dd_cartera*100:+.1f}%"
                                         for r in sub.itertuples()))

    cr = pd.DataFrame(cross)
    if not cr.empty:
        g = cr.groupby(["bucket", "category"]).agg(n=("n", "mean"), exceso=("excess", "mean"))
        g["exceso"] = (g["exceso"] * 100).round(1)
        g["n"] = g["n"].round(1)
        print("\n  Tamaño × categoría de reglas — exceso 'a la fecha' vs universo (pp):")
        print(g["exceso"].unstack().reindex(order).to_string())
        print("  (n promedio por celda)")
        print(g["n"].unstack().reindex(order).to_string())

    print("\n  ⚠ Muestra corta (un solo régimen de mercado) y universo = S&P 500 de hoy "
          "(survivorship): las empresas que salieron del índice no están.")
    return rep


# ── Main ─────────────────────────────────────────────────────────────────────
def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Point-in-time backtest of the rule filter.")
    ap.add_argument("--dates", default=",".join(DEFAULT_DATES))
    ap.add_argument("--validate", action="store_true",
                    help="Rebuild 'today' with zero lag and compare to latest rule_results.")
    ap.add_argument("--out", default=None, help="CSV path for per-ticker detail.")
    ap.add_argument("--lookback", type=int, default=3,
                    help="Years back for rules 1.4/4.1/4.2 (3 = production; 2 makes "
                         "pre-2026 dates comparable, since FY2021 statements are empty).")
    ap.add_argument("--drop-rules", default="",
                    help="Comma-separated rule ids treated as not applicable, e.g. 4.1,3.1")
    ap.add_argument("--variants", action="store_true",
                    help="Also compare the predefined filter variants (VARIANTS).")
    ap.add_argument("--size", action="store_true",
                    help="Also report returns/drawdowns by point-in-time market-cap rank.")
    args = ap.parse_args(argv)
    drop = tuple(x.strip() for x in args.drop_rules.split(",") if x.strip())

    print("Loading statements, companies, snapshots...")
    S = {"inc": load_statements("income_statements", INC_COLS),
         "bal": load_statements("balance_sheets", BAL_COLS),
         "cf": load_statements("cash_flows", CF_COLS)}
    for k in S:                                   # missing keys → empty lists
        S[k] = defaultdict(list, S[k])
    companies = {c["ticker"]: c for c in load_companies()
                 if c.get("is_active") and c.get("sector")}
    now_snap: dict[str, dict] = {}
    for r in fetch_all("fundamentals_snapshot", "ticker,snapshot_date,market_cap"):
        if r["ticker"] not in now_snap or r["snapshot_date"] > now_snap[r["ticker"]]["snapshot_date"]:
            now_snap[r["ticker"]] = {"snapshot_date": r["snapshot_date"], "market_cap": _f(r["market_cap"])}

    # Adjusted price at each ticker's own snapshot date (for the mcap rescale).
    px_cache: dict[date, dict] = {}

    def px(d: date) -> dict:
        if d not in px_cache:
            px_cache[d] = prices_on(d)
        return px_cache[d]

    px_snapdate: dict[str, float] = {}
    for sd in sorted({v["snapshot_date"] for v in now_snap.values()}):
        p = px(date.fromisoformat(sd))
        for t, v in now_snap.items():
            if v["snapshot_date"] == sd and t in p:
                px_snapdate[t] = p[t]

    last = latest_price_date()

    if args.validate:
        uni = build_universe_at(last, 0, 0, S, companies, now_snap, px(last), px_snapdate)
        df = classify(uni, full_history_1_1=False)
        rr = fetch_all("rule_results", "ticker,category,calculated_at")
        lt = max(r["calculated_at"] for r in rr)
        live = {r["ticker"]: r["category"] for r in rr if r["calculated_at"] == lt}
        df["live"] = df["ticker"].map(live)
        agree = (df["category"] == df["live"]).mean()
        print(f"\nValidation vs rule_results @ {lt}: {agree:.1%} same category")
        print(pd.crosstab(df["live"], df["category"], margins=True))
        return

    dates = [date.fromisoformat(x.strip()) for x in args.dates.split(",")]
    summary, detail = [], []
    for d in dates:
        uni = build_universe_at(d, LAG_Q, LAG_A, S, companies, now_snap, px(d), px_snapdate,
                                lookback=args.lookback)
        df = classify(uni, lookback=args.lookback)
        df["mcap"] = df["ticker"].map({t: u["snap"]["_mcap"] for t, u in uni.items()})
        if drop:
            df = recategorise(df, drop)
        p0 = px(d)
        ends = {k: d + timedelta(days=n) for k, n in HORIZONS.items() if d + timedelta(days=n) <= last}
        ends["to_date"] = last
        for k, e in ends.items():
            pe = px(e)
            df[k] = [(pe[t] / p0[t] - 1) if (t in p0 and t in pe) else None for t in df["ticker"]]
        spy = spy_returns(d, ends)
        df["formation_date"] = d.isoformat()
        detail.append(df)

        cats = df["category"].value_counts().to_dict()
        print(f"\n━━ {d}  shortlist={cats.get('shortlist',0)} watchlist={cats.get('watchlist',0)} "
              f"rejected={cats.get('rejected',0)}  (Financials in shortlist: "
              f"{((df.category=='shortlist') & (df.sector=='Financials')).sum()})")
        groups = {
            "shortlist": df[df.category == "shortlist"],
            "shortlist ex-Fin": df[(df.category == "shortlist") & (df.sector != "Financials")],
            "watchlist": df[df.category == "watchlist"],
            "rejected": df[df.category == "rejected"],
            "universe EW": df,
        }
        for k in ends:
            line = {"formation_date": d.isoformat(), "horizon": k, "end": ends[k].isoformat()}
            for g, sub in groups.items():
                line[g] = pd.to_numeric(sub[k], errors="coerce").mean()
                line[f"n_{g}"] = int(sub[k].notna().sum())
            line["SPY"] = spy.get(k)
            summary.append(line)
            print(f"   {k:>7} → {ends[k]}  " + "  ".join(
                f"{g}: {line[g]*100:+6.1f}%" for g in groups) + f"  SPY: {line['SPY']*100:+6.1f}%")

    summ = pd.DataFrame(summary)
    print("\n\nAverage excess return vs universe EW (by horizon, across formation dates):")
    for h in ["3m", "6m", "12m", "to_date"]:
        s = summ[summ.horizon == h]
        if s.empty:
            continue
        ex = {g: (s[g] - s["universe EW"]) for g in ["shortlist", "shortlist ex-Fin", "watchlist", "rejected"]}
        print(f"   {h:>7} (n={len(s)} dates): " + "  ".join(
            f"{g}: {v.mean()*100:+5.1f}pp (beats {int((v > 0).sum())}/{len(s)})" for g, v in ex.items()))

    if args.variants:
        rep = variant_report(detail, ["3m", "6m", "12m", "to_date"])
        if args.out:
            rep.to_csv(args.out.replace(".csv", "_variants.csv"), index=False)

    if args.size:
        rep = size_report(detail, px, last, ["3m", "6m", "12m", "to_date"])
        if args.out:
            rep.to_csv(args.out.replace(".csv", "_size.csv"), index=False)

    if args.out:
        pd.concat(detail).to_csv(args.out, index=False)
        summ.to_csv(args.out.replace(".csv", "_summary.csv"), index=False)
        print(f"\nWrote {args.out} and its _summary.csv")


if __name__ == "__main__":
    main()
