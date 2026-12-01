"""
seed_universe.py
Pulls the current S&P 500 and S&P MidCap 400 constituent lists from Wikipedia
and upserts them into the `companies` table in Supabase, tagging each row with
`index_name` ('sp500' | 'sp400', migration 012). Idempotent — safe to re-run
weekly as the indices change.

Behaviour:
  - Tickers in the seeded lists are upserted with is_active=TRUE and their
    current index_name (a 400→500 promotion just updates the tag).
  - Tickers whose stored index_name is one of the seeded indices but that are
    no longer in any seeded list are flipped to is_active=FALSE (soft-delete,
    preserves historical stock_prices via FK). Rows from other indices are
    never touched, so `--index sp400` can't deactivate the S&P 500.
  - All fields (company_name, sector, sub_industry, date_added) are refreshed
    on every run so Wikipedia changes flow through.

Usage:
    python3 seed_universe.py                   # S&P 500 + S&P 400
    python3 seed_universe.py --index sp400     # one index only
    python3 seed_universe.py --dry-run         # print what would change, no writes
"""
from __future__ import annotations

import argparse
import os
from datetime import datetime

import pandas as pd
from dotenv import load_dotenv
from supabase import create_client

from fetch_sp500 import INDEX_URLS, fetch_index

load_dotenv()

client = create_client(
    os.environ["SUPABASE_URL"],
    os.environ["SUPABASE_SERVICE_KEY"],
)


def _parse_date_added(value) -> str | None:
    """Wikipedia's 'Date added' column is mostly YYYY-MM-DD strings but has
    edge cases (NaN, empty, occasionally a parenthetical note). Return an ISO
    date string or None."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    s = str(value).strip()
    if not s or s.lower() == "nan":
        return None
    # Strip any trailing parenthetical (e.g. "1976-12-31 (founded)")
    s = s.split("(")[0].strip()
    try:
        return datetime.strptime(s[:10], "%Y-%m-%d").date().isoformat()
    except ValueError:
        return None


def build_rows(df: pd.DataFrame) -> list[dict]:
    """Map the fetch_sp500 DataFrame to companies-table row dicts."""
    rows = []
    for _, r in df.iterrows():
        rows.append({
            "ticker":       r["ticker"],
            "name":         r["name"],            # keep legacy column populated
            "company_name": r["name"],
            "sector":       r["sector"],
            "sub_industry": r["sub_industry"],
            "date_added":   _parse_date_added(r.get("date_added")),
            "index_name":   r["index_name"],
            "is_active":    True,
        })
    return rows


def fetch_existing() -> dict[str, str | None]:
    """{ticker: index_name} for every row in companies (any status). Fails with a
    pointer to migration 012 if the index_name column doesn't exist yet."""
    try:
        rows, start = [], 0
        while True:                       # PostgREST caps responses at 1000 rows
            batch = (client.table("companies").select("ticker,index_name")
                     .order("ticker").range(start, start + 999).execute().data or [])
            rows += batch
            if len(batch) < 1000:
                break
            start += 1000
    except Exception as e:
        raise SystemExit("companies.index_name is missing — apply "
                         "migrations/012_companies_index_name.sql first.") from e
    return {row["ticker"]: row.get("index_name") for row in rows}


def upsert_active(rows: list[dict]) -> None:
    """Upsert the active universe. Done in chunks to stay under Supabase
    payload limits."""
    BATCH = 200
    for i in range(0, len(rows), BATCH):
        client.table("companies").upsert(
            rows[i:i + BATCH],
            on_conflict="ticker",
        ).execute()
        print(f"  upserted {min(i + BATCH, len(rows))}/{len(rows)}")


def deactivate_dropped(current_tickers: set[str], existing: set[str]) -> list[str]:
    """Flip is_active=FALSE for tickers in `existing` but not in `current_tickers`."""
    dropped = sorted(existing - current_tickers)
    if not dropped:
        return []
    # Update in chunks to keep the .in_() filter reasonable
    BATCH = 100
    for i in range(0, len(dropped), BATCH):
        chunk = dropped[i:i + BATCH]
        client.table("companies").update({"is_active": False}).in_("ticker", chunk).execute()
    return dropped


def summarize_by_sector(df: pd.DataFrame) -> None:
    print("\nBy sector:")
    counts = df.groupby("sector").size().sort_values(ascending=False)
    for sector, n in counts.items():
        print(f"  {sector:<30} {n:>3}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Seed the companies universe from S&P 500.")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print planned changes without writing to Supabase.")
    parser.add_argument("--index", choices=[*INDEX_URLS, "all"], default="all",
                        help="Which index to seed (default: all).")
    args = parser.parse_args()
    indices = list(INDEX_URLS) if args.index == "all" else [args.index]

    print("=" * 60)
    print(f"  Seeding companies universe from {' + '.join(indices)} (Wikipedia)")
    print("=" * 60)

    frames = []
    for idx in indices:
        part = fetch_index(idx)
        print(f"  {idx}: {len(part)} constituents")
        frames.append(part)
    df = pd.concat(frames, ignore_index=True)
    # A ticker in two lists (only during an index reshuffle) keeps the first:
    # sp500 is fetched first, so it wins.
    df = df.drop_duplicates(subset="ticker", keep="first")
    current_tickers = set(df["ticker"].tolist())
    print(f"  Fetched {len(df)} constituents across {df['sector'].nunique()} GICS sectors")

    existing_map = fetch_existing()
    existing = set(existing_map)
    # Only rows that belong to a seeded index can be dropped by this run. Legacy
    # rows without a tag were seeded from the S&P 500.
    in_scope = {t for t, idx in existing_map.items() if (idx or "sp500") in indices}
    to_add      = sorted(current_tickers - existing)
    to_refresh  = sorted(current_tickers & existing)
    to_drop     = sorted(in_scope - current_tickers)

    print(f"\n  Existing companies rows : {len(existing)}")
    print(f"  New tickers to add      : {len(to_add)}"
          + (f"  (e.g. {', '.join(to_add[:5])}{'...' if len(to_add) > 5 else ''})" if to_add else ""))
    print(f"  Existing to refresh     : {len(to_refresh)}")
    print(f"  Dropped from index      : {len(to_drop)}"
          + (f"  ({', '.join(to_drop)})" if to_drop and len(to_drop) <= 20 else ""))

    if args.dry_run:
        print("\n  --dry-run: no writes made.")
        summarize_by_sector(df)
        return

    print("\nUpserting active universe...")
    upsert_active(build_rows(df))

    if to_drop:
        print(f"\nDeactivating {len(to_drop)} dropped tickers...")
        deactivate_dropped(current_tickers, in_scope)

    summarize_by_sector(df)
    print("\nBy index:")
    for idx, n in df.groupby("index_name").size().items():
        print(f"  {idx:<30} {n:>3}")

    print("\n" + "=" * 60)
    print(f"  Done — {len(current_tickers)} active, {len(to_drop)} deactivated")
    print("=" * 60)


if __name__ == "__main__":
    main()
