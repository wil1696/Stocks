-- Migration: 012_companies_index_name
-- Tags each company with the index it was seeded from, so the universe can grow
-- beyond the S&P 500 (S&P MidCap 400 first) without seed_universe.py
-- deactivating the other index's rows.
--
--   index_name = 'sp500' | 'sp400'
--
-- Sector statistics, rule-engine medians and percentile ranks are still computed
-- over the S&P 500 only (sector_stats.BENCHMARK_INDEX); other indices are
-- measured against that yardstick.
--
-- Run once in the Supabase SQL editor.

ALTER TABLE companies ADD COLUMN IF NOT EXISTS index_name TEXT;

-- Every row seeded so far came from the S&P 500.
UPDATE companies SET index_name = 'sp500' WHERE index_name IS NULL;

CREATE INDEX IF NOT EXISTS idx_companies_index_active
    ON companies (index_name, is_active);

-- Make PostgREST pick up new columns now (also covers migration 011's
-- rule_results columns if the API hasn't seen them yet).
NOTIFY pgrst, 'reload schema';
