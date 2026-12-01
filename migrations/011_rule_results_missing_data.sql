-- Migration: 011_rule_results_missing_data
-- Separates "missing data" from "sector-exempt" in rule_results (both are NULL
-- in the rule columns) and records why a company that passed every rule it was
-- tested on was held back from the shortlist. See rule_engine.py docstring:
--   - fewer than 8 applicable rules (Financials: 5 of 11) → watchlist
--   - missing data on >= 2 rules, or on a valuation rule (3.1/3.2) → watchlist
--
-- missing_count  = # active rules that are NULL for lack of data (not exempt)
-- missing_rules  = those rule ids, comma-separated (e.g. '1.2,1.4,4.1')
-- category_note  = reason for the demotion; NULL when no gate applied
--
-- Existing rows keep NULL in the new columns. Run once in the Supabase SQL editor.
-- The anon SELECT grant from migration 010 covers the new columns.

ALTER TABLE rule_results ADD COLUMN IF NOT EXISTS missing_count INTEGER;
ALTER TABLE rule_results ADD COLUMN IF NOT EXISTS missing_rules TEXT;
ALTER TABLE rule_results ADD COLUMN IF NOT EXISTS category_note TEXT;
