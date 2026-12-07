-- Act II: how much of the slate is franchise films, and do they return more?
-- Needs the films table joined to data/processed/franchise_flags.csv: `kind` is
-- 'Franchise' (continues an earlier film: sequel, prequel, spin-off, reboot, remake) or
-- 'Original' (src.analysis.with_franchise).
--
-- One row per dimension, group and kind: films, hit rate (breakeven_flag) and flop rate
-- (gross_multiple < :flop_multiple). `dimension` is release_year (the franchise share is
-- franchise films / all films in the year) or budget_tier (franchise vs original within a
-- tier, so budget does not drive the gap).
--
-- Medians are not here: SQLite has no MEDIAN, so they come from pandas.
-- Parameters: :flop_multiple.

SELECT
    'release_year' AS dimension,
    CAST(release_year AS TEXT) AS value,
    kind,
    COUNT(*) AS films,
    AVG(breakeven_flag) AS hit_rate,
    AVG(CASE WHEN gross_multiple < :flop_multiple THEN 1.0 ELSE 0.0 END) AS flop_rate
FROM films
GROUP BY release_year, kind

UNION ALL

SELECT
    'budget_tier', budget_tier, kind,
    COUNT(*),
    AVG(breakeven_flag),
    AVG(CASE WHEN gross_multiple < :flop_multiple THEN 1.0 ELSE 0.0 END)
FROM films
GROUP BY budget_tier, kind

ORDER BY dimension, value, kind;
