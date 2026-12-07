-- Act II: do studios that release more films a year earn less per film?
-- Slate size = films a studio (primary_company) released in a year, counted in films_clean.
-- One row per slate band: studio-years, films, hit rate (breakeven_flag) and flop rate
-- (gross_multiple < :flop_multiple). Same bands as src.analysis.SLATE_BINS:
-- 1, 2-3, 4-6, 7+ films a year. Films with no primary_company are left out.
--
-- Medians are not here: SQLite has no MEDIAN, so they come from pandas.
-- Parameters: :flop_multiple.

WITH slates AS (
    SELECT primary_company, release_year, COUNT(*) AS slate_size
    FROM films
    WHERE primary_company IS NOT NULL
    GROUP BY primary_company, release_year
),
banded AS (
    SELECT
        f.*,
        s.slate_size,
        CASE
            WHEN s.slate_size = 1 THEN '1'
            WHEN s.slate_size <= 3 THEN '2-3'
            WHEN s.slate_size <= 6 THEN '4-6'
            ELSE '7+'
        END AS slate_band
    FROM films AS f
    JOIN slates AS s USING (primary_company, release_year)
)
SELECT
    slate_band,
    COUNT(DISTINCT primary_company || '|' || release_year) AS studio_years,
    COUNT(*) AS films,
    AVG(breakeven_flag) AS hit_rate,
    AVG(CASE WHEN gross_multiple < :flop_multiple THEN 1.0 ELSE 0.0 END) AS flop_rate
FROM banded
GROUP BY slate_band
ORDER BY slate_band;
