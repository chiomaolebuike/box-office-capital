-- Act I: does spending more buy success?
-- Films, hit rate and flop rate per budget tier, cheapest tier first.
--
-- hit_rate:  share of films with breakeven_flag (gross multiple >= 2.5)
-- hit_2_0x, hit_3_0x: the same at 2.0x and 3.0x, to check the result does not hang on 2.5x
-- flop_rate: share of films whose worldwide gross is below their budget (multiple < 1.0)
--
-- Medians and percentiles are not here: SQLite has no MEDIAN or PERCENTILE function,
-- so they are computed in pandas (src/analysis.py).
-- Parameters: :flop_multiple, :hit_low, :hit_high (from src.analysis.sql_params()).

SELECT
    budget_tier,
    COUNT(*)                            AS films,
    AVG(breakeven_flag)                 AS hit_rate,
    AVG(gross_multiple < :flop_multiple) AS flop_rate,
    AVG(gross_multiple >= :hit_low)     AS hit_2_0x,
    AVG(gross_multiple >= :hit_high)    AS hit_3_0x
FROM films
GROUP BY budget_tier
ORDER BY MIN(real_budget);   -- tiers are bands of real_budget, so this is cheapest first
