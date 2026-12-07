-- Act II: which bets are riskiest, by genre x budget tier?
-- Films, hit rate and flop rate for every genre x tier cell that has films.
--
-- Same genre grouping as 02_genre_popularity.sql. Cells with fewer than 30 films are
-- still returned here; the notebook greys them out. The spread of outcomes (median and
-- percentiles of the gross multiple) is computed in pandas: SQLite has no MEDIAN.
-- Parameters: :min_genre_films, :flop_multiple.

WITH genre_counts AS (
    SELECT primary_genre, COUNT(*) AS n
    FROM films
    WHERE primary_genre IS NOT NULL
    GROUP BY primary_genre
),
grouped AS (
    SELECT
        f.*,
        CASE WHEN g.n < :min_genre_films THEN 'Other' ELSE f.primary_genre END AS genre
    FROM films AS f
    JOIN genre_counts AS g USING (primary_genre)
)
SELECT
    genre,
    budget_tier,
    COUNT(*)                             AS films,
    AVG(breakeven_flag)                  AS hit_rate,
    AVG(gross_multiple < :flop_multiple) AS flop_rate
FROM grouped
GROUP BY genre, budget_tier
ORDER BY genre, MIN(real_budget);
