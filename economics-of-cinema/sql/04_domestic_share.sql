-- Act II: has the box office shifted from the US and Canada to the rest of the world?
-- Films and average domestic share (domestic gross / worldwide gross) by release year,
-- by budget tier and by genre, stacked in one table: `dimension` says which grouping a row
-- belongs to, `value` which group.
--
-- Only films with money from The Numbers have a domestic gross (2000-2022). Films whose
-- worldwide gross equals their domestic gross (share >= :full_domestic) are left out: their
-- international gross was not reported, not zero. Same rule as
-- src.analysis.domestic_share_films(). Genres use the 'Other' grouping of
-- 02_genre_popularity.sql, counted on these films.
--
-- Medians and percentiles are not here: SQLite has no MEDIAN, so they come from pandas.
-- Parameters: :numbers, :full_domestic, :min_genre_films.

WITH shares AS (
    SELECT *
    FROM films
    WHERE money_source = :numbers
      AND domestic_share IS NOT NULL
      AND domestic_share < :full_domestic
),
genre_counts AS (
    SELECT primary_genre, COUNT(*) AS n
    FROM shares
    WHERE primary_genre IS NOT NULL
    GROUP BY primary_genre
),
grouped AS (
    SELECT
        s.*,
        CASE WHEN g.n < :min_genre_films THEN 'Other' ELSE s.primary_genre END AS genre
    FROM shares AS s
    JOIN genre_counts AS g USING (primary_genre)
)
SELECT 'release_year' AS dimension, CAST(release_year AS TEXT) AS value,
       COUNT(*) AS films, AVG(domestic_share) AS mean_share
FROM shares
GROUP BY release_year

UNION ALL

SELECT 'budget_tier', budget_tier, COUNT(*), AVG(domestic_share)
FROM shares
GROUP BY budget_tier

UNION ALL

SELECT 'genre', genre, COUNT(*), AVG(domestic_share)
FROM grouped
GROUP BY genre

ORDER BY dimension, value;
