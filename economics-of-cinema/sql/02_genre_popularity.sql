-- Act II: which genres are made most, and do they also earn the most?
-- Films made per genre (popularity) next to hit rate and flop rate (returns).
--
-- Films with no primary_genre (1.3%) are left out. Genres with fewer than
-- :min_genre_films films are grouped as 'Other', the same rule as
-- src.analysis.group_rare_genres().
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
    COUNT(*)                             AS films,
    AVG(breakeven_flag)                  AS hit_rate,
    AVG(gross_multiple < :flop_multiple) AS flop_rate
FROM grouped
GROUP BY genre
ORDER BY films DESC, genre;
