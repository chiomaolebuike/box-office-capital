# Data dictionary: `data/processed/films_clean.csv`

Produced by `python -m src.clean` (see `src/clean.py`). One row per film.

| Column | Type | Description | Source |
|---|---|---|---|
| `tmdb_id` | integer | Unique TMDB film id | TMDB |
| `title` | text | Film title | TMDB |
| `release_year` | integer | Year of release (2000–2026) | TMDB |
| `release_month` | integer | Month of release (1–12) | TMDB |
| `primary_genre` | text | First genre listed | TMDB |
| `primary_company` | text | First production company listed | TMDB |
| `runtime` | integer (minutes) | Running time | TMDB |
| `original_language` | text | ISO language code | TMDB |
| `budget` | number (USD) | Production budget, nominal | The Numbers, else TMDB |
| `worldwide_gross` | number (USD) | Worldwide box office, nominal | The Numbers, else TMDB |
| `domestic_gross` | number (USD) | US and Canada box office, nominal; empty if unknown | The Numbers |
| `real_budget` | number (latest-year USD) | Budget adjusted for inflation with US CPI (annual average) | Calculated |
| `real_gross` | number (latest-year USD) | Worldwide gross adjusted for inflation | Calculated |
| `gross_multiple` | number | `worldwide_gross / budget` | Calculated |
| `breakeven_flag` | boolean | `gross_multiple >= 2.5` | Calculated |
| `domestic_share` | number (0–1) | `domestic_gross / worldwide_gross`; empty if unknown | Calculated |
| `budget_tier` | text | Under $10M, $10–50M, $50–100M, $100–200M, $200M+ (real budget) | Calculated |
| `money_source` | text | `the_numbers` or `tmdb`: where the money figures came from | Calculated |
| `matched` | boolean | Whether the film was matched to The Numbers | Calculated |

## Data rules applied
- A budget or revenue of 0 or less is treated as unknown, and those films are excluded.
- Money from The Numbers written as text (`$35,000,000`) is converted to numbers.
- Budgets under $10,000 are excluded.
- Duplicate films (same `tmdb_id`) are removed.
- Films are matched across sources on a cleaned title key plus release year.

## Match quality
- Films in TMDB after filtering: _[fill in]_
- Matched to The Numbers: _[fill in]_ (_[x]_%)
- Hand-checked matches: 20, of which _[x]_ were correct
