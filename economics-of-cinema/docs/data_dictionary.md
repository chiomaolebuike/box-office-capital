# Data dictionary

The tables this project builds, column by column, and the rules that shape them.

| File | Built by | One row per |
|---|---|---|
| [`data/processed/films_clean.csv`](#films_cleancsv) | `python -m src.clean` | film: the analysis table |
| [`data/processed/matches.csv`](#matchescsv) | `python src/match_films.py` | link between a film in The Numbers and a film in TMDB |
| [`data/manual/match_decisions.csv`](#match_decisionscsv) | a person, by hand | hand-check decision applied to the matches |

Figures below are from the run of 6 December 2026. To refresh the type, missing-value and
range figures after a rerun:

```python
import pandas as pd
from src.profile import profile_table
profile_table(pd.read_csv("data/processed/films_clean.csv"))
```

## The rules in brief

- **Study window:** films released **2000–2024** (TMDB release year).
- **Money is in two forms:** nominal (the year's own dollars) and real, restated in **2024 US dollars**
  with the annual average US CPI (FRED `CPIAUCSL`). The base year is fixed at 2024, not "the latest year".
- **Money source:** The Numbers is the source of truth for budget and gross. A film matched to
  The Numbers always takes its money from The Numbers, even when a figure there is unknown (it then
  stays unknown). TMDB's budget and revenue are used **only for films with no match** in The Numbers,
  and `money_source` says which source each row's money came from. The Numbers snapshot ends in
  November 2022, so every 2023–24 film takes its money from TMDB; so do 3,323 earlier films that
  The Numbers does not cover.

## `films_clean.csv`

7,601 films, one row each, sorted by release year and title. Unique on `tmdb_id`.

| Column | Type | Description | Source | Missing values | Range or example | Rule |
|---|---|---|---|---|---|---|
| `tmdb_id` | integer | TMDB film id | TMDB | 0% | 12 – 1,814,919 | Unique: duplicates removed |
| `title` | text | Film title as TMDB lists it | TMDB | 0% | *102 Dalmatians* (7,487 distinct: remakes share titles) | |
| `release_year` | integer | Year of release | TMDB | 0% | 2000 – 2024 | Only released films in 2000–2024 are kept |
| `release_month` | integer | Month of release | TMDB | 0% | 1 – 12 | |
| `primary_genre` | text | First genre TMDB lists | TMDB | 1.3% | Drama (19 genres; Drama 1,878, Comedy 1,543, Action 1,110) | |
| `primary_company` | text | First production company TMDB lists | TMDB | 6.5% | Walt Disney Pictures (3,580 companies) | |
| `runtime` | integer (minutes) | Running time | TMDB | 0% | 0 – 999 | Not cleaned: 169 films show 0 (unknown) and 24 show over 300 |
| `original_language` | text | ISO 639-1 language code | TMDB | 0% | en (72 languages; en 5,300, hi 309, fr 300) | |
| `budget` | number (USD, nominal) | Production budget | The Numbers if matched, else TMDB | 0% | $10,000 – $874.4M; median $10.0M | 0 or less = unknown → film excluded; under $10,000 → excluded |
| `worldwide_gross` | number (USD, nominal) | Worldwide box office | The Numbers if matched, else TMDB revenue | 0% | $1 – $3.80B; median $11.8M | 0 or less = unknown → film excluded |
| `domestic_gross` | number (USD, nominal) | US and Canada box office | The Numbers only | 49.1% | $264 – $936.7M | Empty for every TMDB-money film (3,553) and for 181 Numbers films with no domestic figure |
| `real_budget` | number (2024 USD) | `budget` × CPI(2024) ÷ CPI(release year) | Calculated | 0% | $10,000 – $1.14B | Fails the build if CPI has no 2024 value |
| `real_gross` | number (2024 USD) | `worldwide_gross` × CPI(2024) ÷ CPI(release year) | Calculated | 0% | $1 – $4.75B | As `real_budget` |
| `gross_multiple` | number | `worldwide_gross ÷ budget`, 4 decimals | Calculated | 0% | 0.0 – 10,000; median 1.49 | Nominal over nominal, so inflation cancels out |
| `breakeven_flag` | boolean | `gross_multiple ≥ 2.5` | Calculated | 0% | True for 34.6% of films | 2.5× line explained in the README (Metrics) |
| `domestic_share` | number (0–1) | `domestic_gross ÷ worldwide_gross` | Calculated | 49.1% | 0.0003 – 1.0 | Empty when `domestic_gross` is |
| `budget_tier` | text | Band of `real_budget` | Calculated | 0% | Under $10M (3,252), $10–50M (2,640), $50–100M (874), $100–200M (551), $200M+ (284) | Lower bound included: $10M exactly is "$10–50M" |
| `money_source` | text | Where `budget` and the grosses came from | Calculated | 0% | `the_numbers` (4,048) or `tmdb` (3,553) | See the money-source rule above |
| `matched` | boolean | Linked to a film in The Numbers through an `auto` match in `matches.csv` | Calculated | 0% | True for 4,048 films | Today this always equals `money_source == "the_numbers"` |

**Known quirks left in on purpose** (no agreed rule covers them yet):
- `runtime` of 0 means unknown, and a few values over 300 minutes look wrong.
- 80 films have a worldwide gross under $1,000, which gives 35 films a `gross_multiple` above 100.
  Most take their money from TMDB.
- The largest budget, $874.4M, is TMDB's figure for *Batman v Superman: Dawn of Justice: Ultimate
  Edition*: an example of why TMDB money is less trusted.

### How a film gets into the table

| Step | Films left |
|---|---|
| TMDB, all rows | 1,538,765 |
| Released, 2000–2024 | 723,234 |
| … of which matched to The Numbers (`auto` matches) | 4,251 |
| Known budget **and** worldwide gross (either source) | 10,282 |
| Budget at least $10,000 | **7,601** |

## `matches.csv`

5,944 links between The Numbers and TMDB, one per film on each side: no `numbers_key` and no
`tmdb_id` appears twice. Built from `data/raw/the_numbers_movie_budgets_2022.csv` and
`data/raw/TMDB_movie_dataset_v11.csv`. `matches_to_review.csv` holds the `review` rows of the
same table.

| Column | Type | Description |
|---|---|---|
| `numbers_key` | text | Stable id of the film in The Numbers: normalised title + `\|` + release date, e.g. `lion king\|2019-07-19`. Used by `clean.py` and `match_decisions.csv` |
| `num_id` | integer | Row number in the raw Numbers file. Convenience only: changes if the file changes |
| `tmdb_id` | integer | TMDB film id |
| `imdb_id` | text | IMDb id from TMDB (0.2% missing) |
| `title_num`, `title_tmdb` | text | Title on each side |
| `year_num`, `year_tmdb` | integer | Release year on each side |
| `budget_num`, `budget_tmdb` | number (USD) | Budget on each side; TMDB 0 = unknown |
| `domestic_num`, `worldwide_num` | number (USD) | Grosses from The Numbers; empty = unknown |
| `match_type` | text | How the pair was found: `exact` (same normalised title and year), `year_pm1` (same title, years 1 apart), `year_gap` (same title, years 2–3 apart, only for films the other passes left unmatched), `fuzzy` (title similarity ≥ 88/100, or a title The Numbers cut short with "…"), `hand` (forced by a `use` decision) |
| `title_score` | number (0–100) | Title similarity: 100 exact, 99 truncated title, 88–99 fuzzy |
| `year_diff` | integer | Years between the two release dates (0–3) |
| `budget_check` | text | `agree` (within ±50%), `disagree`, or `no_tmdb_budget` |
| `score` | number | Title score − 6 per year apart, +5 if budgets agree, −15 if they disagree, + a small bonus for TMDB vote count. Ranks candidates |
| `runner_up_gap` | number | How far the pick scored ahead of the film's next-best candidate; empty if there was none |
| `band` | text | `auto` (trusted and used by `clean.py`) or `review` (needs a person) |
| `review_reason` | text | Why a match is in `review`: `close second candidate`, `budgets disagree`, `no TMDB budget to confirm`, `other candidates 2-3 years apart`, or `low score` |
| `decided_by` | text | `rules` or `hand` (changed by `match_decisions.csv`) |

**When a match is `auto`:** an exact title and year with no candidate within 5 points; or a looser
match that scores at least 92 with budgets that agree; or a `year_gap` match whose budget agrees and
that is the film's only TMDB candidate 2–3 years away; or a match accepted or forced by hand.

Other outputs of the same run: `unmatched_numbers.csv` (films with no partner),
`unmatched_suggestions.csv` (up to three TMDB candidates for each of the 50 biggest-budget unmatched
films, for a person to confirm), `match_audit.csv` (the 20-match hand-check sample for #13) and
`match_report.md` (the summary below).

### Match quality

| | Films |
|---|---|
| Films in The Numbers with a release date | 6,198 (+143 with no date, skipped) |
| Matched to TMDB | 5,944 (95.9%) |
| Accepted automatically (`auto`) | 5,602: exact 5,151 · ±1 year 346 · fuzzy or truncated 54 · 2–3 years 51 |
| Flagged for review | 342: no TMDB budget 248 · close second candidate 52 · budgets disagree 34 · other candidates 2–3 years apart 8 |
| Unmatched | 254 |
| Decided by hand | 0 |
| Hand-check of automatic matches | _[x] of 20 correct_ |

## `match_decisions.csv`

`data/manual/match_decisions.csv` holds the hand-check decisions. It is committed, and
`match_films.py` applies it on every run, **after** scoring and one-to-one, so the same decisions
survive a rerun.

| Column | Type | Description |
|---|---|---|
| `numbers_title` | text | Title as The Numbers writes it, e.g. `The Lion King` |
| `numbers_release_date` | date (YYYY-MM-DD) | Release date in The Numbers. With the title, it gives the film's `numbers_key` |
| `tmdb_id` | integer | The TMDB film the decision is about |
| `decision` | text | `accept`: a `review` match becomes `auto`. `reject`: the match is removed and the film becomes unmatched. `use`: match the film to this `tmdb_id` instead (whichever film held it loses it) |
| `note` | text | Why, for the next person |

The run stops, naming the line, if a row has an unknown film or `tmdb_id`, a `decision` other than
the three above, a `tmdb_id` or film that appears twice, or an `accept`/`reject` whose `tmdb_id` is
not the film's current match.
