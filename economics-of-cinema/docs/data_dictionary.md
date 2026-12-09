# Data dictionary

The tables this project builds, column by column, and the rules that shape them.

| File | Built by | One row per |
|---|---|---|
| [`data/processed/films_clean.csv`](#films_cleancsv) | `python -m src.clean` | film: the analysis table |
| [`data/processed/matches.csv`](#matchescsv) | `python src/match_films.py` | link between a film in The Numbers and a film in TMDB |
| [`data/manual/match_decisions.csv`](#match_decisionscsv) | a person, by hand | hand-check decision applied to the matches |
| [`data/processed/franchise_flags.csv`](#franchise_flagscsv) | `python -m src.franchise` | film in `films_clean.csv`: franchise or original |
| [`data/manual/franchise_decisions.csv`](#franchise_decisionscsv) | a person, by hand | correction to the franchise rules |
| [`data/processed/franchise_audit.csv`](#franchise_auditcsv) | `python -m src.franchise` (first run) | film sampled for a hand check of the flags |
| [`data/processed/act1_*.csv`](#act-i-summary-tables-act1_csv) | notebook 01 | budget tier in an Act I summary, for the dashboard |
| [`data/processed/act2_*.csv`](#act-ii-summary-tables-act2_csv) | notebook 02 | group in an Act II summary, for the dashboard |
| [`data/processed/act3_*.csv`](#act-iii-model-tables-act3_csv) | notebook 03 | model score or weight, for the dashboard |
| [`data/manual/top_five.csv`](#top_fivecsv) | a person, by hand | one of the Epilogue's five films: pitch facts and result, with sources |
| [`data/processed/act4_top_five_scores.csv`](#act4_top_five_scorescsv) | notebook 04 | one of the five films, scored as a pitch, for the dashboard |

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

## `franchise_flags.csv`

7,601 rows, one per film in `films_clean.csv`, in the same order. Join on `tmdb_id`.
`films_clean.csv` has no franchise column and the raw TMDB file has no collection column, so
`src/franchise.py` builds this from the raw TMDB file (`title`, `release_date`, `vote_count`,
`keywords`) and the hand decisions below. Run it after `src.clean`.

| Column | Type | Description |
|---|---|---|
| `tmdb_id` | integer | TMDB film id, as in `films_clean.csv` |
| `is_franchise` | boolean | True if the film continues an earlier film: a sequel, prequel, spin-off, reboot or remake. True for 989 films (13.0%) |
| `reason` | text | What decided it: `keyword: <keyword>`, `title_number`, `earlier_film: <title> (<year>)`, `hand: <note>` or `none` |

**The rules, in the order they are tried** (the first that fires is the `reason`):

| Rule | Fires when | Films |
|---|---|---|
| `keyword` | A TMDB keyword is `sequel`, `prequel`, `spin off`, `reboot`, a form of `remake`, or a named shared film universe (`marvel cinematic universe (mcu)`, `dc extended universe (dceu)`, `the conjuring universe`, ...). Not `franchise` (it tags films about business franchises) or `crossover` | 531 |
| `title_number` | The title ends in 2–9 or II–VIII, or has "Part", "Chapter" or "Vol." with a number. "Saw 3D" and "Apollo 13" do not count | 147 |
| `earlier_film` | The title before a colon, dash or number (ignoring a leading "The") is the exact title of a TMDB film with 50+ votes released at least 90 days earlier | 121 |
| `hand` | A line in `franchise_decisions.csv`, applied last, in either direction | 269 (190 franchise, 79 original) |

**What counts as original:** the first film of a series (*Iron Man*, *The Conjuring*), a first
film adapted from a book, comic, game, TV series or stage musical (*Twilight*, *Veronica Mars*),
and a new adaptation of a classic story that is not presented as a remake of an earlier film
(*Little Women*, 2019).

**Known errors:** every film the rules flag, and every unflagged film with a budget of
\$40M or more, was checked by hand. Cheaper sequels with a new title and no keyword can still be
missed, and keyword coverage falls in recent years (88% of films in 2000–04, 77% in 2019–24), so
the franchise share is, if anything, too low.

## `franchise_decisions.csv`

`data/manual/franchise_decisions.csv`: 269 hand corrections, committed, applied by
`src/franchise.py` on every run after the rules.

| Column | Type | Description |
|---|---|---|
| `tmdb_id` | integer | The film, as in `films_clean.csv` |
| `title` | text | Its title, for the reader; not used to match |
| `decision` | text | `franchise` or `original` (case and spaces ignored) |
| `note` | text | Why, e.g. `James Bond sequel`, `standalone; the 9 is part of the name`. Written into `reason` as `hand: <note>` |

The run stops, naming the line, if a `decision` is not one of the two above, a `tmdb_id` is not
in `films_clean.csv`, or a `tmdb_id` appears twice.

## `franchise_audit.csv`

30 films sampled (fixed seed) to check the franchise flags by hand: 8 for each rule (`keyword`,
`title_number`, `earlier_film`) and 6 films with a budget of \$100M or more that no rule flagged,
where a miss matters most. Written on the first run only, so the checks are not overwritten;
`python -m src.franchise --new-audit` draws it again.

| Column | Type | Description |
|---|---|---|
| `tmdb_id`, `title`, `release_year` | | The film |
| `budget` | number (USD, nominal) | As in `films_clean.csv` |
| `rule` | text | Which rule fired: `keyword`, `title_number`, `earlier_film` or `none` |
| `reason`, `is_franchise` | | The final flag, as in `franchise_flags.csv` (after hand corrections) |
| `verdict` | text | Empty: filled in by the person checking (`correct` / `wrong`) |
| `note` | text | Empty: why, if wrong |

## Act I summary tables (`act1_*.csv`)

Written by notebook 01 (section 5) for the Power BI dashboard, rounded to 4 decimals. All 7,601
films. Rates are 0–1; money is 2024 US dollars; the multiple is worldwide gross ÷ budget.

| File | Rows | Columns |
|---|---|---|
| `act1_tier_summary.csv` | 5 budget tiers | `budget_tier`, `films`, `hit_rate` (multiple ≥ 2.5), `flop_rate` (multiple < 1), `median_real_budget`, `median_real_gross`, `p10`, `p25`, `median`, `p75`, `p90` of the multiple, `spread` (p75 ÷ p25) |
| `act1_hit_rate_sensitivity.csv` | 6 (5 tiers + `All films`) | `budget_tier`, then the hit rate at three hit lines: `hit_2.0x`, `hit_2.5x`, `hit_3.0x` |

## Act II summary tables (`act2_*.csv`)

Written by notebook 02 for the Power BI dashboard: the tables behind its charts, rounded to
4 decimals. Rates and shares are 0–1; money is 2024 US dollars. All are medians and percentiles
except `mean_share`, which is there for the SQL check.

**Genre and budget** (sections 3–4). All 7,601 films; genres under 100 films grouped as `Other`.

| File | Rows | Columns |
|---|---|---|
| `act2_genre_popularity.csv` | 14 genres | `genre`, `films`, `hit_rate`, `flop_rate`, `median_multiple`, `popularity_rank` (1 = most films), `returns_rank` (1 = highest median multiple), `rank_gap` |
| `act2_genre_tier_grid.csv` | 70 (14 genres × 5 tiers) | `genre`, `budget_tier`, `films`, `hit_rate`, `flop_rate`, `p10`–`p90` of the multiple, `spread`, `enough` (at least 30 films: cells without enough are empty and too thin to read) |

**Domestic share** (section 8). Films with money from The Numbers, 2000–2022, with a domestic
share below 99.9% (3,512 films; 355 whose international gross was not reported are left out).

| File | Rows | Columns |
|---|---|---|
| `act2_domestic_share_by_year.csv` | 23 (2000–2022) | `release_year`, `films`, `mean_share`, `p25`, `median`, `p75` of `domestic_share` |
| `act2_domestic_share_by_tier.csv` | 5 budget tiers | `budget_tier`, then as above |
| `act2_domestic_share_by_genre.csv` | 9 genres | `genre` (genres under 100 films grouped as `Other`), then as above |
| `act2_domestic_share_split.csv` | 12 | `budget_tier` (5 tiers + `All tiers`), `side` (`More domestic` / `More international`: above or below the median share), `films`, `hit_rate`, `flop_rate`, `median_multiple` |

**Industry context** (section 9). All 7,601 films unless stated.

| File | Rows | Columns |
|---|---|---|
| `act2_slate_size.csv` | 4 slate bands | `slate_band` (films the studio released that year: `1`, `2-3`, `4-6`, `7+`), `studio_years`, `studios`, `median_real_budget`, `median_real_gross`, `films`, `hit_rate`, `flop_rate`, `median_multiple`, `spread` (p75 ÷ p25 of the multiple), `enough` (at least 30 studio-years). Films with no `primary_company` (496) are left out |
| `act2_franchise_share.csv` | 25 (2000–2024) | `release_year`, `films`, `franchise_films`, `share`. 2024 has only 65 films |
| `act2_franchise_vs_original.csv` | 12 | `budget_tier` (5 tiers + `All tiers`), `kind` (`Franchise` / `Original`), `films`, `hit_rate`, `flop_rate`, `median_multiple`, `p25`, `p75`, `spread` |

## Act III model tables (`act3_*.csv`)

Written by notebook 03 for the Power BI dashboard, rounded to 4 decimals. The models are fit on
2000–2017 and scored on the test years (2018–2019, 2022–2024) and, separately, the COVID years
(2020–2021); see `src/features.py` (`time_split`) and `src/models.py`.

| File | Rows | Columns |
|---|---|---|
| `act3_baseline_metrics.csv` | 6 | `set` (`train` / `test` / `covid`), `rule` (`training hit rate` or `0.5`: the cut-off above which a film is called a hit), `films`, `hit_rate` (real share of hits, 0–1), `roc_auc`, `threshold`, `called_hits`, `precision`, `recall`, `accuracy` |
| `act3_baseline_coefficients.csv` | 38 | `feature`, `value` (the category, `yes` for a flag, or the step for budget and runtime), `compared_with` (the reference value: Drama, September (9), Independent, `en`; `no` for a flag), `coefficient` (log odds), `odds_ratio` (exp of the coefficient). Budget is per tenfold rise in real budget, runtime per 10 minutes. Sorted by size of effect |
| `act3_model_comparison.csv` | 15 | `set` (`train`, `test`, `covid`, and the test films split by money source: `test, money from The Numbers`, `test, money from TMDB`), `model` (`Always flop`, `Logistic regression`, `Gradient boosting`), then as in `act3_baseline_metrics.csv`. Every model calls a hit above the training hit rate |
| `act3_feature_importance.csv` | 16 | `model`, `feature`, `auc_drop` (mean fall in test-year ROC AUC when the feature is shuffled, over 20 shuffles), `sd` (its standard deviation). Largest first within each model |

## `top_five.csv`

The Epilogue's five films, entered by hand: they came out from December 2025 on, after
`films_clean` ends, so they are in no data file. Read by `src/epilogue.py`, which prepares them
with the same rules as the training films (`studio_type`, `language_group`, `clean_runtime`, CPI).

| Column | Type | Meaning |
|---|---|---|
| `title` | text | Film title; the five match `TOP_FIVE` in `src/features.py` |
| `tmdb_id` | integer | TMDB id |
| `release_date` | date | US wide release date (from TMDB's release dates page) |
| `genre` | text | TMDB's first genre |
| `runtime` | integer | Minutes, from TMDB |
| `original_language` | text | ISO code |
| `primary_company` | text | First production company (not the distributor), from The Numbers or IMDb, since TMDB's page does not list them |
| `is_franchise` | true/false | Continues or remakes an earlier film (Act II's rule); `franchise_note` says why |
| `budget` | number | Production budget, US dollars of its year, from TMDB |
| `worldwide_gross` | number | Worldwide box office, US dollars, from TMDB, as of `checked` |
| `checked` | date | When the figures were read |
| `source` | text | TMDB page for the figures |
| `note` | text | Other sources' figures where they differ, and where the production company came from |

## `act4_top_five_scores.csv`

Written by notebook 04. One row per film, rounded to 4 decimals.

| Column | Meaning |
|---|---|
| `title`, `budget`, `worldwide_gross` | As in `top_five.csv` |
| `chance_logistic` | Predicted chance of a hit (0–1) from the logistic regression, refit on all non-COVID years 2000–2024 |
| `chance_boosting` | The same from gradient boosting, a second opinion |
| `called_hit` | `chance_logistic` above the hit rate of the films the model learned from (0.355) |
| `actual_multiple` | `worldwide_gross` ÷ `budget` |
| `actual_hit` | `actual_multiple` ≥ 2.5 |
| `why` | The three features that moved the logistic regression's odds most, as multipliers against a typical film |
| `release_date`, `checked` | As in `top_five.csv` |

