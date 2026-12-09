<p align="center">
  <img src="assets/cover.png" alt="The Economics of Cinema — a data story in three acts" width="420">
</p>

<h1 align="center">The Economics of Cinema</h1>
<p align="center"><em>What makes a film a good investment?</em></p>


### 🎬 Box Office Capital

Every film is a bet placed long before opening night. This project follows the money from greenlight to box office to find out which bets pay off, which ones don't, and whether you can tell the difference in advance.

### Opening Scene

My top five films of 2026 have almost nothing in common as investments:

| Film | The bet | Budget |
|---|---|---|
| **The Odyssey** | The auteur epic | ~$250M |
| **Spider-Man: Brand New Day** | The franchise machine | ~$225M |
| **Project Hail Mary** | The big-budget adaptation | ~$200M |
| **Marty Supreme** | The indie's biggest swing | ~$70M |
| **Obsession** | The micro-budget miracle | ~$750K |

One cost $750K and another cost $250M. Every one of them still had to persuade someone to write a cheque before a single scene was shot. That raised the question behind this project.

### The Business Problem

> **Before a film is greenlit, what do its budget, genre and release timing tell a studio about its chances of earning back what it costs to make?**

- **Studios commit capital before demand exists.** The money is spent long before anyone knows whether the film will find an audience.
- **Returns are extremely skewed.** A few hits pay for many misses, so studios have to manage films as a portfolio.
- **Headline grosses mislead.** Cinemas keep roughly half of ticket sales, so a "record-breaking" film can still be a weak investment.

### The Screenplay: Three Acts

| Act | Question | Approach |
|---|---|---|
| **I. The Pitch** | Does spending more buy success? | Inflation-adjusted budget vs. gross and gross multiple, by budget tier |
| **II. The Gamble** | Which bets are riskiest? | Hit rate, spread of outcomes and flop rate by genre and budget tier; domestic vs. international share over time |
| **III. The Return** | Can you predict a hit before release? | Logistic regression and gradient-boosted trees using **only information available before release** |
| **Epilogue** | Back to the top five | The five films are held out of training and scored as if they were still pitches |

### Prologue: Follow the Money

The analysis is framed with a film **value chain** (development → production → post-production → distribution and marketing → exhibition → windows and library) and a **MECE profit tree**.

The data covers the two largest branches: **production budget** and **theatrical gross**. So the project tests the first and riskiest question for any film bet: *does the box office alone earn back what the film cost to make?* Pre-sales, tax rebates, streaming and library income are treated as upside and discussed but not modelled.

**Industry context:** Paramount Skydance's acquisition of Warner Bros. Discovery, completed in October 2026, concentrates the studio market further. The data is used to test two of its likely effects:

1. Does releasing more films lower the average gross per film?
2. Has the share of franchise films risen over time?

Both are answered in [notebook 02](notebooks/02_act_ii_the_gamble.ipynb) (findings 4 and 5 below) as patterns in past films, not forecasts for the merged studio.

### Key Findings

> *Each finding is a one-line headline, the numbers behind it, and the notebook section where it is worked out. Budgets and grosses are in 2024 dollars; a hit is a worldwide gross of at least 2.5 times the budget.*

1. **Act I. Spending more buys dollars and safety, not efficiency.** \$200M+ films flop (gross below budget) 10% of the time against 40% under \$10M, but budget barely predicts the gross multiple (Spearman 0.06). [Notebook 01, section 4](notebooks/01_act_i_the_pitch.ipynb)
2. **Act II. The riskiest bets are cheap ones, and the most-made genre is among the worst.** \$200M+ Action is the safest bet (3.0x median, 7% flops), while \$10–50M Drama, the second most crowded cell (732 films), flops 51% of the time. [Notebook 02, section 4](notebooks/02_act_ii_the_gamble.ipynb)

<p align="center">
  <img src="assets/act1_multiple_spread_by_tier.png" alt="Gross multiple by budget tier: the median rises from 1.3x to 2.8x and the spread narrows as budgets grow" width="49%">
  <img src="assets/act2_best_bets_and_gambles.png" alt="Genre and budget cells by median multiple and spread: $200M+ Action is the safest bet; micro-budget Horror is a gamble with a long tail of big wins" width="49%">
</p>

3. **Act II. The box office moved abroad.** The US and Canada's share of a typical film's gross fell from about 60% in 2000–04 to 43% in 2011–15 (about 50% since 2018). A \$200M+ film typically earns only 37% at home, and big films that earn more abroad hit about twice as often. [Notebook 02, section 8](notebooks/02_act_ii_the_gamble.ipynb)
4. **Industry context. More films per studio is not more money per film.** Gross per film peaks at 4–6 releases a year per label (\$122M, 2.2x median); the 30 studio-years with 7 or more films earned less (\$109M, 1.8x). [Notebook 02, section 9](notebooks/02_act_ii_the_gamble.ipynb)
5. **Industry context. Franchise films nearly doubled their share, and hit about twice as often.** They went from about 1 release in 9 (2000–04) to 1 in 5 (2019–23), and hit more often than original films at every budget (57% against 31% overall). Part of that is survivorship: a sequel only exists because an earlier film worked. [Notebook 02, section 9](notebooks/02_act_ii_the_gamble.ipynb)

<p align="center">
  <img src="assets/act2_domestic_share_by_year.png" alt="Domestic share of worldwide gross by release year: the median falls from about 60% to 43%, then recovers to about 50%" width="49%">
  <img src="assets/act2_franchise_share_by_year.png" alt="Franchise films as a share of each year's films: from 9% in 2000 to about 20% in 2021-23" width="49%">
</p>
<p align="center">
  <img src="assets/act2_slate_size.png" alt="Median gross and multiple per film by the studio's films that year: highest at 4-6 films, lower at 7 or more" width="49%">
  <img src="assets/act2_franchise_vs_original.png" alt="Hit rate by budget tier: franchise films hit 51-68% of the time, original films 28-38%" width="49%">
</p>

6. **Act III. Success is only a little predictable before release.** With only what a greenlight committee knows, a model ranks a hit above a flop about two times in three (ROC AUC 0.66 on 2018–19 and 2022–24 films). Gradient boosting does no better than a logistic regression, and both lean on the same facts: franchise, studio, budget and runtime. [Notebook 03, sections 8–10](notebooks/03_act_iii_the_return.ipynb)
7. **Epilogue. The model called all five films hits, and all five were; *Obsession* beat it by the most.** Scored as pitches, the model believed most in the franchise film (*Spider-Man: Brand New Day*, 71%) and nearly called *Project Hail Mary* a miss (36%). *Obsession*, rated 43%, earned about 700 times its \$750K budget. [Notebook 04, section 3](notebooks/04_epilogue_top_five.ipynb)

<p align="center">
  <img src="assets/act3_feature_importance.png" alt="Fall in test ROC AUC when each feature is shuffled: budget, franchise, studio type and runtime matter most for both models; release month, language and missing runtime matter little" width="49%">
  <img src="assets/epilogue_top_five.png" alt="The top five films' predicted chance of a hit against the multiple each earned: all five were called hits and were hits; Obsession, rated 43%, earned 699x its budget" width="49%">
</p>

**Dashboard:** _[link]_

### Data

| Source | What it provides | Licence and notes |
|---|---|---|
| [Full TMDB Movies Dataset](https://www.kaggle.com/datasets/asaniczka/tmdb-movies-dataset-2023-930k-movies) (Kaggle, updated daily) | Budget, revenue, genre, release date, runtime and production companies for about 1M films | Crowdsourced, so most rows have no financial figures. Filtered to released films with valid values. |
| [The Numbers via `classdata`](https://heike.github.io/classdata/reference/budget.html) | Budget, domestic gross and worldwide gross for 6,341 films (snapshot from Nov 2022) | CC BY 4.0, Heike Hofmann. Underlying data from the-numbers.com |
| US CPI (BLS / FRED) | Inflation index | Used to restate all money values in 2024 dollars |

**Data rules**
- A budget or revenue of `0` or less means the figure is unknown, not zero, so those rows are excluded.
- Budgets under $10K are excluded, because they are usually values entered in millions by mistake.
- The Numbers is used as the source of truth for money, and TMDB for film attributes.
- Films are joined on cleaned title plus release year, and a sample of matches is checked by hand.

**Getting the data**

Raw data is **not** committed because of file size and licensing. Each file goes in `economics-of-cinema/data/raw/` under exactly this name:

| File | Source |
|---|---|
| `TMDB_movie_dataset_v11.csv` | Kaggle: Full TMDB Movies Dataset (link above) |
| `the_numbers_movie_budgets_2022.csv` | `budget` table from the `classdata` package, saved as CSV |
| `CPIAUCSL.csv` | [FRED: CPIAUCSL](https://fred.stlouisfed.org/series/CPIAUCSL), monthly |

1. **TMDB (manual):** sign in to Kaggle, click **Download** on the dataset page, unzip, and move `TMDB_movie_dataset_v11.csv` into `data/raw/`.
2. **The Numbers and CPI (script):** run `pip install pyreadr`, then `python -m src.download_data`. The script skips TMDB when the file is already there.
3. If FRED refuses the download, open the [CPIAUCSL page](https://fred.stlouisfed.org/series/CPIAUCSL), click *Download → CSV*, and save it as `data/raw/CPIAUCSL.csv`.

The script can also fetch TMDB through the Kaggle API if `pip install kaggle` and Kaggle API credentials are set up. Credentials are git-ignored and must never be committed. The Kaggle dataset is updated daily, so the download date is recorded here: _[fill in date]_.

### Metrics

| Metric | Definition |
|---|---|
| Gross multiple | Worldwide gross ÷ production budget |
| Breakeven flag | Multiple ≥ 2.5 (sensitivity tested at 2.0 and 3.0) |
| Real budget | Budget in 2024 dollars |
| Domestic share | Domestic gross ÷ worldwide gross (films with money from The Numbers only; 100% shares mean the international gross was not reported and are left out) |
| Slate size | Films a studio (first production company) released in a year, counted in `films_clean.csv` |
| Franchise film | Continues an earlier film: sequel, prequel, spin-off, reboot or remake. The first film of a series, and first adaptations of a book, comic, game or TV show, count as original |

*These are proxies for performance, not studio profit. Marketing costs, distribution fees and revenue-share deals are not public.*

### Tools

- **Python** (pandas, NumPy, scikit-learn, matplotlib): cleaning, analysis and modelling
- **SQL**: analysis queries
- **VS Code** with the Python and Jupyter extensions: development environment
- **Power BI**: dashboard
- **Git and GitHub**: version control
- **Canva**: cover and LinkedIn carousel design

### Repository Structure

```
box-office-capital/
├── .github/                     # CI workflows, Dependabot, issue and PR templates
└── economics-of-cinema/
    ├── README.md
    ├── requirements.txt
    ├── pytest.ini
    ├── assets/                  # cover image and exported charts used in this README
    ├── data/
    │   ├── raw/                 # downloaded data (git-ignored)
    │   ├── manual/              # hand-entered data: match and franchise decisions, the top five films
    │   └── processed/           # films_clean.csv, franchise_flags.csv, act2_*, act3_* and act4_*.csv summaries for the dashboard
    ├── docs/
    │   └── data_dictionary.md   # every output file and column, and the data rules
    ├── notebooks/
    │   ├── 01_act_i_the_pitch.ipynb
    │   ├── 02_act_ii_the_gamble.ipynb
    │   ├── 03_act_iii_the_return.ipynb
    │   └── 04_epilogue_top_five.ipynb
    ├── scripts/
    │   └── validate_processed.py  # checks films_clean.csv against the data rules
    ├── sql/                     # analysis queries, one per question (run in the notebooks via sqlite3)
    │   ├── 01_budget_tier_summary.sql
    │   ├── 02_genre_popularity.sql
    │   ├── 03_genre_tier_risk.sql
    │   ├── 04_domestic_share.sql
    │   ├── 05_slate_size.sql
    │   └── 06_franchise_share.sql
    ├── src/
    │   ├── download_data.py     # fetches the raw data
    │   ├── match_films.py       # links The Numbers to TMDB → matches.csv
    │   ├── clean.py             # raw files → films_clean.csv
    │   ├── franchise.py         # flags franchise films → franchise_flags.csv
    │   ├── analysis.py          # the summaries behind Acts I and II
    │   ├── features.py          # the pre-release modelling table for Act III
    │   ├── models.py            # Act III models: logistic regression, gradient boosting, comparison
    │   ├── epilogue.py          # scores the top five films as pitches
    │   ├── notebook.py          # shared notebook helpers: display settings, dashboard exports
    │   └── charts.py            # the notebooks' charts, in one house style
    └── tests/                   # pytest unit tests
```

Still to come: `dashboard/` (Power BI file and screenshots).

### How to Run

1. Clone the repository and set up the environment (Git Bash or PowerShell):

```bash
git clone https://github.com/chiomaolebuike/box-office-capital.git
cd box-office-capital/economics-of-cinema
python -m venv .venv
.venv\Scripts\activate          # Git Bash: source .venv/Scripts/activate · macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

2. Get the data and build the clean table. Every command runs from inside `economics-of-cinema/`:

```bash
pip install pyreadr
python -m src.download_data      # fetches The Numbers and CPI; TMDB is downloaded by hand (see Data)
python -m src.clean              # writes data/processed/films_clean.csv
python scripts/validate_processed.py data/processed/films_clean.csv
python -m src.franchise          # writes data/processed/franchise_flags.csv (Act II, section 9)
```

`src.clean` prints a row count after each step (loaded, released in window, joined, after each data rule), the match rate to The Numbers and the run time.

3. Run the checks that GitHub Actions runs on every pull request:

```bash
ruff check .
pytest
```

4. Open the folder in **VS Code**, install the **Python** and **Jupyter** extensions, choose the `.venv` interpreter as the kernel, and run the notebooks in `notebooks/` in order, from `01` to `04`.

### Limitations

- Gross ÷ budget is not profit: marketing (P&A), fees and deal terms are not observed.
- Films with a reported budget lean towards bigger studio releases, so smaller films are under-represented (survivorship bias).
- There is no country-level box office data, so macroeconomic effects are out of scope.
- Figures for 2026 films will keep changing until their release runs end.
- Models predict better on films whose money comes from The Numbers (ROC AUC 0.70) than from TMDB (0.63), so some of what looks unpredictable may be noise in the money figures.

### Credits

**Written and directed by Chioma Olebuike**, final-year BSc Computer Science and Business Computing student, University of Cape Town.

[LinkedIn](#) · [Portfolio](#)

This product uses the TMDB API but is not endorsed or certified by TMDB. Budget data is from *classdata* by Heike Hofmann (CC BY 4.0), sourced from the-numbers.com. Film titles are referenced for analysis only. Charts are original. Cover photo: _[credit the photographer or source]_.
