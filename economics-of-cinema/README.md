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

### Key Findings

> *Each finding is a one-line headline with the number that backs it up. Acts III and the epilogue are still to come.*

1. **Act I:** Spending more buys dollars and safety, not efficiency: \$200M+ films flop 10% of the time against 40% under \$10M, but budget barely predicts the gross multiple (Spearman 0.06). [Notebook 01](notebooks/01_act_i_the_pitch.ipynb)
2. **Act II:** The riskiest bets are cheap ones, and the most-made genre is among the worst: \$200M+ Action is the safest bet (3.0x median, 7% flops), while \$10–50M Drama, the most crowded cell, flops 51% of the time. [Notebook 02](notebooks/02_act_ii_the_gamble.ipynb)

<p align="center">
  <img src="assets/act1_multiple_spread_by_tier.png" alt="Gross multiple by budget tier: the median rises from 1.3x to 2.8x and the spread narrows as budgets grow" width="49%">
  <img src="assets/act2_best_bets_and_gambles.png" alt="Genre and budget cells by median multiple and spread: $200M+ Action is the safest bet, micro-budget Horror the biggest gamble" width="49%">
</p>

3. **Act III:** _[model performance + what it means]_
4. **Epilogue:** _[which of the top five the model believed in, and which beat it]_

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
| Domestic share | Domestic gross ÷ worldwide gross |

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
    │   └── processed/           # films_clean.csv: cleaned, joined, inflation-adjusted
    ├── docs/
    │   └── data_dictionary.md   # every column in films_clean.csv and the data rules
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
    │   └── 03_genre_tier_risk.sql
    ├── src/
    │   ├── download_data.py     # fetches the raw data
    │   ├── clean.py             # raw files → films_clean.csv
    │   ├── analysis.py          # tier, genre and genre × tier summaries for Acts I and II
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

### Credits

**Written and directed by Chioma Olebuike**, final-year BSc Computer Science and Business Computing student, University of Cape Town.

[LinkedIn](#) · [Portfolio](#)

This product uses the TMDB API but is not endorsed or certified by TMDB. Budget data is from *classdata* by Heike Hofmann (CC BY 4.0), sourced from the-numbers.com. Film titles are referenced for analysis only. Charts are original. Cover photo: _[credit the photographer or source]_.
