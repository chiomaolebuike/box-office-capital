<h1>The Economics of Cinema</h1>
<p><em>What makes a film a good investment?</em></p>
 
Every film is a bet placed long before opening night. This project follows the money from greenlight to box office to find out which bets pay off, which ones don't, and whether you can tell the difference in advance.
 
📽️ **[Project deck (PDF)](economics-of-cinema/docs/economics-of-cinema-deck.pdf)**
 
### Opening Scene
 
Five films I loved this year have almost nothing in common as investments:
 
| Film | The bet | Production budget |
|---|---|---|
| **The Odyssey** | The auteur epic | ~$250M |
| **Spider-Man: Brand New Day** | The franchise machine | ~$225M |
| **Project Hail Mary** | The big-budget adaptation | ~$200M* |
| **Marty Supreme** | The indie's biggest swing | ~$70M |
| **Obsession** | The micro-budget miracle | ~$750K |
 
<sub>Reported budgets. *Project Hail Mary is $200M after tax credits ($248M before). Marty Supreme opened in December 2025; the other four are 2026 releases.</sub>
 
One cost $750K and another cost $250M. Every one of them still had to persuade someone to write a cheque before a single scene was shot. That raised the question behind this project.
 
### The Business Problem
 
> **Before a film is greenlit, what do its budget, genre and release timing tell a studio about its chances of earning back what it costs to make?**
 
- **Studios commit capital before demand exists.** The money is spent long before anyone knows whether the film will find an audience.
- **Returns are extremely skewed.** A few hits pay for many misses, so studios have to manage films as a portfolio.
- **Headline grosses mislead.** Cinemas keep roughly half of ticket sales, so a "record-breaking" film can still be a weak investment.
 
### The Screenplay: Three Acts
 
| Act | Question | Approach |
|---|---|---|
| **I. The Pitch** | Does spending more buy success? | Real (inflation-adjusted) budget vs. gross and gross multiple, by budget tier |
| **II. The Gamble** | Which bets are riskiest? | Hit, break-even and flop rates by genre, budget tier and story source (original, sequel, adaptation); domestic vs. international share over time |
| **III. The Return** | Can you predict a hit before release? | Logistic regression and gradient-boosted trees using **only information available at greenlight**, tested on later years than they were trained on |
| **Epilogue** | Back to the top five | The five films are held out and scored as if they were still pitches |
 
### Prologue: Follow the Money
 
The analysis is framed with a film **value chain** (development → production → post-production → distribution and marketing → exhibition → windows and library) and a **MECE profit tree**.
 
The data covers the two largest branches: **production budget** and **theatrical gross**. So the project tests the first and riskiest question for any film bet: *does the box office alone earn back what the film cost to make?* Pre-sales, tax rebates, streaming and library income are treated as upside and discussed but not modelled.
 
**Industry context:** Paramount completed its acquisition of Warner Bros. Discovery on 6 October 2026, and the combined company now trades as **Skydance**, concentrating the studio market further. The merger is too recent for its effects to show in the data, so the project asks what history says about two questions it raises:
 
1. Does releasing more films lower the average gross per film?
2. Has the share of franchise films risen over time?
 
### Key Findings
 
> *Results coming soon. Each finding will be written as a one-line headline with the number that backs it up.*
 
1. **Act I:** _[finding]_
2. **Act II:** _[finding]_
3. **Act III:** _[model performance + what it means]_
4. **Epilogue:** _[which of the top five the model believed in, and which beat it]_
 
**Dashboard:** _[link]_

### Data
 
| Source | What it provides | Licence and notes |
|---|---|---|
| [Full TMDB Movies Dataset](https://www.kaggle.com/datasets/asaniczka/tmdb-movies-dataset-2023-930k-movies) (Kaggle, updated daily) | Genre, release date, runtime, production companies and keywords for about 1M films | ODC Attribution License. Crowdsourced: most rows have no financial figures and its budgets are unreliable, so it is used for film attributes, and for money only where The Numbers has none (2023–24 releases). |
| [The Numbers via `classdata`](https://heike.github.io/classdata/reference/budget.html) | Budget, domestic gross and worldwide gross for 6,341 films (snapshot from Nov 2022) | CC BY 4.0, Heike Hofmann. Underlying data from the-numbers.com. The source of truth for money. |
| [US CPI (FRED: CPIAUCSL)](https://fred.stlouisfed.org/series/CPIAUCSL) | Monthly inflation index, averaged by year | Used to restate all money values in **2024 dollars** |
 
**Study window:** films released **2000–2024**. The Numbers snapshot ends in November 2022, so money figures for 2023–24 releases come from TMDB; the `money_source` column marks which source each film's figures came from, and analyses can be rerun on The Numbers alone.
 
**Data rules**
- A budget or revenue of `0` or less means the figure is unknown, not zero, so those rows are excluded.
- Budgets under $10K are excluded, because they are usually values entered in millions by mistake.
- The Numbers is the source of truth for money, and TMDB for film attributes.
- Films are matched across the two sources by `src/match_films.py` (see below), and the matches are checked by hand.
 
**How films are matched**
 
The Numbers has no film IDs, so each of its films is linked to TMDB by title and release year:
 
1. **Clean the titles** on both sides: case, accents, `&` → `and`, a leading "The", `II` → `2`, curly apostrophes, and titles The Numbers cuts short with "…".
2. **Find candidates** in four passes: exact title and year → same title, release years one apart (festival premiere vs. wide release) → shortened title → near-identical title (similarity 88+/100).
3. **Score each candidate** on title similarity, year gap and whether its budget agrees with The Numbers, then keep it **one-to-one**, so remakes such as *The Lion King* (1994 and 2019) stay separate.
4. **Sort into bands:** `auto` (exact title and year with no close rival, or a looser match whose budget agrees) or `review`, with the reason.
 
| Match quality | Films |
|---|---|
| Films in The Numbers with a release date | 6,198 (+143 unreleased, skipped) |
| Matched to TMDB | 5,824 (94.0%) |
| Accepted automatically | 5,547 |
| Flagged for review | 277 |
| Unmatched | 374 |
| Hand-check of automatic matches | _[x]_ of _[n]_ correct |
 
**Getting the data**
 
Raw data is **not** committed because of file size and licensing. Each file goes in `economics-of-cinema/data/raw/` under exactly this name:
 
| File | Source |
|---|---|
| `TMDB_movie_dataset_v11.csv` | Kaggle: Full TMDB Movies Dataset (link above) |
| `the_numbers_movie_budgets_2022.csv` | `budget` table from the `classdata` package, saved as CSV |
| `CPIAUCSL.csv` | [FRED: CPIAUCSL](https://fred.stlouisfed.org/series/CPIAUCSL), monthly |
 
1. **TMDB (manual):** sign in to Kaggle, click **Download** on the dataset page, unzip, and move `TMDB_movie_dataset_v11.csv` into `data/raw/`.
2. **The Numbers and CPI (script):** run `python -m src.download_data`. The script skips TMDB when the file is already there.
3. If FRED refuses the download, open the [CPIAUCSL page](https://fred.stlouisfed.org/series/CPIAUCSL), click *Download → CSV*, and save it as `data/raw/CPIAUCSL.csv`.
 
The script can also fetch TMDB through the Kaggle API if `pip install kaggle` and Kaggle API credentials are set up. Credentials are git-ignored and must never be committed. The Kaggle dataset is updated daily, so the download date is recorded here: _[fill in date]_.
 
### Metrics
 
| Metric | Definition |
|---|---|
| Gross multiple | Worldwide gross ÷ production budget |
| Outcome | **Hit** ≥ 2.5× · **Break-even risk** 1.0–2.5× · **Flop** < 1.0× (the 2.5× line is also tested at 2.0× and 3.0×) |
| Real budget, real gross | Money in 2024 dollars, using the annual average US CPI |
| Domestic share | Domestic gross ÷ worldwide gross |
| Story source | Original, sequel, remake, book, comic or true story, from TMDB keywords |
 
*These are proxies for performance, not studio profit. Marketing costs, distribution fees and revenue-share deals are not public.*
 
Why 2.5×? Cinemas keep roughly half of the gross, and marketing adds a large share of the production budget on top, so a film needs to gross about two and a half times its budget to earn it back.
 
**Act III: predicting without hindsight**
 
| Used (known at greenlight) | Excluded (leaks the answer) |
|---|---|
| Real budget and budget tier | TMDB popularity, vote average and vote count |
| Genre, runtime, release month and season | Anything derived from revenue |
| Story source | Opening weekend and theatre counts |
| Director's and studio's track record, from earlier films only | Awards and reviews |
 
The model is trained on earlier years and tested on later ones, never on a random split, and 2020–21 are excluded because COVID closed cinemas.
 
### Tools
 
- **Python** (pandas, NumPy, scikit-learn, matplotlib, RapidFuzz): cleaning, matching, analysis and modelling
- **SQL**: analysis queries
- **VS Code** with the Python and Jupyter extensions: development environment
- **Power BI**: dashboard
- **Git, GitHub, GitHub Actions and GitHub Projects**: version control, CI and planning
- **Canva**: cover
 
### Repository Structure
 
```
box-office-capital/
├── .github/                       # CI workflows, Dependabot, issue and PR templates
└── economics-of-cinema/
    ├── README.md
    ├── requirements.txt
    ├── pytest.ini
    ├── assets/                    # cover image and exported charts used in this README
    ├── data/
    │   ├── raw/                   # downloaded data (git-ignored)
    │   └── processed/
    │       ├── matches.csv            # The Numbers ↔ TMDB links, with scores and bands
    │       ├── matches_to_review.csv  # borderline matches and why
    │       ├── unmatched_numbers.csv  # films with no TMDB partner
    │       ├── match_report.md        # match-rate summary
    │       └── films_clean.csv        # cleaned, joined, inflation-adjusted
    ├── docs/
    │   ├── data_dictionary.md     # every column in films_clean.csv and the data rules
    │   └── economics-of-cinema-deck.pdf
    ├── notebooks/
    │   ├── 00_data_cleaning.ipynb
    │   ├── 01_act_i_the_pitch.ipynb
    │   ├── 02_act_ii_the_gamble.ipynb
    │   ├── 03_act_iii_the_return.ipynb
    │   └── 04_epilogue_top_five.ipynb
    ├── scripts/
    │   └── validate_processed.py  # checks films_clean.csv against the data rules
    ├── src/
    │   ├── download_data.py       # fetches the raw data
    │   ├── match_films.py         # links The Numbers to TMDB
    │   └── clean.py               # raw files + matches → films_clean.csv
    └── tests/                     # pytest unit tests
```
 
Still to come: `data/manual/match_decisions.csv` (hand-check decisions applied on every run), `sql/` (analysis queries) and `dashboard/` (Power BI file and screenshots).
 
### How to Run
 
1. Clone the repository and set up the environment (Git Bash or PowerShell):
 
```bash
git clone https://github.com/chiomaolebuike/box-office-capital.git
cd box-office-capital/economics-of-cinema
python -m venv .venv
.venv\Scripts\activate          # Git Bash: source .venv/Scripts/activate · macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```
 
2. Get the data, match the films and build the clean table. Every command runs from inside `economics-of-cinema/`:
 
```bash
python -m src.download_data      # fetches The Numbers and CPI; TMDB is downloaded by hand (see Data)
python src/match_films.py --numbers data/raw/the_numbers_movie_budgets_2022.csv --tmdb data/raw/TMDB_movie_dataset_v11.csv --out data/processed
python -m src.clean              # writes data/processed/films_clean.csv
python scripts/validate_processed.py data/processed/films_clean.csv
```
 
`match_films.py` prints the match rate and how many films need review; `src.clean` prints a row count after each step (loaded, released in window, joined, after each data rule) and the run time.
 
3. Run the checks that GitHub Actions runs on every pull request:
 
```bash
ruff check .
pytest
```
 
4. Open the folder in **VS Code**, install the **Python** and **Jupyter** extensions, choose the `.venv` interpreter as the kernel, and run the notebooks in `notebooks/` in order, from `00` to `04`.
 
### Limitations
 
- Gross ÷ budget is not profit: marketing (P&A), fees and deal terms are not observed.
- Films with a reported budget lean towards bigger studio releases, so smaller films are under-represented (selection bias).
- Budgets are reported, not audited, and studios report them differently (for example before or after tax credits).
- Money for 2023–24 releases comes from TMDB, which is less reliable than The Numbers.
- The five Epilogue films are a story, not a test: the model's accuracy comes from its held-out test years.
- The Paramount–Warner Bros. Discovery merger is too recent to observe; the data only shows history relevant to it.
- There is no country-level box office data, so macroeconomic effects are out of scope.
- Figures for 2026 films will keep changing until their release runs end.
 
### Credits
 
**Written and directed by Chioma Olebuike**
 
This product uses the TMDB API but is not endorsed or certified by TMDB. Budget data is from *classdata* by Heike Hofmann (CC BY 4.0), sourced from the-numbers.com. Film titles are referenced for analysis only. Charts are original. Cover photo: Pinterest.
 
