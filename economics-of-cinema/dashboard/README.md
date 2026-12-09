# Building the dashboard in Power BI

A step-by-step guide to the three-act dashboard: one page per act and one for the Epilogue,
each opening with its one-line takeaway. Everything it shows is already computed by the
notebooks; Power BI only lays it out. No numbers are recalculated in Power BI, so the
dashboard always agrees with the notebooks and the README.

**You need:** Power BI Desktop (free, Windows, from the Microsoft Store) to build it. To publish
a public link you also need a Power BI account, which requires a **work or school email**
(personal Gmail or Outlook addresses cannot sign up), and your organisation must allow
**Publish to web**. If publishing is blocked, the screenshots and the `.pbix` file in this folder
still document the dashboard.

**This folder holds:**

| File | What it is |
|---|---|
| `README.md` | This guide |
| `theme.json` | The house style: red for the point of each chart, grey for the rest |
| `economics_of_cinema.pbix` | The Power BI file, once you have built it (save it here) |
| `act1.png` … `epilogue.png` | One screenshot per page, for the README |

---

## Step 1. Load the data

All the tables are in `economics-of-cinema/data/processed/`. If the `act*` files are missing,
run the notebooks first (they write them).

1. Open Power BI Desktop → **Get data** → **Text/CSV**. Load each file below, one at a time.
   In the preview, choose **Transform Data** rather than Load the first time, to check the types.
2. Every table is **already summarised**: one row per tier, genre, year, model or film. Keep
   each table's name as the file name without `.csv` (e.g. `act1_tier_summary`).

| Page | File | One row per |
|---|---|---|
| Act I | `act1_tier_summary.csv` | budget tier |
| Act I | `act1_hit_rate_sensitivity.csv` | budget tier, plus "All films" |
| Act I | `films_clean.csv` | film (7,601), for the scatter only |
| Act II | `act2_genre_tier_grid.csv` | genre × budget tier |
| Act II | `act2_genre_popularity.csv` | genre |
| Act II | `act2_franchise_vs_original.csv` | budget tier × franchise or original |
| Act II | `act2_franchise_share.csv` | release year |
| Act II (optional page) | `act2_domestic_share_by_year.csv`, `_by_tier`, `_by_genre`, `_split` | year / tier / genre |
| Act II (optional page) | `act2_slate_size.csv` | slate band |
| Act III | `act3_model_comparison.csv` | set × model |
| Act III | `act3_feature_importance.csv` | model × feature |
| Act III | `act3_baseline_coefficients.csv` | feature value |
| Epilogue | `act4_top_five_scores.csv` | film |

What each column means is in [`docs/data_dictionary.md`](../docs/data_dictionary.md).

### Check the types (Power Query)

In **Transform Data** (Power Query), for each table:

- Columns ending in `_rate`, `share`, `precision`, `recall`, `accuracy`, `chance_*`, `hit_*`:
  **Decimal number**. They are 0–1; you format them as percentages later.
- `films`, `studio_years`, `called_hits`: **Whole number**.
- Money (`median_real_budget`, `budget`, `worldwide_gross`…): **Decimal number**.
- `enough`, `called_hit`, `actual_hit`: **True/False**.
- `release_year`: **Whole number**. `release_date`, `checked`: **Date**.

Then **Close & Apply**.

### Two small helper tables

Power BI sorts text alphabetically, which scrambles the budget tiers ("$10-50M" before
"Under $10M"). Fix it once with a lookup table:

1. **Home → Enter data**. Name the table `Tiers` and type:

   | budget_tier | tier_order |
   |---|---|
   | Under $10M | 1 |
   | $10-50M | 2 |
   | $50-100M | 3 |
   | $100-200M | 4 |
   | $200M+ | 5 |
   | All films | 6 |
   | All tiers | 6 |

2. Select `Tiers[budget_tier]` → **Column tools → Sort by column → tier_order**.
3. **Model view**: drag `Tiers[budget_tier]` onto `budget_tier` in each table that has it
   (`act1_*`, `act2_genre_tier_grid`, `act2_franchise_vs_original`, the domestic share tables).
   Power BI makes one-to-many relationships.
4. In visuals, always take the tier from **`Tiers[budget_tier]`**, never from the data table.

The model tables use code names for features (`log_real_budget`). Make a second table the same
way, `Feature labels`, and relate it to `feature` in `act3_feature_importance` and
`act3_baseline_coefficients`:

| feature | label |
|---|---|
| log_real_budget | Budget |
| runtime | Runtime |
| genre | Genre |
| release_month | Release month |
| studio_type | Studio type |
| language | Language |
| is_franchise | Franchise film |
| runtime_missing | Runtime missing |

### The one rule that matters: never add up rates

Because the tables are pre-summarised, Power BI's default **Sum** would add hit rates across
rows (35% + 31% + … = nonsense). For every rate, share, median or score you drag into a
visual, open the field's dropdown in the Values well and choose **Don't summarize**, or
**Maximum** when the visual insists on an aggregate. With one row per bar this shows the
exact value from the notebook.

## Step 2. Apply the theme

**View → Themes → Browse for themes** → choose `dashboard/theme.json`. Charts become grey and
red on white, without gridlines.

House style, as in the README charts:

- **The title is the takeaway**, a full sentence ("Big budgets buy a safer bet, not a bigger one"),
  not a label ("Flop rate by tier").
- **Red marks the bar the page is about**; everything else is grey. To colour one bar red:
  select the visual → **Format → Bars → Colors → fx** (conditional formatting), or set the
  default colour to grey and change one data point.
- **Label the values on the bars** and hide the value axis; no gridlines.
- **Rates as percentages**: select the column in the Data pane → **Column tools → Format →
  Percentage**, 0 decimals.
- Add **alt text** to each visual (**Format → General → Alt text**), one sentence on what it shows.

## Step 3. Lay out each page

Every page uses the same frame (16:9, the default):

```
┌──────────────────────────────────────────────────────────┐
│ ACT I · THE PITCH                                        │  small grey text box
│ The one-line takeaway, in large bold type                │  text box, 20–24 pt
│ One sentence of context in grey                          │
├───────────┬──────────────────────────────────────────────┤
│  card     │                                              │
│  card     │          main visual                         │
│  card     │                                              │
├───────────┴──────────────────────────┬───────────────────┤
│        second visual                 │  third visual     │
└──────────────────────────────────────┴───────────────────┘
```

Rename the pages (right-click the tab): **Act I · The Pitch**, **Act II · The Gamble**,
**Act III · The Return**, **Epilogue · The Top Five**.

### Page 1 — Act I · The Pitch

**Takeaway:** *Spending more buys dollars and safety, not efficiency.*
**Context:** \$200M+ films flop 10% of the time against 40% under \$10M, but budget barely
predicts the gross multiple.

| Visual | Type | Fields |
|---|---|---|
| Cards | Card ×3 | `act1_tier_summary[flop_rate]` filtered to Under \$10M (40%) and to \$200M+ (10%); a text box for "Spearman 0.06: budget vs multiple" |
| Main | Clustered bar | Y: `Tiers[budget_tier]`; X: `flop_rate` and `hit_rate` (Don't summarize). Title: "Big budgets flop less often, but do not earn a higher multiple" |
| Second | Clustered column | X: `Tiers[budget_tier]`; Y: `p25`, `median`, `p75` of the multiple. Shows the spread narrowing as budgets grow |
| Third | Scatter | From `films_clean`: X `real_budget`, Y `real_gross`, Details `tmdb_id`, Tooltips `title`. Format → X axis and Y axis → **Scale type: Log**. Filter (Filters pane) `real_gross` ≥ 1000. Title: "Bigger budgets earn far more dollars" |
| Slicer (optional) | Slicer | Unpivot `act1_hit_rate_sensitivity` (Power Query: select `hit_2.0x`, `hit_2.5x`, `hit_3.0x` → **Unpivot columns**, rename to `hit_line` and `hit_rate`) and slice by `hit_line`, to show the result holds at every hit line |

For a card filtered to one tier: drag `flop_rate` onto a Card, then in the **Filters pane →
Filters on this visual** set `Tiers[budget_tier]` to that tier.

### Page 2 — Act II · The Gamble

**Takeaway:** *The riskiest bets are cheap ones, and the most-made genre is among the worst.*
**Context:** \$200M+ Action is the safest bet (3.0x median, 7% flops); \$10–50M Drama, the
most crowded cell, flops 51% of the time.

| Visual | Type | Fields |
|---|---|---|
| Main | Matrix (heatmap) | Rows `act2_genre_tier_grid[genre]`; Columns `Tiers[budget_tier]`; Values `flop_rate` (Maximum). Filter `enough` = True (cells with under 30 films are too thin to read). **Format → Cell elements → Background color → fx → Gradient**, white (low) to red (high). Title: "Flops cluster under \$50M; \$200M+ Action and Adventure rarely flop" (Drama, Thriller and Crime at \$10–50M flop about half the time; \$200M+ Adventure 4%, Action 7%) |
| Second | Clustered bar | Y `Tiers[budget_tier]`; X `act2_franchise_vs_original[hit_rate]`; Legend `kind` (Franchise red, Original grey). Title: "Franchise films hit about twice as often at every budget" |
| Third | Line | X `act2_franchise_share[release_year]`; Y `share`. Note in the subtitle that 2024 has only 65 films. Title: "Franchise films went from 1 release in 9 to 1 in 5" |
| Optional | Scatter | `act2_genre_popularity`: X `popularity_rank`, Y `returns_rank`, Details `genre`, data labels on. Shows Drama made most but ranking low on returns |

**Optional page, Act II · Where the money is:** domestic share by year as a line of `median`
with **Analytics pane → Error bars** from `p25` to `p75`; `act2_slate_size` as a column chart
of `median_real_gross` by `slate_band`. Takeaway: *The box office moved abroad.*

### Page 3 — Act III · The Return

**Takeaway:** *Success is only a little predictable before release.*
**Context:** With only what a greenlight committee knows, a model ranks a hit above a flop about
two times in three (ROC AUC 0.66 on 2018–19 and 2022–24 films).

| Visual | Type | Fields |
|---|---|---|
| Cards | Card ×3 | `act3_model_comparison[roc_auc]` (Maximum) with visual filters `set` = test and `model` = Logistic regression (0.659), Gradient boosting (0.661), Always flop (0.5) |
| Main | Clustered bar | Y `Feature labels[label]`; X `act3_feature_importance[auc_drop]`; Legend `model` (Gradient boosting red, Logistic grey). Sort by `auc_drop`. Title: "Both models lean on the same four facts: budget, franchise, studio and runtime" |
| Second | Bar | `act3_baseline_coefficients`: Y `value`, X `odds_ratio`, Tooltips `feature`, `compared_with`. Add a calculated column `abs_coef = ABS(act3_baseline_coefficients[coefficient])`, then keep the 12 largest effects: **Filters on this visual → `value` → Filter type: Top N → Top 12 by `abs_coef`**. **Analytics → Constant line** at X = 1 ("no effect"). Title: "A franchise film has 2.6 times the odds of a hit" |
| Third | Table | `act3_model_comparison`: `set`, `model`, `roc_auc`, `precision`, `recall`, `accuracy`. A slicer on `set` lets readers compare test years, COVID years and the money-source split |

Keep the caption that **always flop has the best accuracy**: it is why ROC AUC, precision and
recall are reported instead.

### Page 4 — Epilogue · The Top Five

**Takeaway:** *The model called all five hits, and all five were; Obsession beat it by the most.*
**Context:** Scored as pitches, before release. *Obsession* was rated 43% and earned about 700
times its \$750K budget.

| Visual | Type | Fields |
|---|---|---|
| Main | Scatter | `act4_top_five_scores`: X `chance_logistic`, Y `actual_multiple`, Details `title`, **data labels: category** on. Y axis → **Scale type: Log**. **Analytics → X-axis constant line** at 0.355 ("called a hit above this") and **Y-axis constant line** at 2.5 ("hit line"). Title: "Every film cleared both lines; Obsession cleared the hit line 280 times over" |
| Second | Table | `title`, `chance_logistic`, `chance_boosting`, `actual_multiple`, `actual_hit`, `why`. Format `chance_*` as percentages and add **data bars** to `chance_logistic` (Format → Cell elements → Data bars) |
| Card | Card | `checked` (Earliest), labelled "Figures as of"; box office for recent films may still move |

## Step 4. Check before publishing

- [ ] Every page opens with its takeaway as the title text box.
- [ ] Every rate shows the same number as the notebook and README (spot-check one per page).
- [ ] No visual sums a rate (look for "Sum of" in any field name).
- [ ] Budget tiers are in order everywhere (Under \$10M → \$200M+).
- [ ] Each visual has alt text.
- [ ] **File → Save as** `dashboard/economics_of_cinema.pbix`.

## Step 5. Publish and share

1. **Home → Publish** → sign in with your work or school account → **My workspace**.
2. Open the report in the Power BI service (app.powerbi.com) → **File → Embed report →
   Publish to web (public)** → **Create embed code** → copy the **link**.
   Anyone with the link can see the report; all the data here is public already.
3. If "Publish to web" is greyed out, your organisation's Power BI admin has switched it off
   (Admin portal → Tenant settings → Publish to web). Ask them, or use the screenshots.
4. Paste the link into the README's **Dashboard** line (issue #32).

## Step 6. Screenshots for the README

For each page: **View → Full screen**, then **Windows + Shift + S** and save as PNG in this folder:
`act1.png`, `act2.png`, `act3.png`, `epilogue.png`. Aim for about 1600 px wide.

## When the data changes

When the notebooks rewrite the CSVs (for example the top-five refresh, #30): open the `.pbix`,
**Home → Refresh**, check the Epilogue page, save, and **Publish** again (replace the report).
If you move the repository folder, point Power BI at the new place: **Transform data → Data
source settings → Change source** for each file.
