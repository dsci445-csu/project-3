# Offense vs. Defense in March Madness: Predicting NCAA Tournament Matchups

**Course:** DSCI 445 — Statistical Machine Learning (Colorado State University)  
**Instructor:** Dr. Andee Kaplan  
**Authors:** Zack Caufield, Carol Mac Neill, Daniel Ontai, Desmond Ramirez  

---

## 1. Project Overview & Research Question

Every March, 68 NCAA Division I Men's Basketball teams enter a single-elimination tournament on neutral courts where one off night ends a season. This project investigates a classic basketball question:

> **Do regular-season offensive statistics or defensive statistics better predict NCAA Tournament game outcomes—and how much does combining both with tournament seeding improve win-probability calibration?**

Because basketball box-score statistics are heavily correlated and tournament games are limited (1,449 games from 2003–2025), we evaluate four distinct model families under a strict season-grouped validation pipeline:
1. **Lasso Logistic Regression** ($L_1$ feature selection)
2. **Ridge Logistic Regression** ($L_2$ coefficient shrinkage)
3. **K-Nearest Neighbors (KNN)** (distance-based matchup similarity)
4. **XGBoost** (shallow gradient-boosted decision trees)

---

## 2. Repository Structure

```text
DSCI 445 Project/
├── kaggle_data/                          # Raw Kaggle CSVs (gitignored due to size; optional if using cleaned_data/)
├── cleaned_data/                         # Tracked processed datasets ready for EDA & modeling
│   ├── team_profiles.rds                 # Season-level offensive & defensive averages per team (2003–2025)
│   └── matchups.rds                      # Head-to-head NCAA tournament games with Team1 - Team2 differentials
├── R/                                    # Modular pipeline scripts
│   ├── 1_preparedata.R                   # Ingests raw Kaggle CSVs, joins tables, and builds .rds datasets
│   ├── eda.R                             # Generates correlation heatmaps, boxplots, density & signal plots
│   ├── lasso_model.R                     # Tunes and evaluates Lasso Logistic Regression
│   ├── ridge_model.R                     # Tunes and evaluates Ridge Logistic Regression
│   ├── knn_model.R                       # Tunes and evaluates K-Nearest Neighbors
│   └── xgboost_model.R                   # Tunes and evaluates XGBoost + ROC/feature importance plots
├── outputs/                              # Saved figures, ROC curves, CV tuning plots, and model tables
│   ├── eda/                              # Exploratory Data Analysis PNGs
│   │   ├── 1_feature_correlation_heatmap.png
│   │   ├── 2_tourney_vs_nontourney_boxplots.png
│   │   ├── 3_matchup_differentials_density.png
│   │   └── 4_univariate_signal_ranking.png
│   ├── knn_cv_performance.png
│   ├── knn_roc_curve.png
│   ├── lasso_with_log_reg_plot.png
│   ├── model_calibration_lasso.png
│   ├── ridge_roc_curves.png
│   ├── xgb_cv_tuning.png
│   ├── xgb_feature_importance.png
│   └── xgb_roc_curves.png
├── Paper.Rmd                             # Reproducible R Markdown written report source
├── Paper.pdf                             # Compiled final written report
├── Presentation.Rmd                      # Reproducible R Markdown ioslides presentation source
├── Presentation.html                     # Compiled final slide deck
├── run_all.R                             # Master one-command script to reproduce the full pipeline
└── README.md                             # Project documentation and reproduction instructions
```

---

## 3. Data Collection & Ingestion Pipeline

### Data Source
All raw data comes from the **Kaggle March Machine Learning Mania** competition dataset covering NCAA Division I Men's Basketball from **2003 through 2025** (2003 is the first season with full detailed box scores; 2020 is excluded because the tournament was canceled).

### Raw Tables Joined (`R/1_preparedata.R`)
Out of the 35+ competition files, our pipeline ingests and joins **4 core tables**:

| Raw Kaggle File | Role in Pipeline | Join Keys | Columns Used |
| :--- | :--- | :--- | :--- |
| `MRegularSeasonDetailedResults.csv` | Source for all pre-tournament offensive & defensive box-score averages (`DayNum <= 132`) | `Season`, `WTeamID` / `LTeamID` | `WScore`/`LScore`, `FGM`/`FGA`, `FGM3`/`FGA3`, `FTM`/`FTA`, `OR`/`DR`, `Ast`, `TO`, `Stl`, `Blk`, `PF` |
| `MTeams.csv` | Maps numeric IDs to readable school names | `TeamID` | `TeamID`, `TeamName` |
| `MNCAATourneySeeds.csv` | Extracts numeric tournament seed (`1`–`16`) per qualifier | `Season`, `TeamID` | `Season`, `TeamID`, `Seed` |
| `MNCAATourneyCompactResults.csv` | Historical NCAA Tournament matchups & outcomes (`DayNum >= 134`) | `Season`, `Team1`, `Team2` | `Season`, `WTeamID`, `LTeamID` |

### Two-Stage Dataset Construction
1. **Stage 1 — `cleaned_data/team_profiles.rds` (1 row per Team-Season):**
   * Unpivots every regular-season game (`DayNum <= 132`, strictly prior to Selection Sunday to prevent data leakage) into two team-game rows: one for the winning team and one for the losing team.
   * Separates **Offense** (what the team itself scored/recorded) from **Defense** (what the team allowed opponents to score/shoot plus steals, blocks, forced turnovers, and fouls).
   * Aggregates regular-season averages and shooting percentages per `(Season, TeamID)` across all ~350+ Division I programs and left-joins `MTeams.csv` and `MNCAATourneySeeds.csv`.
2. **Stage 2 — `cleaned_data/matchups.rds` (1 row per NCAA Tournament Game, 1,449 total games):**
   * **Eliminating Winner Bias:** In Kaggle's raw tournament file, the winning team is always listed in `WTeamID`. To create a valid binary classification target, we assign `Team1 = pmin(WTeamID, LTeamID)` (lower numeric ID) and `Team2 = pmax(WTeamID, LTeamID)` (higher numeric ID), setting `y = 1` if `Team1` won and `y = 0` if `Team2` won (~50/50 split).
   * **Head-to-Head Differentials:** Joins `team_profiles` onto both `Team1` (`_1`) and `Team2` (`_2`) and subtracts Team 2's season averages from Team 1's (`Team1 - Team2`) to create **16 differential predictors**.

---

## 4. Data Dictionary

### Table 1: `cleaned_data/team_profiles.rds` (Team-Season Averages)

| Variable | Category | Description |
| :--- | :--- | :--- |
| `Season` | Identifier | Calendar year in which the tournament was played (`2003`–`2025`, excluding `2020`) |
| `TeamID` | Identifier | Unique 4-digit NCAA Men's team ID (`1000`–`1999`) |
| `TeamName` | Identifier | Compact school name from `MTeams.csv` |
| `seed_num` | Seeding | Numeric NCAA Tournament seed (`1`–`16`; `NA` for non-tournament teams) |
| `games` | Volume | Total regular-season games played prior to Selection Sunday |
| `off_ppg` | Offense | Offensive Points Per Game (average points scored by the team) |
| `off_fg_pct` | Offense | Offensive Field Goal Percentage (`total FGM / total FGA`) |
| `off_3p_pct` | Offense | Offensive Three-Point Percentage (`total 3PM / total 3PA`) |
| `off_ft_pct` | Offense | Offensive Free-Throw Percentage (`total FTM / total FTA`) |
| `off_orb_pg` | Offense | Offensive Rebounds Per Game |
| `off_ast_pg` | Offense | Offensive Assists Per Game |
| `off_to_pg` | Offense | Offensive Turnovers Committed Per Game |
| `def_ppg` | Defense | Defensive Points Allowed Per Game (average points scored by opponents) |
| `def_fg_pct` | Defense | Opponent Field Goal Percentage Allowed (`opp FGM / opp FGA`) |
| `def_3p_pct` | Defense | Opponent Three-Point Percentage Allowed (`opp 3PM / opp 3PA`) |
| `def_drb_pg` | Defense | Defensive Rebounds Per Game |
| `def_stl_pg` | Defense | Defensive Steals Per Game |
| `def_blk_pg` | Defense | Defensive Blocks Per Game |
| `def_fto_pg` | Defense | Forced Turnovers Per Game (turnovers committed by opponents) |
| `def_pf_pg` | Defense | Personal Fouls Committed Per Game |

### Table 2: `cleaned_data/matchups.rds` (Tournament Modeling Dataset)

Each row represents one NCAA Tournament game with `Team1` (lower `TeamID`) vs. `Team2` (higher `TeamID`). All `diff_*` columns are computed as **`Team1 - Team2`**:

| Variable | Subset | Meaning |
| :--- | :--- | :--- |
| `Season` | Metadata | Tournament year (`2003`–`2021` = Train [1,181 games]; `2022`–`2025` = Test [268 games]) |
| `Team1`, `Team2` | Metadata | Lower and higher `TeamID`s facing off in the tournament game |
| `y` | **Target** | Binary match outcome: `1` if `Team1` won, `0` if `Team2` won |
| `diff_seed` | Seed | Differential Tournament Seed (`seed_num_1 - seed_num_2`; negative favors `Team1`) |
| `diff_off_ppg` | Offense | Differential Offensive Points Per Game (`off_ppg_1 - off_ppg_2`) |
| `diff_off_fg_pct` | Offense | Differential Offensive Field Goal Percentage (`off_fg_pct_1 - off_fg_pct_2`) |
| `diff_off_3p_pct` | Offense | Differential Offensive Three-Point Percentage (`off_3p_pct_1 - off_3p_pct_2`) |
| `diff_off_ft_pct` | Offense | Differential Offensive Free-Throw Percentage (`off_ft_pct_1 - off_ft_pct_2`) |
| `diff_off_orb` | Offense | Differential Offensive Rebounds Per Game (`off_orb_pg_1 - off_orb_pg_2`) |
| `diff_off_ast` | Offense | Differential Offensive Assists Per Game (`off_ast_pg_1 - off_ast_pg_2`) |
| `diff_off_to` | Offense | Differential Offensive Turnovers Per Game (`off_to_pg_1 - off_to_pg_2`) |
| `diff_def_ppg` | Defense | Differential Defensive Points Allowed Per Game (`def_ppg_1 - def_ppg_2`) |
| `diff_def_fg_pct` | Defense | Differential Opponent Field Goal Percentage (`def_fg_pct_1 - def_fg_pct_2`) |
| `diff_def_3p_pct` | Defense | Differential Opponent Three-Point Percentage (`def_3p_pct_1 - def_3p_pct_2`) |
| `diff_def_drb` | Defense | Differential Defensive Rebounds Per Game (`def_drb_pg_1 - def_drb_pg_2`) |
| `diff_def_stl` | Defense | Differential Defensive Steals Per Game (`def_stl_pg_1 - def_stl_pg_2`) |
| `diff_def_blk` | Defense | Differential Defensive Blocks Per Game (`def_blk_pg_1 - def_blk_pg_2`) |
| `diff_def_fto` | Defense | Differential Forced Turnovers Per Game (`def_fto_pg_1 - def_fto_pg_2`) |
| `diff_def_pf` | Defense | Differential Personal Fouls Per Game (`def_pf_pg_1 - def_pf_pg_2`) |

---

## 5. Shared Validation & Key Findings

### Validation Protocol
* **Temporal Train/Test Split:** Trained on **2003–2021** tournaments (1,181 games) and evaluated once on held-out **2022–2025** tournaments (268 games).
* **Season-Grouped Cross-Validation:** Uses `set.seed(42)` with cross-validation grouped by `Season` (5 folds for Ridge, KNN, and XGBoost; 10 folds for Lasso) so a team's regular-season averages never leak across training and validation folds.
* **Three Feature Subsets Tested:**
  1. **Offense Only:** `diff_off_*` (7 predictors)
  2. **Defense Only:** `diff_def_*` (8 predictors)
  3. **All Features (Off + Def + Seed):** `diff_*` (16 predictors; Lasso also evaluates an unseeded 15-feature `Combined` subset)

### 2022–2025 Out-of-Sample Summary

| Model Family | Feature Subset | Brier Score ($\downarrow$) | Log-Loss ($\downarrow$) | ROC-AUC ($\uparrow$) | Test Accuracy ($\uparrow$) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **XGBoost** | **All Features (16)** | **0.199** | **0.581** | **0.757** | **70.1%** |
| **Lasso Logistic** | **All Features (16)** | 0.202 | 0.590 | 0.751 | **70.1%** |
| **Ridge Logistic** | **All Features (16)** | 0.203 | 0.592 | 0.748 | 67.9% |
| **KNN ($k=61$)** | **All Features (16)** | 0.210 | 0.606 | 0.734 | **70.1%** |
| **XGBoost** | Offense Only (7) | 0.222 | 0.635 | 0.682 | 63.8% |
| **Ridge Logistic** | Offense Only (7) | 0.223 | 0.637 | 0.688 | 64.9% |
| **Lasso Logistic** | Offense Only (7) | 0.223 | 0.638 | 0.686 | 64.2% |
| **KNN ($k=101$)** | Offense Only (7) | 0.223 | 0.638 | 0.686 | 63.8% |
| **Ridge Logistic** | Defense Only (8) | 0.243 | 0.678 | 0.622 | 56.7% |
| **Lasso Logistic** | Defense Only (8) | 0.244 | 0.681 | 0.620 | 57.1% |
| **XGBoost** | Defense Only (8) | 0.246 | 0.685 | 0.620 | 59.7% |
| **KNN ($k=101$)** | Defense Only (8) | 0.247 | 0.687 | 0.595 | 56.7% |

* **Takeaway 1:** Every **Offense-Only** model (63.8%–64.9% accuracy) outperforms every **Defense-Only** model (56.7%–59.7% accuracy, near the 0.250 Brier coin-flip baseline).
* **Takeaway 2:** Combining offensive stats, defensive stats, and tournament seeds (`diff_seed`) lifts accuracy to **70.1%**, with **XGBoost** achieving the best overall probability calibration (**0.199 Brier score**, **0.757 ROC-AUC**).

---

## 6. How to Reproduce Everything (One-Click or Terminal)

Pre-built `cleaned_data/team_profiles.rds` and `cleaned_data/matchups.rds` are tracked in this repository so the entire EDA, modeling, slide deck, and written report reproduce immediately without requiring a Kaggle API login. *(If raw Kaggle CSVs are placed in `kaggle_data/` or the Kaggle CLI is configured, `run_all.R` automatically rebuilds `cleaned_data/*.rds` from scratch first.)*

### Option A: One-Click in RStudio
1. Open `DSCI 445 Project.Rproj` in RStudio.
2. Open **`run_all.R`** in the editor pane and click **Source** (top-right of the editor).

### Option B: Single Terminal Command (Fresh Clone Test)
Run the following command in your terminal to clone the repository into a temporary directory and execute the entire pipeline end-to-end:

```bash
rm -rf /tmp/test_repro && git clone https://github.com/dsci445-csu/project-3.git /tmp/test_repro && cd /tmp/test_repro && Rscript run_all.R
```

### What `run_all.R` Executes
1. **Package Verification:** Automatically checks and installs any missing R dependencies (`tidyverse`, `tidymodels`, `glmnet`, `xgboost`, `kknn`, `pROC`, `ggthemes`, `knitr`, `rmarkdown`).
2. **Data Ingestion & Aggregation (`R/1_preparedata.R`):** Pulls raw CSVs via the Kaggle CLI if configured (or reads `kaggle_data/`), builds `cleaned_data/team_profiles.rds` and `cleaned_data/matchups.rds`, or falls back cleanly to the tracked `.rds` files.
3. **Exploratory Data Analysis (`R/eda.R`):** Regenerates all four EDA diagnostic plots (`1` through `4`) in `outputs/eda/`.
4. **Model Training & Evaluation:** Executes `R/lasso_model.R`, `R/ridge_model.R`, `R/knn_model.R`, and `R/xgboost_model.R` inside isolated environments (`new.env()`), saving ROC curves, CV tuning plots, and feature importance charts to `outputs/`.
5. **Deliverable Rendering:** Knits `Presentation.Rmd` into `Presentation.html` and `Paper.Rmd` into `Paper.pdf` in the repository root.
~~~~[cite: 1, 2, 5, 10, 11, 12]
