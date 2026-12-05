# Offense vs. Defense in March Madness: Predicting NCAA Tournament Matchups

**Course:** DSCI 445 — Statistical Machine Learning (Colorado State University)  
**Authors:** Zack Caufield, Carol Mac Neill, Daniel Ontai, Desmond Ramirez  

---

## 1. Project Overview & Research Question

Every March, 68 NCAA Division I Men's Basketball teams enter a single-elimination tournament on neutral courts where one off night ends a season. This project investigates a classic basketball question:

> **Do regular-season offensive statistics or defensive statistics better predict NCAA Tournament game outcomes—and how much does combining both with tournament seeding improve win-probability calibration?**

Because basketball box-score statistics are heavily correlated and tournament games are limited (~1,449 games from 2003–2025), we evaluate four distinct model families under a strict season-grouped validation pipeline:
1. **Lasso Logistic Regression** ($L_1$ feature selection)
2. **Ridge Logistic Regression** ($L_2$ coefficient shrinkage)
3. **K-Nearest Neighbors (KNN)** (distance-based matchup similarity)
4. **XGBoost** (shallow gradient-boosted decision trees)

---

## 2. Repository Structure

```text
DSCI 445 Project/
├── kaggle_data/              # Raw Kaggle CSVs (gitignored due to file size; optional if using cleaned_data/)
├── cleaned_data/             # Tracked processed datasets ready for EDA & modeling
│   ├── team_profiles.rds     # Season-level offensive & defensive averages per team (2003–2025)
│   └── matchups.rds          # Head-to-head NCAA tournament games with Team1 - Team2 differentials
├── R/                        # Modular pipeline scripts
│   ├── 1_preparedata.R       # Ingests raw Kaggle CSVs, joins tables, and builds .rds datasets
│   ├── eda.R                 # Generates correlation heatmaps, boxplots, and univariate signal plots
│   ├── lasso_model.R         # Tunes and evaluates Lasso Logistic Regression
│   ├── ridge_model.R         # Tunes and evaluates Ridge Logistic Regression
│   ├── knn_model.R           # Tunes and evaluates K-Nearest Neighbors
│   └── xgboost_model.R       # Tunes and evaluates XGBoost + ROC/feature importance plots
├── outputs/                  # Saved figures, ROC curves, CV tuning plots, and summary tables
│   └── eda/                  # Exploratory Data Analysis PNGs (01–04)
├── run_all.R                 # Master one-click script to reproduce the full pipeline
└── README.md                 # Project documentation and reproduction instructions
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
   * Aggregates regular-season averages and shooting percentages per `(Season, TeamID)` and left-joins `MTeams.csv` and `MNCAATourneySeeds.csv`.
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

## 5. Shared Validation & Evaluation Protocol

To guarantee an apples-to-apples comparison across all four algorithms:
* **Temporal Train/Test Split:** Trained on **2003–2021** tournaments (1,181 games) and evaluated once on held-out **2022–2025** tournaments (268 games).
* **Season-Grouped Cross-Validation:** Uses `set.seed(42)` with cross-validation grouped by `Season` (5 folds for Ridge, KNN, and XGBoost; 10 folds for Lasso) so a team's regular-season averages never leak across training and validation folds.
* **Three Feature Subsets Tested:**
  1. **Offense Only:** `diff_off_*` (7 predictors)
  2. **Defense Only:** `diff_def_*` (8 predictors)
  3. **All Features (Off + Def + Seed):** `diff_*` (16 predictors)
* **Evaluation Metrics (2022–2025 Test Set):**
  * **Test Accuracy** ($\uparrow$ higher is better)
  * **Brier Score** ($\downarrow$ lower is better; primary tuning metric for probability calibration)
  * **Log-Loss** ($\downarrow$ lower is better; penalizes overconfident wrong predictions)
  * **ROC-AUC** ($\uparrow$ higher is better; threshold-free discrimination)

---

## 6. How to Reproduce Everything (One-Click or Terminal)

Pre-built `cleaned_data/team_profiles.rds` and `cleaned_data/matchups.rds` are already tracked in this repository so the entire EDA and modeling pipeline runs immediately without needing a Kaggle API login. *(If raw Kaggle CSVs are placed in `kaggle_data/`, the pipeline automatically rebuilds `cleaned_data/*.rds` from scratch first.)*

### Option A: One-Click in RStudio
1. Open `DSCI 445 Project.Rproj` in RStudio.
2. Open **`run_all.R`** in the editor pane and click **Source** (top-right of the editor).

### Option B: Copy-Paste Terminal Commands
Run the following commands in your terminal from the repository root:

```bash
# 1. Clone the repository and enter the project folder
git clone https://github.com/dsci445-csu/project-3.git
cd project-3

# 2. Install required R packages (if not already installed) and run the full pipeline
Rscript -e '
pkgs <- c("tidyverse", "tidymodels", "glmnet", "kknn", "xgboost", "ggthemes", "pROC")
missing <- pkgs[!pkgs %in% rownames(installed.packages())]
if (length(missing) > 0) install.packages(missing, repos = "https://cloud.r-project.org")
'
Rscript run_all.R
```

### What `run_all.R` Executes
1. **Package Check:** Verifies and loads `tidyverse`, `tidymodels`, `glmnet`, `kknn`, `xgboost`, and `ggthemes`.
2. **Data Ingestion (`R/1_preparedata.R`):** Rebuilds `cleaned_data/team_profiles.rds` and `cleaned_data/matchups.rds` if `kaggle_data/` CSVs are present, or loads the tracked `.rds` files directly.
3. **Exploratory Data Analysis (`R/eda.R`):** Generates all four EDA diagnostic plots (`01` through `04`) in `outputs/eda/`.
4. **Model Training & Evaluation:** Runs `R/lasso_model.R`, `R/ridge_model.R`, `R/knn_model.R`, and `R/xgboost_model.R` in isolated environments (preventing variable masking across scripts), printing test metrics and saving ROC curves and feature importance plots to `outputs/`.
