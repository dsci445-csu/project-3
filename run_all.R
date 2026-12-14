# End-to-end reproduction pipeline: packages -> data prep -> EDA -> models -> slides & paper

cat("Step 1: Checking packages \n")
required_pkgs <- c(
  "tidyverse", "tidymodels", "glmnet", "xgboost",
  "kknn", "pROC", "ggthemes", "knitr", "rmarkdown"
)
missing_pkgs <- required_pkgs[!vapply(required_pkgs, requireNamespace, logical(1), quietly = TRUE)]
if (length(missing_pkgs) > 0) {
  install.packages(missing_pkgs, repos = "https://cloud.r-project.org")
}

# Helper to run each script in an isolated environment so objects don't collide
run_isolated <- function(script_path) {
  if (!file.exists(script_path)) {
    stop(paste("Missing required script:", script_path))
  }
  cat("\n Running:", script_path, "\n")
  sys.source(script_path, envir = new.env(parent = globalenv()))
}

dir.create("cleaned_data", showWarnings = FALSE, recursive = TRUE)
dir.create("outputs/eda", showWarnings = FALSE, recursive = TRUE)

cat("\nStep 2: Data Ingestion & Aggregation \n")
if (!file.exists("kaggle_data/MRegularSeasonDetailedResults.csv") &&
    nzchar(Sys.which("kaggle"))) {
  system("kaggle competitions download -c march-machine-learning-mania-2025 -p kaggle_data --unzip")
}

if (file.exists("kaggle_data/MRegularSeasonDetailedResults.csv")) {
  run_isolated("R/1_preparedata.R")
} else if (file.exists("cleaned_data/matchups.rds") && file.exists("cleaned_data/team_profiles.rds")) {
  cat("Raw kaggle_data/ not found; using tracked cleaned_data/*.rds files.\n")
} else {
  stop("Neither raw kaggle_data/ CSVs nor cleaned_data/*.rds files were found.")
}

cat("\n Step 3: Exploratory Data Analysis \n")
run_isolated("R/eda.R")

cat("\n Step 4: Model Training & Evaluation \n")
run_isolated("R/lasso_model.R")
run_isolated("R/ridge_model.R")
run_isolated("R/knn_model.R")
run_isolated("R/xgboost_model.R")

cat("\n Step 5: Rendering Presentation & Paper \n")
rmarkdown::render("Presentation.Rmd", clean = TRUE)
rmarkdown::render("Paper.Rmd", clean = TRUE)