library(tidyverse)
library(tidymodels)
library(xgboost)

matchups <- readRDS("cleaned_data/matchups.rds") %>%
  mutate(y = factor(y, levels = c(1, 0)))

train_data <- matchups %>% filter(Season <= 2021)
test_data  <- matchups %>% filter(Season >= 2022)

set.seed(445)
season_folds <- group_vfold_cv(train_data, group = Season, v = 5)

# Keep trees shallow and learning rate low to avoid overfitting
xgb_spec <- boost_tree(
  trees      = tune(),
  tree_depth = tune(),
  learn_rate = 0.03,
  min_n      = 10
) %>%
  set_engine("xgboost", nthread = 1) %>%
  set_mode("classification")

xgb_grid <- grid_regular(
  trees(range = c(100, 400)),
  tree_depth(range = c(2, 3)),
  levels = c(2, 2)
)

xgb_metrics <- metric_set(accuracy, brier_class, mn_log_loss)

# Helper to tune, fit, and evaluate each predictor subset
fit_xgb_subset <- function(feature_regex, subset_name) {
  rec <- recipe(train_data) %>%
    update_role(y, new_role = "outcome") %>%
    update_role(matches(feature_regex), new_role = "predictor")
  
  wf <- workflow() %>%
    add_recipe(rec) %>%
    add_model(xgb_spec)
  
  tuned <- tune_grid(
    wf,
    resamples = season_folds,
    grid      = xgb_grid,
    metrics   = xgb_metrics
  )
  
  best_params <- select_best(tuned, metric = "brier_class")
  
  final_fit <- wf %>%
    finalize_workflow(best_params) %>%
    fit(data = train_data)
  
  preds <- augment(final_fit, new_data = test_data)
  
  scores <- preds %>%
    xgb_metrics(truth = y, .pred_1, estimate = .pred_class) %>%
    mutate(Model = "XGBoost", Subset = subset_name) %>%
    select(Model, Subset, .metric, .estimate)
  
  list(metrics = scores, best_params = best_params, fit = final_fit)
}

res_offense  <- fit_xgb_subset("^diff_off_", "Offense Only")
res_defense  <- fit_xgb_subset("^diff_def_", "Defense Only")
res_combined <- fit_xgb_subset("^diff_(off|def)_", "Combined")

results_table <- bind_rows(
  res_offense$metrics,
  res_defense$metrics,
  res_combined$metrics
) %>%
  pivot_wider(names_from = .metric, values_from = .estimate)

results_table

# Feature importance from the combined model
xgb_booster <- extract_fit_engine(res_combined$fit)
xgb.importance(model = xgb_booster)