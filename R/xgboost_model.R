library(tidymodels)
library(xgboost)
library(tidyverse)

set.seed(445)

#load data from data folder
matchups <- readRDS("cleaned_data/matchups.rds") %>%
  mutate(y = factor(y, levels = c("1", "0")))

#split train and test data
train_data <- matchups %>% filter(Season <= 2021)
test_data  <- matchups %>% filter(Season >= 2022)

#5 fold cv grouping by seasons and not shuffling (data leakage)
season_folds <- group_vfold_cv(train_data, group = Season, v = 5)

#xgboost model, tuning trees and tree depth
xgb_spec <- boost_tree(
  trees = tune(),
  tree_depth = tune(),
  learn_rate = 0.03,
  min_n = 10) %>%
  set_engine("xgboost", nthread = 1) %>%
  set_mode("classification")

xgb_grid <- grid_regular(
  trees(range = c(100, 400)),
  tree_depth(range = c(2, 3)),
  levels = c(2, 2)
)

#classification metrics
eval_metrics <- metric_set(accuracy, roc_auc, mn_log_loss)

fit_xgb_subset <- function(feature_prefix_regex, subset_name) {
  cat("\n=== Tuning:", subset_name, "===\n")
  
  rec <- recipe(train_data) %>%
    update_role(y, new_role = "outcome") %>%
    update_role(matches(feature_prefix_regex), new_role = "predictor")
  
  wf <- workflow() %>%
    add_recipe(rec) %>%
    add_model(xgb_spec)
  
  #Tune hyperparameters using season-grouped CV 
  tuned_res <- tune_grid(
    wf,
    resamples = season_folds,
    grid  = xgb_grid,
    metrics = eval_metrics,
    control = control_grid(verbose = TRUE)
  )
  
  best_params <- select_best(tuned_res, metric = "mn_log_loss")
  
  #Fit model on all train data (03-21 seasons) and eval on test data (22-25 seasons)
  final_wf  <- finalize_workflow(wf, best_params)
  final_fit <- fit(final_wf, data = train_data)
  
  preds <- bind_cols(
    test_data %>% select(Season, y),
    predict(final_fit, new_data = test_data, type = "class"),
    predict(final_fit, new_data = test_data, type = "prob")
  )
  
  test_scores <- eval_metrics(preds, truth = y, .pred_1, estimate = .pred_class) %>%
    mutate(Model = "XGBoost", Subset = subset_name) %>%
    select(Model, Subset, .metric, .estimate)
  
  list(
    metrics = test_scores,
    best_params = best_params,
    fitted_wf = final_fit
  )
}

#hypothesis tests
res_offense  <- fit_xgb_subset("^diff_off_", "Offense Only")
res_defense  <- fit_xgb_subset("^diff_def_", "Defense Only")
res_combined <- fit_xgb_subset("^diff_(off|def)_", "Combined")

#compare results
results_table <- bind_rows(
  res_offense$metrics,
  res_defense$metrics,
  res_combined$metrics
) %>%
  pivot_wider(names_from = .metric, values_from = .estimate)

cat("\n--- 2022-2025 Test Set Performance (XGBoost) ---\n")
print(results_table)

# Extract gain-based feature importance from the final combined XGBoost fit
xgb_booster <- extract_fit_engine(res_combined$fitted_wf)
importance_tbl <- xgb.importance(model = xgb_booster)
cat("\n--- Top Predictors by Gain (Combined XGBoost) ---\n")
print(importance_tbl)