library(tidyverse)
library(xgboost)

matchups   <- readRDS("cleaned_data/matchups.rds")
train_data <- matchups %>% filter(Season <= 2021)
test_data  <- matchups %>% filter(Season >= 2022)

# Season-grouped 5-fold CV 
set.seed(42)
seasons    <- unique(train_data$Season)
fold_map   <- tibble(Season = seasons, fold = sample(rep(1:5, length.out = length(seasons))))
fold_ids   <- train_data %>% left_join(fold_map, by = "Season") %>% pull(fold)
folds_list <- split(seq_len(nrow(train_data)), fold_ids)

fit_xgb_subset <- function(feature_regex, subset_name) {
  cat("Running:", subset_name, "...\n")
  cols <- names(train_data) %>% str_subset(feature_regex)
  
  dtrain <- xgb.DMatrix(data = as.matrix(train_data[, cols]), label = train_data$y)
  dtest  <- xgb.DMatrix(data = as.matrix(test_data[, cols]),  label = test_data$y)
  
  grid       <- expand_grid(trees = c(100, 400), tree_depth = c(2, 3))
  best_brier <- Inf
  best_row   <- grid[1, ]
  
  for (i in seq_len(nrow(grid))) {
    params <- list(
      objective        = "binary:logistic",
      max_depth        = grid$tree_depth[i],
      eta              = 0.03,
      min_child_weight = 10,
      nthread          = 1
    )
    
    oof_preds <- rep(NA_real_, nrow(train_data))
    for (f in seq_along(folds_list)) {
      val_idx <- folds_list[[f]]
      tr_idx  <- setdiff(seq_len(nrow(train_data)), val_idx)
      m <- xgb.train(
        params  = params,
        data    = xgb.DMatrix(as.matrix(train_data[tr_idx, cols]), label = train_data$y[tr_idx]),
        nrounds = grid$trees[i],
        verbose = 0
      )
      oof_preds[val_idx] <- predict(m, xgb.DMatrix(as.matrix(train_data[val_idx, cols])))
    }
    
    cv_brier <- mean((oof_preds - train_data$y)^2)
    if (cv_brier < best_brier) {
      best_brier <- cv_brier
      best_row   <- grid[i, ]
    }
  }
  
  final_model <- xgb.train(
    params = list(
      objective        = "binary:logistic",
      max_depth        = best_row$tree_depth,
      eta              = 0.03,
      min_child_weight = 10,
      nthread          = 1
    ),
    data    = dtrain,
    nrounds = best_row$trees,
    verbose = 0
  )
  
  probs  <- predict(final_model, dtest)
  p_clip <- pmin(pmax(probs, 1e-15), 1 - 1e-15)
  
  metrics <- tibble(
    Model       = "XGBoost",
    Subset      = subset_name,
    accuracy    = mean((probs >= 0.5) == test_data$y),
    brier_class = mean((probs - test_data$y)^2),
    mn_log_loss = -mean(test_data$y * log(p_clip) + (1 - test_data$y) * log(1 - p_clip))
  )
  
  list(metrics = metrics, best_params = best_row, model = final_model)
}

res_offense  <- fit_xgb_subset("^diff_off_", "Offense Only")
res_defense  <- fit_xgb_subset("^diff_def_", "Defense Only")
res_combined <- fit_xgb_subset("^diff_(off|def)_", "Combined")

results_table <- bind_rows(res_offense$metrics, res_defense$metrics, res_combined$metrics)
print(results_table)

importance_tbl <- xgb.importance(model = res_combined$model)
print(importance_tbl)