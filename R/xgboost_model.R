library(tidyverse)
library(xgboost)
library(ggthemes)

matchups   <- readRDS("cleaned_data/matchups.rds")
train_data <- matchups %>% filter(Season <= 2021)
test_data  <- matchups %>% filter(Season >= 2022)

# 5-fold cv grouped by season
set.seed(42)
seasons    <- unique(train_data$Season)
fold_map   <- tibble(Season = seasons, fold = sample(rep(1:5, length.out = length(seasons))))
fold_ids   <- train_data %>% left_join(fold_map, by = "Season") %>% pull(fold)
folds_list <- split(seq_len(nrow(train_data)), fold_ids)

#tune trees and tree depth, then eval on 2022-2025 test games
fit_xgb_subset <- function(feature_regex, subset_name) {
  cols <- names(train_data) %>% str_subset(feature_regex)
  
  dtrain <- xgb.DMatrix(data = as.matrix(train_data[, cols]), label = train_data$y)
  dtest  <- xgb.DMatrix(data = as.matrix(test_data[, cols]),  label = test_data$y)
  
  grid       <- expand_grid(trees = c(100, 200, 300, 400), tree_depth = c(2, 3))
  cv_records <- list()
  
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
    
    cv_records[[i]] <- tibble(
      Model       = subset_name,
      trees       = grid$trees[i],
      tree_depth  = factor(paste0("Depth ", grid$tree_depth[i])),
      brier_class = mean((oof_preds - train_data$y)^2),
      accuracy    = mean((oof_preds >= 0.5) == train_data$y)
    )
  }
  
  cv_df    <- bind_rows(cv_records)
  best_row <- cv_df %>% slice_min(brier_class, n = 1, with_ties = FALSE)
  
  #final model on all training seasons
  final_model <- xgb.train(
    params = list(
      objective        = "binary:logistic",
      max_depth        = as.integer(str_extract(best_row$tree_depth, "\\d+")),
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
    accuracy    = round(mean((probs >= 0.5) == test_data$y), 3),
    brier_class = round(mean((probs - test_data$y)^2), 3),
    mn_log_loss = round(-mean(test_data$y * log(p_clip) + (1 - test_data$y) * log(1 - p_clip)), 3)
  )
  
  list(metrics = metrics, cv_results = cv_df, best_params = best_row, model = final_model)
}

#running offense only, defense only, and then combined
res_offense  <- fit_xgb_subset("^diff_off_", "XGBoost: Offense Only")
res_defense  <- fit_xgb_subset("^diff_def_", "XGBoost: Defense Only")
res_combined <- fit_xgb_subset("^diff_(off|def)_", "XGBoost: Combined")

results_table <- bind_rows(res_offense$metrics, res_defense$metrics, res_combined$metrics)
print(results_table)

importance_tbl <- xgb.importance(model = res_combined$model)
print(importance_tbl)

#save cv and feature importance plots

cv_plot_df <- bind_rows(
  res_offense$cv_results,
  res_defense$cv_results,
  res_combined$cv_results
) %>%
  pivot_longer(cols = c(brier_class, accuracy), names_to = ".metric", values_to = "mean")

p_xgb_cv <- ggplot(cv_plot_df, aes(x = trees, y = mean, color = Model, linetype = tree_depth)) +
  geom_line(linewidth = 1) +
  geom_point(size = 2) +
  facet_wrap(~ .metric, scales = "free_y") +
  labs(
    title    = "5-Fold CV Performance by Number of Trees and Depth",
    subtitle = "Offense vs. Defense vs. Combined Features (2003-2021)",
    x        = "Number of Trees",
    y        = "Cross-Validated Estimate",
    color    = "Feature Set",
    linetype = "Tree Depth"
  ) +
  theme_solarized_2(light = FALSE) +
  scale_colour_solarized("blue")

print(p_xgb_cv)
ggsave("outputs/xgb_cv_tuning.png", p_xgb_cv, width = 9, height = 5, dpi = 300)

p_xgb_imp <- importance_tbl %>%
  mutate(Group = if_else(str_starts(Feature, "diff_off_"), "Offense", "Defense")) %>%
  ggplot(aes(x = reorder(Feature, Gain), y = Gain, fill = Group)) +
  geom_col() +
  coord_flip() +
  labs(
    title    = "Combined XGBoost Feature Importance",
    subtitle = "Gain by Predictor (2003-2021 Training Set)",
    x        = NULL,
    y        = "Gain",
    fill     = "Category"
  ) +
  theme_solarized_2(light = FALSE) +
  scale_fill_solarized("blue")

print(p_xgb_imp)
ggsave("outputs/xgb_feature_importance.png", p_xgb_imp, width = 8, height = 5, dpi = 300)