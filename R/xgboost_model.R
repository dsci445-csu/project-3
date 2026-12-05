library(tidyverse)
library(xgboost)
library(ggthemes)

matchups   <- readRDS("cleaned_data/matchups.rds")
train_data <- matchups %>% filter(Season <= 2021)
test_data  <- matchups %>% filter(Season >= 2022)

# 5-fold CV grouped by season (matches KNN seed & split)
set.seed(42)
seasons    <- unique(train_data$Season)
fold_map   <- tibble(Season = seasons, fold = sample(rep(1:5, length.out = length(seasons))))
fold_ids   <- train_data %>% left_join(fold_map, by = "Season") %>% pull(fold)
folds_list <- split(seq_len(nrow(train_data)), fold_ids)

# Helper for exact ROC-AUC without extra packages
calc_auc <- function(y, probs) {
  n1 <- sum(y == 1)
  n0 <- sum(y == 0)
  (sum(rank(probs)[y == 1]) - n1 * (n1 + 1) / 2) / (n1 * n0)
}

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
    Model         = subset_name,
    Best_Trees    = best_row$trees,
    Best_Depth    = as.integer(str_extract(best_row$tree_depth, "\\d+")),
    Test_Accuracy = round(mean((probs >= 0.5) == test_data$y), 3),
    Test_Brier    = round(mean((probs - test_data$y)^2), 3),
    Test_LogLoss  = round(-mean(test_data$y * log(p_clip) + (1 - test_data$y) * log(1 - p_clip)), 3),
    Test_AUC      = round(calc_auc(test_data$y, probs), 3)
  )
  
  # Store ROC curve points to match teammate's ROC plot
  roc_df <- tibble(Model = subset_name, y = test_data$y, prob = probs) %>%
    arrange(desc(prob)) %>%
    mutate(
      TPR = cumsum(y == 1) / sum(y == 1),
      FPR = cumsum(y == 0) / sum(y == 0)
    )
  
  list(metrics = metrics, roc = roc_df, cv_results = cv_df, model = final_model)
}

# Offense Only & Defense Only stay seed-free; All Features includes diff_seed to match KNN
res_offense  <- fit_xgb_subset("^diff_off_", "XGBoost: Offense Only")
res_defense  <- fit_xgb_subset("^diff_def_", "XGBoost: Defense Only")
res_combined <- fit_xgb_subset("^diff_",     "XGBoost: All Features (Off + Def + Seed)")

xgb_comparison <- bind_rows(res_offense$metrics, res_defense$metrics, res_combined$metrics)
print(xgb_comparison)

# Matching Test Set ROC Curve plot (2022-2025)
roc_plot_df <- bind_rows(res_offense$roc, res_defense$roc, res_combined$roc) %>%
  left_join(xgb_comparison %>% select(Model, Test_AUC), by = "Model") %>%
  mutate(Label = paste0(Model, " (AUC = ", Test_AUC, ")"))

p_xgb_roc <- ggplot(roc_plot_df, aes(x = FPR, y = TPR, color = Label)) +
  geom_abline(slope = 1, intercept = 0, linetype = "dashed", color = "gray60") +
  geom_line(linewidth = 1) +
  labs(
    title    = "Test Set ROC Curves by Feature Set (2022–2025)",
    subtitle = "XGBoost: Offense vs. Defense vs. Combined Features",
    x        = "False Positive Rate (1 - Specificity)",
    y        = "True Positive Rate (Sensitivity)",
    color    = "Feature Set & AUC"
  ) +
  theme_solarized_2(light = FALSE) +
  scale_colour_solarized("blue")

print(p_xgb_roc)
ggsave("outputs/xgb_roc_curves.png", p_xgb_roc, width = 8, height = 5, dpi = 300)