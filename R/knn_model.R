library(tidyverse)
library(tidymodels)
library(ggplot2)
library(ggthemes)

matchups <- readRDS("cleaned_data/matchups.rds")

knnData <- matchups %>%
  filter(Season >= 2003, Season <= 2025) %>%
  mutate(y = factor(y, levels = c(0, 1))) %>%
  select(Season, Team1, Team2, y, starts_with("diff_")) %>%
  drop_na()

knnTrain <- knnData %>% filter(Season <= 2021)
knnTest  <- knnData %>% filter(Season >= 2022)

# 5-fold CV split grouped by season

set.seed(42)
knnFolds <- group_vfold_cv(knnTrain, group = Season, v = 5)

# Tuning, fitting, and evaluating KNN 
fit_eval_knn_tm <- function(feature_prefix, model_label) {
  
  train_sub <- knnTrain %>% select(Season, Team1, Team2, y, starts_with(feature_prefix))
  test_sub  <- knnTest  %>% select(Season, Team1, Team2, y, starts_with(feature_prefix))
  
  knnRecipe <- recipe(y ~ ., data = train_sub) %>%
    update_role(Season, Team1, Team2, new_role = "id") %>%
    step_normalize(all_numeric_predictors())
  
  knnSpec <- nearest_neighbor(
    neighbors   = tune(),
    weight_func = "rectangular", # standard unweighted KNN here
    dist_power  = 2              # Euclidean distance here
  ) %>%
    set_engine("kknn") %>%
    set_mode("classification")
  
  knnWf <- workflow() %>%
    add_recipe(knnRecipe) %>%
    add_model(knnSpec)
  
  knnGrid <- tibble(neighbors = seq(3, 101, by = 2))
  
  knnTune <- tune_grid(
    knnWf,
    resamples = knnFolds,
    grid      = knnGrid,
    metrics   = metric_set(brier_class, mn_log_loss, yardstick::accuracy)
  )
  
# Brier score that helps find the best k
  
  knnBest <- select_best(knnTune, metric = "brier_class")
  
  knnFinal <- knnWf %>%
    finalize_workflow(knnBest) %>%
    fit(data = train_sub)
  
  knnPreds <- augment(knnFinal, new_data = test_sub)
  
  brier_val   <- knnPreds %>% brier_class(truth = y, .pred_0) %>% pull(.estimate)
  logloss_val <- knnPreds %>% mn_log_loss(truth = y, .pred_0) %>% pull(.estimate)
  acc_val     <- knnPreds %>% accuracy(truth = y, estimate = .pred_class) %>% pull(.estimate)
  auc_val     <- knnPreds %>% roc_auc(truth = y, .pred_0) %>% pull(.estimate)
  
  list(
    tune_results = knnTune,
    preds        = knnPreds %>% mutate(Model = model_label),
    summary = tibble(
      Model         = model_label,
      Best_k        = knnBest$neighbors,
      Test_Accuracy = round(acc_val, 3),
      Test_Brier    = round(brier_val, 3),
      Test_LogLoss  = round(logloss_val, 3),
      Test_AUC      = round(auc_val, 3)
    )
  )
}

# Run offense only, defense only, and all features together (offense, defense, and seed)
knn_off  <- fit_eval_knn_tm("diff_off_", "KNN: Offense Only")
knn_def  <- fit_eval_knn_tm("diff_def_", "KNN: Defense Only")
knn_full <- fit_eval_knn_tm("diff_",     "KNN: All Features (Off + Def + Seed)")

# Here I'm comparing all three of the models side by side
knn_comparison <- bind_rows(
  knn_off$summary,
  knn_def$summary,
  knn_full$summary
)
print(knn_comparison)

# Plotting CV brier score and accuracy across k for all three models
cv_plot_df <- bind_rows(
  collect_metrics(knn_off$tune_results)  %>% mutate(Model = "KNN: Offense Only"),
  collect_metrics(knn_def$tune_results)  %>% mutate(Model = "KNN: Defense Only"),
  collect_metrics(knn_full$tune_results) %>% mutate(Model = "KNN: All Features (Off + Def + Seed)")
) %>%
  filter(.metric %in% c("brier_class", "accuracy"))

p_knn_cv <- ggplot(cv_plot_df, aes(x = neighbors, y = mean, color = Model)) +
  geom_line(linewidth = 1) +
  geom_point(size = 1.8) +
  facet_wrap(~ .metric, scales = "free_y") +
  labs(
    title = "5-Fold CV Performance by Number of Neighbors (k) Grouped by Season",
    subtitle = "Offense vs. Defense vs. Combined Features (2003-2021)",
    x = "Number of Neighbors (k)",
    y = "Cross-Validated Estimate",
    color = "Feature Set") + theme_solarized_2(light=FALSE) + scale_colour_solarized('blue')

print(p_knn_cv)

# This is plotting the Test ROC curves with AUC in the legend for all three models
roc_plot_df <- bind_rows(
  knn_off$preds,
  knn_def$preds,
  knn_full$preds
) %>%
  left_join(
    knn_comparison %>% mutate(Model_Label = sprintf("%s (AUC = %.3f)", Model, Test_AUC)),
    by = "Model"
  ) %>%
  group_by(Model_Label) %>%
  roc_curve(truth = y, .pred_0)

p_knn_roc <- ggplot(roc_plot_df, aes(x = 1 - specificity, y = sensitivity, color = Model_Label)) +
  geom_line(linewidth = 1) +
  geom_abline(linetype = "dashed", color = "gray60") +
  coord_equal() +
  labs(
    title = "Test Set ROC Curves by Feature Set (2022-2025)",
    subtitle = "Offense vs. Defense vs. Combined Features at Optimal k",
    x = "False Positive Rate (1 - Specificity)",
    y = "True Positive Rate (Sensitivity)",
    color = "Feature Set & AUC"
  ) +
  theme_solarized_2(light = FALSE) +
  scale_colour_solarized("blue")

print(p_knn_roc)

# Conclusion:
# Offensive team outperforms defensive across every metric with
# (+8.6% accuracy, lower Brier score, and lower log loss). Defense Only
# performs close to random guessing on modern 2022-2025 tournament games. Combining offense,
# defense, and tournament seed produces the strongest KNN model (70.1% test accuracy).
# I added an AUC test. On the 2022–2025 test set, combining offense, defense, 
# and seed produces the best separation between winners and losers
# with an AUC of 0.734, outperforming offense alone (0.686) and defense alone (0.595).
