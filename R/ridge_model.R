library(tidyverse)
library(tidymodels)

matchups <- readRDS("cleaned_data/matchups.rds")

# 1 Combined Model - All variables
ridgeCombinedData <- matchups %>%
  mutate(y = factor(y, levels = c(0, 1))) %>%
  select(Season, Team1, Team2, y, starts_with("diff_"))

ridgeCombinedTrain <- ridgeCombinedData %>% filter(Season <= 2021)
ridgeCombinedTest  <- ridgeCombinedData %>% filter(Season >= 2022)

ridgeCombinedRecipe <- recipe(y ~ ., data = ridgeCombinedTrain) %>%
  update_role(Season, Team1, Team2, new_role = "id") %>%
  step_normalize(all_numeric_predictors())

ridgeCombinedSpec <- logistic_reg(penalty = tune(), mixture = 0) %>%
  set_engine("glmnet")

ridgeCombinedWf <- workflow() %>%
  add_recipe(ridgeCombinedRecipe) %>%
  add_model(ridgeCombinedSpec)

set.seed(42)
ridgeCombinedFolds <- group_vfold_cv(ridgeCombinedTrain, group = Season, v = 5)
ridgeCombinedGrid  <- grid_regular(penalty(range = c(-4, 1)), levels = 50)

ridgeCombinedTune <- tune_grid(
  ridgeCombinedWf,
  resamples = ridgeCombinedFolds,
  grid      = ridgeCombinedGrid,
  metrics   = metric_set(brier_class, mn_log_loss, yardstick::accuracy, roc_auc)
)

ridgeCombinedBest <- select_best(ridgeCombinedTune, metric = "brier_class")
ridgeCombinedBest

ridgeCombinedFinal <- ridgeCombinedWf %>%
  finalize_workflow(ridgeCombinedBest) %>%
  fit(data = ridgeCombinedTrain)

ridgeCombinedPreds <- augment(ridgeCombinedFinal, new_data = ridgeCombinedTest)

ridgeCombinedPreds %>% accuracy(truth = y, estimate = .pred_class)
ridgeCombinedPreds %>% brier_class(truth = y, .pred_0)
ridgeCombinedPreds %>% mn_log_loss(truth = y, .pred_0)
ridgeCombinedPreds %>% roc_auc(truth = y, .pred_0)
# Combined: 16 predictors
# Test accuracy: 67.9%, Brier Score: 0.203, Test Log Loss: 0.592, AUC: 0.7483


# 2 Offense Only Model
ridgeOffData <- matchups %>%
  mutate(y = factor(y, levels = c(0, 1))) %>%
  select(Season, Team1, Team2, y, starts_with("diff_off_"))

ridgeOffTrain <- ridgeOffData %>% filter(Season <= 2021)
ridgeOffTest  <- ridgeOffData %>% filter(Season >= 2022)

ridgeOffRecipe <- recipe(y ~ ., data = ridgeOffTrain) %>%
  update_role(Season, Team1, Team2, new_role = "id") %>%
  step_normalize(all_numeric_predictors())

ridgeOffSpec <- logistic_reg(penalty = tune(), mixture = 0) %>%
  set_engine("glmnet")

ridgeOffWf <- workflow() %>%
  add_recipe(ridgeOffRecipe) %>%
  add_model(ridgeOffSpec)

set.seed(42)
ridgeOffFolds <- group_vfold_cv(ridgeOffTrain, group = Season, v = 5)
ridgeOffGrid  <- grid_regular(penalty(range = c(-4, 1)), levels = 50)

ridgeOffTune <- tune_grid(
  ridgeOffWf,
  resamples = ridgeOffFolds,
  grid      = ridgeOffGrid,
  metrics   = metric_set(brier_class, mn_log_loss, yardstick::accuracy, roc_auc)
)

ridgeOffBest <- select_best(ridgeOffTune, metric = "brier_class")
ridgeOffBest

ridgeOffFinal <- ridgeOffWf %>%
  finalize_workflow(ridgeOffBest) %>%
  fit(data = ridgeOffTrain)

ridgeOffPreds <- augment(ridgeOffFinal, new_data = ridgeOffTest)

ridgeOffPreds %>% accuracy(truth = y, estimate = .pred_class)
ridgeOffPreds %>% brier_class(truth = y, .pred_0)
ridgeOffPreds %>% mn_log_loss(truth = y, .pred_0)
ridgeOffPreds %>% roc_auc(truth = y, .pred_0)
# Offense: 8 predictors
# Test accuracy: 64.9%, Brier Score: 0.223, Test Log Loss: 0.637, AUC: 0.6884


# 3 Defense Only Model
ridgeDefData <- matchups %>%
  mutate(y = factor(y, levels = c(0, 1))) %>%
  select(Season, Team1, Team2, y, starts_with("diff_def_"))

ridgeDefTrain <- ridgeDefData %>% filter(Season <= 2021)
ridgeDefTest  <- ridgeDefData %>% filter(Season >= 2022)

ridgeDefRecipe <- recipe(y ~ ., data = ridgeDefTrain) %>%
  update_role(Season, Team1, Team2, new_role = "id") %>%
  step_normalize(all_numeric_predictors())

ridgeDefSpec <- logistic_reg(penalty = tune(), mixture = 0) %>%
  set_engine("glmnet")

ridgeDefWf <- workflow() %>%
  add_recipe(ridgeDefRecipe) %>%
  add_model(ridgeDefSpec)

set.seed(42)
ridgeDefFolds <- group_vfold_cv(ridgeDefTrain, group = Season, v = 5)
ridgeDefGrid  <- grid_regular(penalty(range = c(-4, 1)), levels = 50)

ridgeDefTune <- tune_grid(
  ridgeDefWf,
  resamples = ridgeDefFolds,
  grid      = ridgeDefGrid,
  metrics   = metric_set(brier_class, mn_log_loss, yardstick::accuracy, roc_auc)
)

ridgeDefBest <- select_best(ridgeDefTune, metric = "brier_class")
ridgeDefBest

ridgeDefFinal <- ridgeDefWf %>%
  finalize_workflow(ridgeDefBest) %>%
  fit(data = ridgeDefTrain)

ridgeDefPreds <- augment(ridgeDefFinal, new_data = ridgeDefTest)

ridgeDefPreds %>% accuracy(truth = y, estimate = .pred_class)
ridgeDefPreds %>% brier_class(truth = y, .pred_0)
ridgeDefPreds %>% mn_log_loss(truth = y, .pred_0)
ridgeDefPreds %>% roc_auc(truth = y, .pred_0)
# Defense: 7 predictors
# Test accuracy: 56.7%, Brier Score: 0.243, Test Log Loss: 0.678, AUC: 0.6221


# 4 ROC Curves plot
ridgeRocPlot <- bind_rows(
  ridgeCombinedPreds %>% roc_curve(truth = y, .pred_0) %>% mutate(Model = "Combined (Off + Def + Seed)"),
  ridgeOffPreds %>% roc_curve(truth = y, .pred_0) %>% mutate(Model = "Offense Only"),
  ridgeDefPreds %>% roc_curve(truth = y, .pred_0) %>% mutate(Model = "Defense Only")
) %>%
  ggplot(aes(x = 1 - specificity, y = sensitivity, color = Model)) +
  geom_line(linewidth = 1) +
  geom_abline(slope = 1, intercept = 0, linetype = "dashed", color = "gray50") +
  coord_equal() +
  labs(
    title = "Ridge Logistic Regression - ROC Curve",
    x = "1 - Specificity (False Positive Rate)",
    y = "Sensitivity (True Positive Rate)",
    color = NULL
  ) +
  theme_minimal()

ridgeRocPlot


# 5 Summary table
ridgeSummary <- function(preds, best, label) {
  tibble(
    Model         = label,
    Best_Lambda   = signif(best$penalty, 3),
    Test_Accuracy = round(preds %>% accuracy(truth = y, estimate = .pred_class) %>% pull(.estimate), 3),
    Test_Brier    = round(preds %>% brier_class(truth = y, .pred_0) %>% pull(.estimate), 3),
    Test_LogLoss  = round(preds %>% mn_log_loss(truth = y, .pred_0) %>% pull(.estimate), 3),
    Test_AUC      = round(preds %>% roc_auc(truth = y, .pred_0) %>% pull(.estimate), 3)
  )
}

ridge_comparison <- bind_rows(
  ridgeSummary(ridgeOffPreds,      ridgeOffBest,      "Ridge: Offense Only"),
  ridgeSummary(ridgeDefPreds,      ridgeDefBest,      "Ridge: Defense Only"),
  ridgeSummary(ridgeCombinedPreds, ridgeCombinedBest, "Ridge: All Features (Off + Def + Seed)")
)
print(ridge_comparison)


dir.create("outputs", showWarnings = FALSE, recursive = TRUE)
ggsave("outputs/ridge_roc_curves.png", ridgeRocPlot, width = 8, height = 5, dpi = 300)
