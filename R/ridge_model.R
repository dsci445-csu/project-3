library(tidyverse)
library(tidymodels)

matchups <- readRDS("matchups.rds")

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
  metrics   = metric_set(brier_class, mn_log_loss, accuracy)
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
# Combined: 16 predictors
# Test accuracy: 67.9%, Brier Score: 0.203, Test Log Loss: 0.592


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
  metrics   = metric_set(brier_class, mn_log_loss, accuracy)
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
# Offense: 8 predictors
# Test accuracy: 64.9%, Brier Score: 0.223, Test Log Loss: 0.637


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
  metrics   = metric_set(brier_class, mn_log_loss, accuracy)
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
# Defense: 7 predictors
# Test accuracy: 56.7%, Brier Score: 0.243, Test Log Loss: 0.678
