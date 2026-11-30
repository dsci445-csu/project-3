library(tidyverse)
library(tidymodels)

matchups <- readRDS("cleaned_data/matchups.rds")

ridgeData <- matchups %>%
  mutate(y = factor(y, levels = c(0, 1))) %>%
  select(Season, Team1, Team2, y, starts_with("diff_"))

ridgeTrain <- ridgeData %>% filter(Season <= 2021)
ridgeTest  <- ridgeData %>% filter(Season >= 2022)

dim(ridgeData)
c(nrow(ridgeTrain), nrow(ridgeTest))

ridgeRecipe <- recipe(y ~ ., data = ridgeTrain) %>%
  update_role(Season, Team1, Team2, new_role = "id") %>%
  step_normalize(all_numeric_predictors())

ridgeRecipe %>% prep() %>% bake(new_data = NULL) %>% head()

ridgeSpec <- logistic_reg(penalty = tune(), mixture = 0) %>%
  set_engine("glmnet")

ridgeWf <- workflow() %>%
  add_recipe(ridgeRecipe) %>%
  add_model(ridgeSpec)

ridgeWf

set.seed(42)

ridgeFolds <- vfold_cv(ridgeTrain, v = 10, strata = y)

ridgeGrid <- grid_regular(penalty(range = c(-4, 1)), levels = 50)

ridgeTune <- tune_grid(
  ridgeWf,
  resamples = ridgeFolds,
  grid      = ridgeGrid,
  metrics   = metric_set(brier_class, mn_log_loss, accuracy)
)

autoplot(ridgeTune)
show_best(ridgeTune, metric = "brier_class", n = 5)

# Fitting the final model

ridgeBest <- select_best(ridgeTune, metric = "brier_class")
ridgeBest

ridgeFinal <- ridgeWf %>%
  finalize_workflow(ridgeBest) %>%
  fit(data = ridgeTrain)

tidy(ridgeFinal)

ridgePreds <- augment(ridgeFinal, new_data = ridgeTest)

ridgePreds %>% brier_class(truth = y, .pred_0)
ridgePreds %>% mn_log_loss(truth = y, .pred_0)
ridgePreds %>% accuracy(truth = y, estimate = .pred_class)

seedBaseFit <- workflow() %>%
  add_formula(y ~ diff_seed) %>%
  add_model(logistic_reg()) %>%
  fit(data = ridgeTrain)

seedBasePreds <- augment(seedBaseFit, new_data = ridgeTest)

ridgeCompareMetrics <- metric_set(brier_class, mn_log_loss, accuracy)

bind_rows(
  seedBasePreds %>% mutate(model = "Seed only (baseline)"),
  ridgePreds    %>% mutate(model = "Ridge (16 stats)")
) %>%
  group_by(model) %>%
  ridgeCompareMetrics(truth = y, .pred_0, estimate = .pred_class) %>%
  select(model, .metric, .estimate) %>%
  pivot_wider(names_from = .metric, values_from = .estimate)

# - Ridge: 68.7% accuracy, Brier score 0.203
# - Seed only: 70.1% accuracy, Brier score 0.197
