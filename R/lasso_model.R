library(tidyverse)
library(glmnet)
matchups <- readRDS("cleaned_data/matchups.rds")

clean_df <- matchups %>%
  filter(Season >= 2003, Season <= 2025) %>%
  select(Season, y, starts_with("diff_")) %>%
  drop_na()
train_df <- clean_df %>% filter(Season >= 2003, Season <= 2021)
test_df  <- clean_df %>% filter(Season >= 2022, Season <= 2025)


x_train <- train_df %>% select(starts_with("diff_")) %>% as.matrix()
y_train <- train_df$y
x_test  <- test_df %>% select(starts_with("diff_")) %>% as.matrix()
y_test  <- test_df$y

set.seed(42)
train_seasons <- unique(train_df$Season)
fold_map <- tibble(
  Season = train_seasons,
  foldid = sample(rep(1:10, length.out = length(train_seasons)))
)
foldid_train <- train_df %>%
  left_join(fold_map, by = "Season") %>%
  pull(foldid)
cv_lasso_logit <- cv.glmnet(
  x = x_train,
  y = y_train,
  family = "binomial",
  alpha = 1,
  foldid = foldid_train,
  type.measure = "deviance"
)
coef_mat <- coef(cv_lasso_logit, s = "lambda.min") %>%
  as.matrix()
tibble(
  term = rownames(coef_mat),
  estimate = as.vector(coef_mat[, 1])
) %>%
  filter(estimate != 0)
test_probs <- predict(
  cv_lasso_logit,
  newx = x_test,
  s = "lambda.min",
  type = "response"
) %>%
  as.vector()



test_preds <- ifelse(test_probs >= 0.5, 1L, 0L)
test_results <- test_df %>%
  mutate(
    pred_prob = test_probs,
    pred_y    = test_preds,
    correct   = (pred_y == y)
  )
accuracy <- mean(test_results$correct)
log_loss <- -mean(
  y_test * log(pmax(test_probs, 1e-15)) +
    (1 - y_test) * log(pmax(1 - test_probs, 1e-15))
)
cat("2022-2025 Test Accuracy:", accuracy, "\n")
cat("2022-2025 Test Log-Loss:", log_loss)
coef_df <- tibble(
  term = rownames(coef_mat),
  estimate = as.vector(coef_mat[, 1])
) %>%
  filter(term != "(Intercept)", estimate != 0) %>%
  mutate(
    term = fct_reorder(term, estimate),
    direction = if_else(estimate > 0, "Increases Team1 Log-Odds", "Decreases Team1 Log-Odds")
  )
ggplot(coef_df, aes(x = estimate, y = term, fill = direction)) +
  geom_col() +
  geom_vline(xintercept = 0, color = "lightblue") +
  labs(
    title = "LASSO Using Logistic Regression Coefficients",
    subtitle = "Trained on 2003–2021 NCAA Basketball Tournament Matchups",
    x = "Coefficient Estimate Using Log-Odds per Unit Differential",
    y = NULL,
    fill = NULL
  ) +
  theme_gray()
cal_df <- test_results %>%
  mutate(
    prob_bin = ntile(pred_prob, 10)
  ) %>%
  group_by(prob_bin) %>%
  summarise(
    n_games      = n(),
    mean_pred    = mean(pred_prob),
    actual_rate  = mean(y),
    .groups = "drop"
  )

ggplot(cal_df, aes(x = mean_pred, y = actual_rate)) +
  geom_abline(slope = 1, intercept = 0, color = "darkgrey") +
  geom_line(color = "lightblue", linewidth = 1.5) +
  geom_point(aes(size = n_games), color = "black") +
  scale_x_continuous(limits = c(0, 1), labels = scales::percent) +
  scale_y_continuous(limits = c(0, 1), labels = scales::percent) +
  labs(
    title = "Model Calibration on 2022–2025 NCAA Basketball Tournament Games",
    subtitle = "(Points closer to the dashed line show better calibrated win probabilities)",
    x = "Mean Predicted Win Probability of Team1",
    y = "Actual Win Rate of Team1",
    size = "Games"
  ) +
  theme_gray()
