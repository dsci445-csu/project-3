library(tidyverse)
library(glmnet)
library(pROC)

full_clean_df <- matchups %>%
  filter(Season >= 2003, Season <= 2025)
multi_train_df <- full_clean_df %>% filter(Season >= 2003, Season <= 2021)
multi_test_df  <- full_clean_df %>% filter(Season >= 2022, Season <= 2025)
set.seed(42)
multi_train_seasons <- unique(multi_train_df$Season)
multi_fold_map <- tibble(
  Season = multi_train_seasons,
  foldid = sample(rep(1:10, length.out = length(multi_train_seasons)))
)
multi_foldid_train <- multi_train_df %>%
  left_join(multi_fold_map, by = "Season") %>%
  pull(foldid)

fit_eval_lasso <- function(cols, model_name, seed = 42) {
  set.seed(seed)
  
  tr_sub <- multi_train_df %>%
    select(y, all_of(cols)) %>%
    drop_na()
  te_sub <- multi_test_df %>%
    select(y, all_of(cols)) %>%
    drop_na()
  kept_idx <- complete.cases(multi_train_df %>% select(y, all_of(cols)))
  foldid_sub <- multi_foldid_train[kept_idx]
  x_tr <- tr_sub %>% select(all_of(cols)) %>% as.matrix()
  y_tr <- tr_sub$y
  x_te <- te_sub %>% select(all_of(cols)) %>% as.matrix()
  y_te <- te_sub$y
  
  cv_fit <- cv.glmnet(
    x = x_tr,
    y = y_tr,
    family = "binomial",
    alpha = 1,
    foldid = foldid_sub,
    type.measure = "deviance"
  )
  
  probs <- predict(cv_fit, newx = x_te, s = "lambda.min", type = "response") %>%
    as.vector()
  preds <- if_else(probs >= 0.5, 1L, 0L)
  acc <- mean(preds == y_te)
  ll  <- -mean(
    y_te * log(pmax(probs, 1e-15)) +
      (1 - y_te) * log(pmax(1 - probs, 1e-15))
  )
  brier <- mean((probs - y_te)^2)
  roc_obj <- roc(response = y_te, predictor = probs, quiet = TRUE)
  roc_auc <- as.numeric(auc(roc_obj))
  nonzero_coefs <- coef(cv_fit, s = "lambda.min") %>%
    as.matrix() %>%
    as_tibble(rownames = "term") %>%
    rename(estimate = 2) %>%
    filter(estimate != 0)
  
  tibble(
    model = model_name,
    n_features = length(cols),
    nonzero_terms = sum(nonzero_coefs$term != "(Intercept)"),
    accuracy = acc,
    log_loss = ll,
    brier_score = brier,
    roc_auc = roc_auc,
    fit = list(cv_fit),
    coefs = list(nonzero_coefs),
    test_y = list(y_te),
    test_probs = list(probs),
    roc_obj = list(roc_obj)
  )
}
off_cols       <- names(multi_train_df)[str_detect(names(multi_train_df), "^diff_off")]
def_cols       <- names(multi_train_df)[str_detect(names(multi_train_df), "^diff_def")]
seed_cols      <- names(multi_train_df)[str_detect(names(multi_train_df), "seed")]
combined_cols  <- union(off_cols, def_cols)
comb_seed_cols <- union(combined_cols, seed_cols)

model_specs <- tribble(
  ~model_name,         ~cols,
  "Offense Only",      off_cols,
  "Defense Only",      def_cols,
  "Combined",          combined_cols,
  "Combined + Seeded", comb_seed_cols
)
results_tbl <- model_specs %>%
  mutate(out = map2(cols, model_name, fit_eval_lasso)) %>%
  unnest(out)
metrics_summary <- results_tbl %>%
  select(model, n_features, nonzero_terms, accuracy, log_loss, brier_score, roc_auc) %>%
  arrange(log_loss)
metrics_summary

roc_df <- results_tbl %>%
  mutate(
    curve_data = map2(roc_obj, roc_auc, function(r, a) {
      tibble(
        fpr = 1 - r$specificities,
        tpr = r$sensitivities,
        auc_val = a
      )
    }),
    legend_label = sprintf("%s (AUC = %.3f)", model, roc_auc)
  ) %>%
  select(model, legend_label, curve_data) %>%
  unnest(curve_data)
roc_plot <- ggplot(roc_df, aes(x = fpr, y = tpr, color = legend_label)) +
  geom_abline(slope = 1, intercept = 0, color = "black") +
  geom_path(linewidth = 1.1) +
  coord_equal() +
  labs(
    title = "Test Set ROC Curves for 2022–2025 Seasons",
    x = "False Positive Rate",
    y = "True Positive Rate",
    color = "Model"
  ) +
  theme_grey()

print(roc_plot)

metrics_long <- metrics_summary %>%
  select(model, accuracy, log_loss, brier_score, roc_auc) %>%
  pivot_longer(
    cols = c(accuracy, log_loss, brier_score, roc_auc),
    names_to = "metric",
    values_to = "value"
  ) %>%
  mutate(
    metric = recode(
      metric,
      accuracy = "Accuracy (Higher = Better)",
      roc_auc = "ROC-AUC (Higher = Better)",
      log_loss = "Log Loss (Lower = Better)",
      brier_score = "Brier Score (Lower = Better)"
    ),
    model = fct_reorder(model, value, .fun = mean)
  )
metrics_plot <- ggplot(metrics_long, aes(x = model, y = value, fill = model)) +
  geom_col(show.legend = FALSE, width = 0.65) +
  geom_text(aes(label = sprintf("%.3f", value)), vjust = -0.35, size = 3.2) +
  facet_wrap(~ metric, scales = "free_y") +
  expand_limits(y = 0) +
  labs(
    title = "Model Performance Across Evaluation Metrics",
    x = NULL,
    y = "Score"
  ) +
  theme_grey() +
  theme(axis.text.x = element_text(angle = 20, hjust = 1))

print(metrics_plot)


