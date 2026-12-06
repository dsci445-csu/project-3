library(tidyverse)
library(ggthemes)

# helper function that reads each .rds and standardizes column names
load_model_summary <- function(path) {
  df <- readRDS(path)
  
# fix LASSO's lowercase column names & add "LASSO: "
  if ("model" %in% names(df)) {
    df <- df %>%
      transmute(
        Model         = paste0("LASSO: ", model),
        Test_Accuracy = round(accuracy, 3),
        Test_Brier    = round(brier_score, 3),
        Test_LogLoss  = round(log_loss, 3),
        Test_AUC      = round(roc_auc, 3)
      )
  } else {
    df <- df %>%
      select(Model, Test_Accuracy, Test_Brier, Test_LogLoss, Test_AUC)
  }
  
  df
}

summary_files <- c(
  "outputs/knn_summary.rds",
  "outputs/lasso_summary.rds",
  "outputs/ridge_summary.rds",
  "outputs/xgb_summary.rds")

# here we just combine all models and rank best to worst by brier score (then log-loss)
all_models_comparison <- summary_files[file.exists(summary_files)] %>%
  map_dfr(load_model_summary) %>%
  separate_wider_delim(
    Model,
    delim = ": ",
    names = c("Algorithm", "Feature_Set"),
    cols_remove = FALSE,
    too_few = "align_start") %>%
  arrange(Test_Brier, Test_LogLoss) %>%
  mutate(Rank = row_number(), .before = 1)

print(all_models_comparison, n = Inf)

# this prints the single best model overall and best per metric
cat("\nBest Overall Model (Lowest Brier Score):", all_models_comparison$Model[1], "\n")

# save combined table to CSV for final report/slides
write_csv(all_models_comparison, "outputs/all_models_comparison.csv")

# side by side comparison as png (ranked best at top to worst at bottom)
plot_long <- all_models_comparison %>%
  select(Rank, Model, Test_Accuracy, Test_Brier, Test_LogLoss, Test_AUC) %>%
  mutate(Model_Label = paste0("#", Rank, "  ", Model)) %>%
  pivot_longer(
    cols = c(Test_Accuracy, Test_Brier, Test_LogLoss, Test_AUC),
    names_to = "Metric",
    values_to = "Value") %>%
  group_by(Metric) %>%
  mutate(
# scales 0-1 per column so higher = better (brighter color) across all 4 metrics
    Scaled = if_else(
      Metric %in% c("Test_Brier", "Test_LogLoss"),
      (max(Value) - Value) / (max(Value) - min(Value)),
      (Value - min(Value)) / (max(Value) - min(Value))),
    Is_Best = if_else(
      Metric %in% c("Test_Brier", "Test_LogLoss"),
      Value == min(Value),
      Value == max(Value)),
    Cell_Label = if_else(Is_Best, sprintf("%.3f *", Value), sprintf("%.3f", Value)),
    Metric = factor(
      Metric,
      levels = c("Test_Brier", "Test_LogLoss", "Test_AUC", "Test_Accuracy"),
      labels = c("Brier Score (low)", "Log-Loss (low)", "ROC-AUC (high)", "Accuracy (high)")
    )) %>%
  ungroup()

p_comparison <- ggplot(
  plot_long,
  aes(x = Metric, y = fct_reorder(Model_Label, -Rank), fill = Scaled)) +
  geom_tile(color = "#002B36", linewidth = 1.2) +
  geom_text(
    aes(label = Cell_Label, fontface = if_else(Is_Best, "bold", "plain")),
    color = "white",
    size = 3.8) +
  scale_fill_gradient(low = "#073642", high = "#2AA198", guide = "none") +
  scale_x_discrete(position = "top") +
  labs(
    title = "NCAA Tournament Model Comparison (2022–2025 Out-of-Sample Test Set)",
    subtitle = "Ranked #1 to #13 by Brier Score  | * indicates best score in each metric",
    x = NULL,
    y = NULL) +
  theme_solarized_2(light = FALSE) +
  theme(panel.grid = element_blank(),
    axis.text.x = element_text(face = "bold", size = 10, color = "#EEE8D5"),
    axis.text.y = element_text(face = "bold", size = 9.5, color = "#EEE8D5"),
    plot.title = element_text(face = "bold", size = 13),
    plot.subtitle = element_text(size = 9.5))

print(p_comparison)
ggsave("outputs/model_comparison_table.png", plot = p_comparison, width = 10, height = 6.5, dpi = 300)