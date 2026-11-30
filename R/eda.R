library(tidyverse)

dir.create("cleaned_data", showWarnings = FALSE, recursive = TRUE)
team_profiles <- readRDS("cleaned_data/team_profiles.rds")
matchups      <- readRDS("cleaned_data/matchups.rds")

dir.create("outputs/eda", showWarnings = FALSE, recursive = TRUE)
#data checks

cat("--- Matchups Dimensions & Target Balance ---\n")
print(dim(matchups))
print(table(matchups$y))
print(prop.table(table(matchups$y)))

cat("\n--- Missing Values in Modeling Features ---\n")
na_counts <- matchups %>%
  select(starts_with("diff_"), y) %>%
  summarise(across(everything(), ~ sum(is.na(.))))
print(na_counts)

#correlation heatmap

stat_cols <- c(
  "off_ppg", "off_fg_pct", "off_3p_pct", "off_ft_pct",
  "off_orb_pg", "off_ast_pg", "off_to_pg",
  "def_ppg", "def_fg_pct", "def_3p_pct", "def_drb_pg",
  "def_stl_pg", "def_blk_pg", "def_fto_pg", "def_pf_pg"
)

cor_long <- team_profiles %>%
  select(all_of(stat_cols)) %>%
  cor(use = "complete.obs") %>%
  as.data.frame() %>%
  rownames_to_column("Var1") %>%
  pivot_longer(-Var1, names_to = "Var2", values_to = "r") %>%
  mutate(
    Var1 = factor(Var1, levels = stat_cols),
    Var2 = factor(Var2, levels = rev(stat_cols))
  )

p_cor <- ggplot(cor_long, aes(x = Var1, y = Var2, fill = r)) +
  geom_tile(color = "white") +
  geom_text(aes(label = sprintf("%.2f", r)), size = 2.6) +
  scale_fill_gradient2(
    low = "#2b5c8f", mid = "white", high = "#b22222",
    midpoint = 0, limits = c(-1, 1), name = "Correlation (r)"
  ) +
  labs(
    title = "Correlation Matrix of Offensive & Defensive Stats",
    subtitle = "All D1 Seasons (2003-2025)",
    x = NULL, y = NULL
  ) +
  theme_minimal(base_size = 11) +
  theme(
    axis.text.x = element_text(angle = 45, hjust = 1),
    panel.grid = element_blank()
  )

print(p_cor)
ggsave("outputs/eda/1_feature_correlation_heatmap.png", p_cor, width = 10, height = 8, dpi = 300)

# ==============================================================================
# 4. TOURNAMENT QUALIFIERS VS. NON-QUALIFIERS (TEAM PROFILES)
# ==============================================================================
tourney_comp <- team_profiles %>%
  mutate(Status = if_else(!is.na(seed_num), "NCAA Tournament", "Non-Tournament")) %>%
  select(Status, all_of(stat_cols)) %>%
  pivot_longer(-Status, names_to = "Metric", values_to = "Value")

p_qual <- ggplot(tourney_comp, aes(x = Status, y = Value, fill = Status)) +
  geom_boxplot(alpha = 0.8, outlier.alpha = 0.2) +
  facet_wrap(~ Metric, scales = "free_y", ncol = 5) +
  scale_fill_manual(values = c("Non-Tournament" = "#95a5a6", "NCAA Tournament" = "#1f78b4")) +
  labs(
    title = "Regular-Season Stats: NCAA Tournament Teams vs. Non-Qualifiers",
    x = NULL, y = "Season Average"
  ) +
  theme_minimal(base_size = 10) +
  theme(
    legend.position = "none",
    axis.text.x = element_text(angle = 20, hjust = 1)
  )

print(p_qual)
ggsave("outputs/eda/2_tourney_vs_nontourney_boxplots.png", p_qual, width = 12, height = 7, dpi = 300)

# ==============================================================================
# 5. MATCHUP DIFFERENTIALS BY OUTCOME (TEAM 1 WIN VS. LOSS)
# ==============================================================================
# Check which Team1 - Team2 differentials separate y = 1 (Team1 Win) vs y = 0 (Team1 Loss)
diff_long <- matchups %>%
  mutate(Outcome = if_else(y == 1, "Team 1 Won (y = 1)", "Team 1 Lost (y = 0)")) %>%
  select(Outcome, starts_with("diff_off_"), starts_with("diff_def_")) %>%
  pivot_longer(-Outcome, names_to = "Differential", values_to = "Value")

p_diff <- ggplot(diff_long, aes(x = Value, fill = Outcome)) +
  geom_density(alpha = 0.5) +
  geom_vline(xintercept = 0, linetype = "dashed", color = "gray30") +
  facet_wrap(~ Differential, scales = "free", ncol = 5) +
  scale_fill_manual(values = c("Team 1 Lost (y = 0)" = "#d95f02", "Team 1 Won (y = 1)" = "#1b9e77")) +
  labs(
    title = "Distribution of Offensive & Defensive Differentials by Game Outcome",
    subtitle = "Team 1 minus Team 2 regular-season averages in NCAA Tournament matchups",
    x = "Differential (Team 1 - Team 2)", y = "Density", fill = NULL
  ) +
  theme_minimal(base_size = 10) +
  theme(legend.position = "top")

print(p_diff)
ggsave("outputs/eda/3_matchup_differentials_density.png", p_diff, width = 13, height = 7, dpi = 300)

#Feature separation, absolute mean difference between winners and losers
feature_ranking <- matchups %>%
  select(y, starts_with("diff_off_"), starts_with("diff_def_")) %>%
  mutate(across(-y, ~ as.numeric(scale(.)))) %>% # Standardize so stats are on equal footing
  group_by(y) %>%
  summarise(across(everything(), mean), .groups = "drop") %>%
  pivot_longer(-y, names_to = "Feature", values_to = "Mean_Z") %>%
  pivot_wider(names_from = y, values_from = Mean_Z, names_prefix = "y_") %>%
  mutate(
    Group = if_else(str_starts(Feature, "diff_off_"), "Offense", "Defense"),
    Gap = abs(y_1 - y_0)
  ) %>%
  arrange(desc(Gap))

cat("\n--- Standardized Mean Separation (Top Predictors Before Modeling) ---\n")
print(feature_ranking, n = Inf)

p_rank <- ggplot(feature_ranking, aes(x = reorder(Feature, Gap), y = Gap, fill = Group)) +
  geom_col() +
  coord_flip() +
  scale_fill_manual(values = c("Offense" = "#e7298a", "Defense" = "#7570b3")) +
  labs(
    title = "Standardized Difference Between Tournament Winners and Losers", #Larger gap indicates stronger univariate signal before Lasso selection
    x = NULL, y = "Absolute Standardized Mean Difference (|Z_win - Z_loss|)"
  ) +
  theme_minimal(base_size = 11)

print(p_rank)
ggsave("outputs/eda/4_univariate_signal_ranking.png", p_rank, width = 9, height = 6, dpi = 300)
