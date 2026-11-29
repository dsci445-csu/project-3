library(tidyverse)
library(glmnet)
matchups <- readRDS("cleaned_data/matchups.rds")

model_df<-matchups%>%
  select(Season, y, starts_with("diff_")) %>%
  drop_na()
x<-model_df %>%
  select(starts_with("diff_")) %>%
  as.matrix()


y<-model_df %>%
  select(starts_with("diff_")) %>%
  as.matrix()

set.seed(42)
seasons<-unique(model_df$Season)
fold_map<-tibble(
  Season = seasons,
  foldid = sample(rep(1:10,length.out = length(seasons)))
)
foldid<-model_df%>%
  left_join(fold_map, by="Season")%>%
  pull(foldid)



