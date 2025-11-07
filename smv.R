library(tidyverse)
library(tidymodels)
library(vroom)
library(patchwork)
library(DataExplorer)
library(dplyr)
library(glmnet)
library(rpart)
library(ranger)
library(bonsai)
library(lightgbm)
library(agua)
library(ggplot2)
library(embed)
library(recipes)
library(discrim)
install.packages("themis")
library(themis)  

# setwd("C:\\Users\\madel\\OneDrive\\Documents\\Stat 348\\AmazonEmployeeAccess")

ama_train <- vroom("./train2.csv")
ama_test <- vroom("./test2.csv")

ama_train <- ama_train %>%
  mutate(ACTION = as.factor(ACTION))


svmrbf <- svm_rbf(rbf_sigma = 0.177, cost = 0.00316) %>%
  set_mode("classification") %>%
  set_engine("kernlab")

svmlinear <- svm_linear(cost = 0.0131) %>%
  set_mode("classification") %>%
  set_engine("kernlab")

amazon_recipe <- recipe(ACTION ~ ., data = ama_train) %>%
  step_mutate_at(all_numeric_predictors(), fn = factor) %>%
  step_lencode_mixed(all_nominal_predictors(), outcome = vars(ACTION)) %>%
  step_normalize(all_numeric_predictors()) %>%
  step_zv(all_predictors()) %>%
  step_pca(all_predictors(), threshold=0.99) %>%
  step_downsample(ACTION)


amazon_workflow <- workflow() %>%
  add_recipe(amazon_recipe) %>%
  add_model(svmrbf)

final_fit <- amazon_workflow %>%
  fit(data = ama_train)

# --- 5️⃣ Predict on test data ---
amazon_predictions <- predict(final_fit, new_data = ama_test, type = "prob")

# --- 6️⃣ Format Kaggle submission ---
kaggle_submission <- ama_test %>%
  bind_cols(amazon_predictions) %>%
  select(id, .pred_1) %>%
  rename(ACTION = .pred_1)

vroom_write(kaggle_submission, "./svm_fixed_rbf.csv", delim = ",")
