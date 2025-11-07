
##########################################################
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
library(themis)

# setwd("C:\\Users\\madel\\OneDrive\\Documents\\Stat 348\\AmazonEmployeeAccess")

# setwd("C:\\Users\\madel\\OneDrive\\Documents\\Stat 348\\AmazonEmployeeAccess")

##################################################################

# read in the data
ama_train <- vroom("./train2.csv")
ama_test <- vroom("./test2.csv")

ama_train <- ama_train %>%
  mutate(ACTION = as.factor(ACTION))

######################################################################
# IMBALANCED DATA
my_recipe <- recipe(ACTION ~ ., data = ama_train) %>%
  # Encode categorical variables first
  step_lencode_mixed(all_nominal_predictors(), outcome = vars(ACTION)) %>%
  # Normalize numeric predictors (helps SVM)
  step_normalize(all_numeric_predictors()) %>%
  step_zv(all_predictors()) %>%         # remove zero variance vars
  # Apply SMOTE to balance classes
  step_smote(ACTION, neighbors = 6)

prepped_recipe <- prep(my_recipe)
baked <- bake(prepped_recipe, new_data = ama_train)

svmrbf <- svm_rbf(rbf_sigma = 0.177, cost = 0.00316) %>%
  set_mode("classification") %>%
  set_engine("kernlab")


amazon_workflow <- workflow() %>%
  add_recipe(my_recipe) %>%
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

vroom_write(kaggle_submission, "./svm_smote.csv", delim = ",")


## RANDOM FOREST WITH THREE IN RECIPE, FACTORS, LENCODE, STEP NORMALIZE, 100 TREES, 5 FOLDS
# MORE TIMES DON'T SET SEED
# 0.885








################################################################
# SVM models
svmPoly <- svm_poly(
  degree = tune(),
  cost   = tune()
) %>%
  set_mode("classification") %>%
  set_engine("kernlab", maxiter = 50000)  # increase iterations to help convergence

my_recipe <- recipe(ACTION ~ ., data = ama_train) %>%
  step_other(all_nominal_predictors(), threshold = 0.1) %>%   # group rare categories
  step_dummy(all_nominal_predictors()) %>%                    # convert factors to dummies
  step_normalize(all_numeric_predictors()) %>%                # scale numeric predictors
  step_pca(all_predictors(), threshold = 0.85)                # optional: reduce dimensionality


amazon_workflow <- workflow() %>%
  add_recipe(my_recipe) %>%
  add_model(svmPoly)

tuning_grid <- grid_regular(
  degree(range = c(1, 3)),        # polynomial degree 1 to 3
  cost(range = c(-2, 2)),         # cost from 10^-2 to 10^2
  levels = 3
)


set.seed(123)
folds <- vfold_cv(ama_train, v = 5, repeats = 1)

CV_results <- amazon_workflow %>%
  tune_grid(
    resamples = folds,
    grid = tuning_grid,
    metrics = metric_set(roc_auc)
  )

bestTune <- CV_results %>%
  select_best(metric = "roc_auc")

final_wf <- amazon_workflow %>%
  finalize_workflow(bestTune) %>%
  fit(data=ama_train)

amazon_predictions <- final_wf %>%
  predict(new_data = ama_test, type='prob')

kaggle_submission <- amazon_predictions %>%
  bind_cols(., ama_test) %>%
  select(id, .pred_1) %>%
  rename(ACTION = .pred_1)

vroom_write(x = kaggle_submission, file = "./svm_penalized_log.csv", delim = ",")

############################################################################
svmLinear <- svm_linear(cost=tune()) %>% # set or tune
  set_mode("classification") %>%
  set_engine("kernlab")


amazon_workflow <- workflow() %>%
  add_recipe(my_recipe) %>%
  add_model(svmLinear)

tuning_grid <- grid_regular(cost(),
                            levels = 3) 

folds <- vfold_cv(ama_train, v = 5, repeats=1)

CV_results <- amazon_workflow %>%
  tune_grid(resamples=folds,
            grid=tuning_grid,
            metrics=metric_set(roc_auc))

bestTune <- CV_results %>%
  select_best(metric = "roc_auc")

final_wf <- amazon_workflow %>%
  finalize_workflow(bestTune) %>%
  fit(data=ama_train)

amazon_predictions <- final_wf %>%
  predict(new_data = ama_test, type='prob')

kaggle_submission <- amazon_predictions %>%
  bind_cols(., ama_test) %>%
  select(id, .pred_1) %>%
  rename(ACTION = .pred_1)

vroom_write(x = kaggle_submission, file = "./svm_penalized_log.csv", delim = ",")


#########################################################
svmRadial <- svm_rbf(rbf_sigma=tune(), cost=tune()) %>% # set or tune
  set_mode("classification") %>%
  set_engine("kernlab")

amazon_workflow <- workflow() %>%
  add_recipe(my_recipe) %>%
  add_model(svmRadial)

tuning_grid <- grid_regular(degree(),
                            cost(),
                            levels = 3) 

folds <- vfold_cv(ama_train, v = 5, repeats=1)

CV_results <- amazon_workflow %>%
  tune_grid(resamples=folds,
            grid=tuning_grid,
            metrics=metric_set(roc_auc))

bestTune <- CV_results %>%
  select_best(metric = "roc_auc")

final_wf <- amazon_workflow %>%
  finalize_workflow(bestTune) %>%
  fit(data=ama_train)

amazon_predictions <- final_wf %>%
  predict(new_data = ama_test, type='prob')

kaggle_submission <- amazon_predictions %>%
  bind_cols(., ama_test) %>%
  select(id, .pred_1) %>%
  rename(ACTION = .pred_1)

vroom_write(x = kaggle_submission, file = "./svm_penalized_log.csv", delim = ",")

###################################################







#################################################################
# PRINCIPAL COMPONENT DIMENSION REDUCTION

# logistic regression ########################################
my_recipe <- recipe(ACTION ~ ., data = ama_train) %>%
  step_mutate_at(all_numeric_predictors(), fn = factor) %>%
  step_other(all_nominal_predictors(), threshold = 0.1) %>%
  step_dummy(all_nominal_predictors()) %>%
  step_normalize(all_numeric_predictors()) %>%
  step_pca(all_predictors(), threshold = 0.85)


prep <- prep(my_recipe)
baked <- bake(prep, new_data = ama_train)

logRegModel <- logistic_reg() %>% #Type of model
  set_engine("glm")

logReg_wf <- workflow() %>%
  add_recipe(my_recipe) %>%
  add_model(logRegModel) %>%
  fit(data = ama_train)


amazon_predictions <- predict(logReg_wf,
                              new_data=ama_test,
                              type="prob")
names(ama_test)

kaggle_submission <- amazon_predictions %>%
  bind_cols(., ama_test) %>%
  select(id, .pred_1) %>%
  rename(ACTION = .pred_1)

vroom_write(x = kaggle_submission, file = "./dimension_logistic.csv", delim = ",")

# random trees ####################################
my_mod <- rand_forest(mtry=tune(),
                      min_n=tune(),
                      trees=100) %>%
  set_engine("ranger") %>%
  set_mode("classification")

my_recipe <- recipe(ACTION ~ ., data = ama_train) %>%
  step_mutate_at(all_numeric_predictors(), fn = factor) %>%
  step_other(all_nominal_predictors(), threshold = 0.1) %>%
  step_dummy(all_nominal_predictors()) %>%
  step_normalize(all_numeric_predictors()) %>%
  step_pca(all_predictors(), threshold = 0.85)



prep <- prep(my_recipe)
baked <- bake(prep, new_data = ama_train)

amazon_workflow <- workflow() %>%
  add_recipe(my_recipe) %>%
  add_model(my_mod)

final_mtry <- finalize_model(mtry(), baked, new_data = NULL)
# Number of predictors after preprocessing (minus the outcome column)
num_predictors <- ncol(baked) - 1

# Define your tuning grid safely
tuning_grid <- grid_regular(
  mtry(range = c(1, num_predictors)),
  min_n(),
  levels = 5
)


folds <- vfold_cv(ama_train, v = 5, repeats=1)

CV_results <- amazon_workflow %>%
  tune_grid(resamples=folds,
            grid=tuning_grid,
            metrics=metric_set(roc_auc))

bestTune <- CV_results %>%
  select_best(metric = "roc_auc")

final_wf <- amazon_workflow %>%
  finalize_workflow(bestTune) %>%
  fit(data=ama_train)

amazon_predictions <- final_wf %>%
  predict(new_data = ama_test, type='prob')

kaggle_submission <- amazon_predictions %>%
  bind_cols(., ama_test) %>%
  select(id, .pred_1) %>%
  rename(ACTION = .pred_1)

vroom_write(x = kaggle_submission, file = "./dimension_forests.csv", delim = ",")

# penalized regression #######################################################
my_mod <- logistic_reg(mixture=tune(), penalty=tune()) %>%
  set_engine("glmnet")

my_recipe <- recipe(ACTION ~ ., data = ama_train) %>%
  step_mutate_at(all_numeric_predictors(), fn = factor) %>%
  step_other(all_nominal_predictors(), threshold = 0.1) %>%
  step_dummy(all_nominal_predictors()) %>%
  step_normalize(all_numeric_predictors()) %>%
  step_pca(all_predictors(), threshold = 0.85)


prep <- prep(my_recipe)
baked <- bake(prep, new_data = ama_train)

amazon_workflow <- workflow() %>%
  add_recipe(my_recipe) %>%
  add_model(my_mod)

tuning_grid <- grid_regular(penalty(),
                            mixture(),
                            levels = 5) 

folds <- vfold_cv(ama_train, v = 5, repeats=1)

CV_results <- amazon_workflow %>%
  tune_grid(resamples=folds,
            grid=tuning_grid,
            metrics=metric_set(roc_auc))

bestTune <- CV_results %>%
  select_best(metric = "roc_auc")

final_wf <- amazon_workflow %>%
  finalize_workflow(bestTune) %>%
  fit(data=ama_train)

amazon_predictions <- final_wf %>%
  predict(new_data = ama_test, type='prob')

kaggle_submission <- amazon_predictions %>%
  bind_cols(., ama_test) %>%
  select(id, .pred_1) %>%
  rename(ACTION = .pred_1)

vroom_write(x = kaggle_submission, file = "./dimension_penalized_log.csv", delim = ",")







################################################################
# NUERAL NETWORKS

my_recipe <- recipe(ACTION ~ ., data = ama_train) %>%
  #step_mutate_at(all_numeric_predictors(), fn = factor) %>%
  step_other(all_nominal_predictors(), threshold = 0.1) %>%
  step_dummy(all_nominal_predictors()) %>%
  step_normalize(all_numeric_predictors()) %>%
  step_range(all_numeric_predictors(), min=0, max=1)

nn_model <- mlp(hidden_units = tune(),
                epochs = 50) %>%
  set_engine("keras") %>% 
  set_mode("classification")

nn_wf <- workflow() %>%
  add_recipe(my_recipe) %>%
  add_model(nn_model)

set.seed(123)
folds <- vfold_cv(ama_train, v = 5, repeats=1)


nn_tuneGrid <- grid_regular(
  hidden_units(range = c(1L, 17L)),
  levels = 5
)

tuned_nn <- nn_wf %>%
  tune_grid(resamples=folds,
            grid=nn_tuneGrid,
            metrics=metric_set(roc_auc, accuracy))

tuned_nn %>% 
  collect_metrics() %>%
  filter(.metric=="accuracy") %>%
  ggplot(aes(x=hidden_units, y=mean)) + geom_line()


bestTune <- tuned_nn %>%
  select_best(metric = "roc_auc")

final_wf <- nn_wf %>%
  finalize_workflow(bestTune) %>%
  fit(data=ama_train)

amazon_predictions <- final_wf %>%
  predict(new_data = ama_test, type='prob')

kaggle_submission <- amazon_predictions %>%
  bind_cols(., ama_test) %>%
  select(id, .pred_1) %>%
  rename(ACTION = .pred_1)

vroom_write(x = kaggle_submission, file = "./amazon_nnetworks.csv", delim = ",")

##############################################################
# NAIVE BAYES
## nb model3
nb_model <- naive_Bayes(Laplace=tune(), smoothness=tune()) %>%
  set_mode("classification") %>%
  set_engine("naivebayes") # install discrim library for the naiveb

## Tune smoothness and Laplace here

my_recipe <- recipe(ACTION ~ ., data = ama_train) %>%
  step_mutate_at(all_numeric_predictors(), fn = factor) %>%
  step_other(all_nominal_predictors(), threshold = 0.1) %>%
  step_dummy(all_nominal_predictors()) %>%
  step_normalize(all_numeric_predictors())

prep <- prep(my_recipe)
baked <- bake(prep, new_data = ama_train)

nb_wf <- workflow() %>%
  add_recipe(my_recipe) %>%
  add_model(nb_model)

tuning_grid <- grid_regular(Laplace(),
                            smoothness(),
                            levels = 5) 

folds <- vfold_cv(ama_train, v = 5, repeats=1)

CV_results <- nb_wf %>%
  tune_grid(resamples=folds,
            grid=tuning_grid,
            metrics=metric_set(roc_auc))

bestTune <- CV_results %>%
  select_best(metric = "roc_auc")

final_wf <- nb_wf %>%
  finalize_workflow(bestTune) %>%
  fit(data=ama_train)

amazon_predictions <- final_wf %>%
  predict(new_data = ama_test, type='prob')

kaggle_submission <- amazon_predictions %>%
  bind_cols(., ama_test) %>%
  select(id, .pred_1) %>%
  rename(ACTION = .pred_1)

vroom_write(x = kaggle_submission, file = "./amazon_naivebayes.csv", delim = ",")


##############################################################
# KNN

knn_model <- nearest_neighbor(neighbors=tune()) %>%
  set_mode("classification") %>%
  set_engine("kknn")


my_recipe <- recipe(ACTION ~ ., data = ama_train) %>%
  step_mutate_at(all_numeric_predictors(), fn = factor) %>%
  step_other(all_nominal_predictors(), threshold = 0.1) %>%
  step_dummy(all_nominal_predictors()) %>%
  step_normalize(all_numeric_predictors())


prep <- prep(my_recipe)
baked <- bake(prep, new_data = ama_train)


knn_wf <- workflow() %>%
  add_recipe(my_recipe) %>%
  add_model(knn_model)

tuning_grid <- grid_regular(neighbors(),
                            levels = 5) 

folds <- vfold_cv(ama_train, v = 5, repeats=1)

CV_results <- knn_wf %>%
  tune_grid(resamples=folds,
            grid=tuning_grid,
            metrics=metric_set(roc_auc))

bestTune <- CV_results %>%
  select_best(metric = "roc_auc")

final_wf <- knn_wf %>%
  finalize_workflow(bestTune) %>%
  fit(data=ama_train)

amazon_predictions <- final_wf %>%
  predict(new_data = ama_test, type='prob')

kaggle_submission <- amazon_predictions %>%
  bind_cols(., ama_test) %>%
  select(id, .pred_1) %>%
  rename(ACTION = .pred_1)

vroom_write(x = kaggle_submission, file = "./amazon_knn.csv", delim = ",")



############################################################
# RANDOM TREES AND FORESTS
my_mod <- rand_forest(mtry=1,
                      min_n=10,
                      trees=100) %>%
  set_engine("ranger") %>%
  set_mode("classification")

my_recipe <- recipe(ACTION ~ ., data = ama_train) %>%
  step_mutate_at(all_numeric_predictors(), fn=factor) %>%
  step_lencode_glm(all_nominal_predictors(), outcome = "ACTION") %>%
  step_normalize(all_nominal_predictors())

prep <- prep(my_recipe)
baked <- bake(prep, new_data = ama_train)

amazon_workflow <- workflow() %>%
  add_recipe(my_recipe) %>%
  add_model(my_mod)

folds <- vfold_cv(ama_train, v = 5, repeats=1)

CV_results <- amazon_workflow %>%
  tune_grid(resamples=folds,
            grid=tuning_grid,
            metrics=metric_set(roc_auc))

bestTune <- CV_results %>%
  select_best(metric = "roc_auc")

final_wf <- amazon_workflow %>%
  finalize_workflow(bestTune) %>%
  fit(data=ama_train)

amazon_predictions <- final_wf %>%
  predict(new_data = ama_test, type='prob')

kaggle_submission <- amazon_predictions %>%
  bind_cols(., ama_test) %>%
  select(id, .pred_1) %>%
  rename(ACTION = .pred_1)

vroom_write(x = kaggle_submission, file = "./amazon_forests.csv", delim = ",")
#########################################################
# PENALIZED LOGISITC REGRESSION
my_mod <- logistic_reg(mixture=tune(), penalty=tune()) %>%
  set_engine("glmnet")

my_recipe <- recipe(ACTION ~ ., data = ama_train) %>%
  step_mutate_at(all_numeric_predictors(), fn=factor) %>%
  step_other(all_nominal_predictors(), threshold = 0.1) %>%
  step_lencode_glm(all_nominal_predictors(), outcome = "ACTION") %>%
  step_normalize(all_nominal_predictors())


prep <- prep(my_recipe)
baked <- bake(prep, new_data = ama_train)

amazon_workflow <- workflow() %>%
add_recipe(my_recipe) %>%
add_model(my_mod)

tuning_grid <- grid_regular(penalty(),
                            mixture(),
                            levels = 5) 

folds <- vfold_cv(ama_train, v = 5, repeats=1)

CV_results <- amazon_workflow %>%
tune_grid(resamples=folds,
          grid=tuning_grid,
          metrics=metric_set(roc_auc))

bestTune <- CV_results %>%
  select_best(metric = "roc_auc")

final_wf <- amazon_workflow %>%
  finalize_workflow(bestTune) %>%
  fit(data=ama_train)

amazon_predictions <- final_wf %>%
  predict(new_data = ama_test, type='prob')

kaggle_submission <- amazon_predictions %>%
  bind_cols(., ama_test) %>%
  select(id, .pred_1) %>%
  rename(ACTION = .pred_1)

vroom_write(x = kaggle_submission, file = "./amazon_penalized_log.csv", delim = ",")

############################################################
# LOGISTIC

# recipe

my_recipe <- recipe(ACTION ~ ., data = ama_train) %>%
  step_mutate_at(all_numeric_predictors(), fn=factor) %>%
  step_other(all_nominal_predictors(), threshold = 0.001) %>%
  step_dummy(all_nominal_predictors())
  step_normalize(all_nominal_predictors())


prep <- prep(my_recipe)
baked <- bake(prep, new_data = ama_train)
ncol(baked)

#############################################################################
# model and workflow

logRegModel <- logistic_reg() %>% #Type of model
  set_engine("glm")

logReg_wf <- workflow() %>%
  add_recipe(my_recipe) %>%
  add_model(logRegModel) %>%
  fit(data = ama_train)


#######################################################################
# predictions

amazon_predictions <- predict(logReg_wf,
                              new_data=ama_test,
                              type="prob")
names(ama_test)

####################################################################
# kaggle submission

kaggle_submission <- amazon_predictions %>%
  bind_cols(., ama_test) %>%
  select(id, .pred_1) %>%
  rename(ACTION = .pred_1)

## Write out the file
vroom_write(x = kaggle_submission, file = "./amazon_logistic.csv", delim = ",")

################################################################################
# NOTES

# CV metrics --> roc_auc as big as possible
# crank threshold for other to be 0.1 to make it faster
# best_tune slsect_best(metric = "roc_auc)


###############################################################################
#EDA
# ggplot(data=ama_train) + geom_mosaic(aes(x=product(ROLE_TITLE), fill=ACTION))
# names(ama_train)

###############################################################



# 1050 is the correct answer
