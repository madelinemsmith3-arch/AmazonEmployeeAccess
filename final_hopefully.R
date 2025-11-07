library(tidymodels)
library(vroom)

install.packages("embed")
library(themis)
install.packages("xgboost")
install.packages("stacks")
library(stacks)





############################################################  0.86186

# --- 1️⃣ Load and prepare data ---
ama_train <- vroom("./train2.csv")
ama_test  <- vroom("./test2.csv")

ama_train <- ama_train %>%
  mutate(ACTION = as.factor(ACTION))

# --- 2️⃣ Define the model (fixed parameters) ---
my_mod <- rand_forest(
  mtry = 1,        # fixed mtry
  min_n = 10,      # fixed min_n
  trees = 100
) %>%
  set_engine("ranger", importance = "impurity") %>%
  set_mode("classification")

# --- 3️⃣ Define the recipe ---
my_recipe <- recipe(ACTION ~ ., data = ama_train) %>%
  # Encode categorical variables (good for mixed predictors)
  step_lencode_glm(all_nominal_predictors(), outcome = "ACTION") %>%
  # Normalize numeric predictors (helps GLM encoding stability)
  step_normalize(all_numeric_predictors()) %>%
  # Remove zero-variance predictors
  step_zv(all_predictors())

# ✅ You can keep encoding; random forests can handle numeric encodings just fine.
# ❌ No need to mutate numeric predictors into factors.

# --- 4️⃣ Build workflow ---
amazon_workflow <- workflow() %>%
  add_recipe(my_recipe) %>%
  add_model(my_mod)

# --- 5️⃣ Fit directly (no tuning) ---
final_wf <- amazon_workflow %>%
  fit(data = ama_train)

# --- 6️⃣ Predict on test data ---
amazon_predictions <- final_wf %>%
  predict(new_data = ama_test, type = "prob")

# --- 7️⃣ Prepare submission ---
kaggle_submission <- ama_test %>%
  bind_cols(amazon_predictions) %>%
  select(id, .pred_1) %>%
  rename(ACTION = .pred_1)

vroom_write(kaggle_submission, "./forests_new.csv", delim = ",")



###################################################################### 0.84907


my_mod <- boost_tree(
  trees = 1000,
  learn_rate = 0.05,
  tree_depth = 6,
  min_n = 10,
  loss_reduction = 0.01
) %>%
  set_engine("xgboost") %>%
  set_mode("classification")


my_recipe <- recipe(ACTION ~ ., data = ama_train) %>%
  step_lencode_glm(all_nominal_predictors(), outcome = "ACTION") %>%
  step_normalize(all_numeric_predictors()) %>%
  step_zv(all_predictors()) %>%
  step_smote(ACTION, neighbors = 5)


# --- 4️⃣ Build workflow ---
amazon_workflow <- workflow() %>%
  add_recipe(my_recipe) %>%
  add_model(my_mod)

# --- 5️⃣ Fit directly (no tuning) ---
final_wf <- amazon_workflow %>%
  fit(data = ama_train)

# --- 6️⃣ Predict on test data ---
amazon_predictions <- final_wf %>%
  predict(new_data = ama_test, type = "prob")

# --- 7️⃣ Prepare submission ---
kaggle_submission <- ama_test %>%
  bind_cols(amazon_predictions) %>%
  select(id, .pred_1) %>%
  rename(ACTION = .pred_1)

vroom_write(kaggle_submission, "./forests_new1.csv", delim = ",")


#################################################################### 0.87849


class_counts <- table(ama_train$ACTION)
class_weights <- 1 / class_counts
class_weights <- class_weights / sum(class_weights)  # normalize so they sum to 1

my_mod <- rand_forest(
  mtry = 3,
  min_n = 5,
  trees = 800
) %>%
  set_engine("ranger",
             importance = "impurity",
             class.weights = as.numeric(class_weights)) %>%
  set_mode("classification")

my_recipe <- recipe(ACTION ~ ., data = ama_train) %>%
  step_lencode_glm(all_nominal_predictors(), outcome = "ACTION") %>%
  step_normalize(all_numeric_predictors()) %>%
  step_zv(all_predictors())

amazon_workflow <- workflow() %>%
  add_recipe(my_recipe) %>%
  add_model(my_mod)

final_wf <- amazon_workflow %>%
  fit(data = ama_train)

amazon_predictions <- final_wf %>%
  predict(new_data = ama_test, type = "prob")

kaggle_submission <- ama_test %>%
  bind_cols(amazon_predictions) %>%
  select(id, .pred_1) %>%
  rename(ACTION = .pred_1)

vroom_write(kaggle_submission, "./forests2.csv", delim = ",")

################################################################# 0.87957

class_counts <- table(ama_train$ACTION)
class_weights <- 1 / class_counts
class_weights <- class_weights / sum(class_weights)  # normalize so they sum to 1

my_mod <- rand_forest(
  mtry = 4,
  min_n = 5,
  trees = 1200
) %>%
  set_engine("ranger",
             importance = "impurity",
             class.weights = as.numeric(class_weights)) %>%
  set_mode("classification")

my_recipe <- recipe(ACTION ~ ., data = ama_train) %>%
  step_lencode_glm(all_nominal_predictors(), outcome = "ACTION") %>%
  step_normalize(all_numeric_predictors()) %>%
  step_zv(all_predictors())

amazon_workflow <- workflow() %>%
  add_recipe(my_recipe) %>%
  add_model(my_mod)

final_wf <- amazon_workflow %>%
  fit(data = ama_train)

amazon_predictions <- final_wf %>%
  predict(new_data = ama_test, type = "prob")

kaggle_submission <- ama_test %>%
  bind_cols(amazon_predictions) %>%
  select(id, .pred_1) %>%
  rename(ACTION = .pred_1)

vroom_write(kaggle_submission, "./forests3.csv", delim = ",")
################################################################ 0.87944

class_counts <- table(ama_train$ACTION)
class_weights <- 1 / class_counts
class_weights <- class_weights / sum(class_weights)  # normalize so they sum to 1

my_mod <- rand_forest(
  mtry = 4,
  min_n = 5,
  trees = 1500
) %>%
  set_engine("ranger",
             importance = "impurity",
             class.weights = as.numeric(class_weights)) %>%
  set_mode("classification")

my_recipe <- recipe(ACTION ~ ., data = ama_train) %>%
  step_lencode_glm(all_nominal_predictors(), outcome = "ACTION") %>%
  step_normalize(all_numeric_predictors()) %>%
  step_zv(all_predictors())

amazon_workflow <- workflow() %>%
  add_recipe(my_recipe) %>%
  add_model(my_mod)

final_wf <- amazon_workflow %>%
  fit(data = ama_train)

amazon_predictions <- final_wf %>%
  predict(new_data = ama_test, type = "prob")

kaggle_submission <- ama_test %>%
  bind_cols(amazon_predictions) %>%
  select(id, .pred_1) %>%
  rename(ACTION = .pred_1)

vroom_write(kaggle_submission, "./forests4.csv", delim = ",")

####################################################################### 0.87929

class_counts <- table(ama_train$ACTION)
class_weights <- 1 / class_counts
class_weights <- class_weights / sum(class_weights)  # normalize so they sum to 1

my_mod <- rand_forest(
  mtry = 4,
  min_n = 5,
  trees = 1200
) %>%
  set_engine("ranger",
             importance = "impurity",
             class.weights = as.numeric(class_weights)) %>%
  set_mode("classification")

my_recipe <- recipe(ACTION ~ ., data = ama_train) %>%
  step_other(all_nominal_predictors(), threshold = 0.02) %>%
  step_dummy(all_nominal_predictors()) %>%
  step_normalize(all_numeric_predictors()) %>%
  step_zv(all_predictors())

amazon_workflow <- workflow() %>%
  add_recipe(my_recipe) %>%
  add_model(my_mod)

final_wf <- amazon_workflow %>%
  fit(data = ama_train)

amazon_predictions <- final_wf %>%
  predict(new_data = ama_test, type = "prob")

kaggle_submission <- ama_test %>%
  bind_cols(amazon_predictions) %>%
  select(id, .pred_1) %>%
  rename(ACTION = .pred_1)

vroom_write(kaggle_submission, "./forests5.csv", delim = ",")

##################################################################### 0.87372
# combine random forests and svm rbf

class_counts <- table(ama_train$ACTION)
class_weights <- 1 / class_counts
class_weights <- class_weights / sum(class_weights)  # normalize so they sum to 1

my_mod <- rand_forest(
  mtry = 4,
  min_n = 5,
  trees = 1500
) %>%
  set_engine("ranger",
             importance = "impurity",
             class.weights = as.numeric(class_weights)) %>%
  set_mode("classification")

my_recipe <- recipe(ACTION ~ ., data = ama_train) %>%
  step_lencode_glm(all_nominal_predictors(), outcome = "ACTION") %>%
  step_normalize(all_numeric_predictors()) %>%
  step_zv(all_predictors())

amazon_workflow <- workflow() %>%
  add_recipe(my_recipe) %>%
  add_model(my_mod)

final_rf <- amazon_workflow %>%
  fit(data = ama_train)

svm_mod <- svm_rbf(rbf_sigma = 0.177, cost = 0.00316) %>%
  set_engine("kernlab") %>%
  set_mode("classification")

svm_wf <- workflow() %>%
  add_recipe(my_recipe) %>%   # use the exact same recipe!
  add_model(svm_mod)

final_svm <- svm_wf %>%
  fit(data = ama_train)

# --- 3️⃣ Predict probabilities for both models
rf_preds <- predict(final_rf, new_data = ama_test, type = "prob") %>%
  rename(rf_pred = .pred_1)

svm_preds <- predict(final_svm, new_data = ama_test, type = "prob") %>%
  rename(svm_pred = .pred_1)

# --- 4️⃣ Combine by averaging probabilities
combo_preds <- bind_cols(ama_test, rf_preds, svm_preds) %>%
  mutate(ACTION = (rf_pred + svm_pred) / 2)

# --- 5️⃣ Save Kaggle submission
kaggle_submission <- combo_preds %>%
  select(id, ACTION)

vroom_write(kaggle_submission, "./rf_svm_blend.csv", delim = ",")


###################################################################### 0.75734
class_counts <- table(ama_train$ACTION)
class_weights <- 1 / sqrt(class_counts)
class_weights <- class_weights / sum(class_weights)

my_mod <- rand_forest(
  mtry = 4,
  min_n = 5,
  trees = 1200
) %>%
  set_engine("ranger",
             importance = "impurity",
             class.weights = as.numeric(class_weights)) %>%
  set_mode("classification")

my_recipe <- recipe(ACTION ~ ., data = ama_train) %>%
  step_lencode_glm(all_nominal_predictors(), outcome = "ACTION") %>%
  step_normalize(all_numeric_predictors()) %>%
  step_zv(all_predictors()) %>%
  step_pca(all_predictors(), threshold = 0.95)


amazon_workflow <- workflow() %>%
  add_recipe(my_recipe) %>%
  add_model(my_mod)

final_wf <- amazon_workflow %>%
  fit(data = ama_train)

amazon_predictions <- final_wf %>%
  predict(new_data = ama_test, type = "prob")

kaggle_submission <- ama_test %>%
  bind_cols(amazon_predictions) %>%
  select(id, .pred_1) %>%
  rename(ACTION = .pred_1)

vroom_write(kaggle_submission, "./forests5.csv", delim = ",")

########################################################################

## FINAL
# ==============================================================================
# ========================== Classification Trees ==============================
# ==============================================================================
library(vroom)
library(tidymodels)
library(embed)
library(workflows)
library(kernlab)
library(themis)
library(lme4)
# -----------------------------------------------------------------------------
# Read in data sets
# -----------------------------------------------------------------------------

train <- vroom("./train2.csv") 
test <- vroom("./test2.csv")

train$ACTION <- as.factor(train$ACTION)
# -----------------------------------------------------------------------------
# Feature engineering
# -----------------------------------------------------------------------------
my_recipe <- recipe(ACTION ~ ., data = train) %>%
  step_mutate_at(all_predictors(), fn=factor) %>%
  step_lencode_mixed(all_factor_predictors(), outcome = vars(ACTION)) %>%
  step_zv(all_predictors()) %>%
  step_normalize(all_numeric_predictors()) 

prepped <- prep(my_recipe, verbose = TRUE)
new_data <- bake(prepped, new_data = NULL)


# -----------------------------------------------------------------------------
# Define model
# -----------------------------------------------------------------------------
my_mod <- rand_forest(mtry  = 1, min_n = 10,trees = 500) %>%
  set_engine("ranger") %>%
  set_mode("classification")

# Workflow
wf <- workflow() %>%
  add_recipe(my_recipe) %>%
  add_model(my_mod) %>%
  fit(data=train)


# Now you can predict on the test data
preds <- predict(wf, new_data = test, type = "prob")

head(preds)


# -----------------------------------------------------------------------------
# Kaggle Submission
# -----------------------------------------------------------------------------
final <- preds %>% dplyr::select(.pred_1)
colnames(final)[1] <- "ACTION"

kaggle_submission <- dplyr::bind_cols(final, dplyr::select(test, id)) %>%
  dplyr::select(id, ACTION)

# Write to CSV
vroom_write(kaggle_submission, file = "./rand.forest.csv", delim = ",")



