# ---- HARD RESET RETICULATE PYTHON CONFIG ----

# Clear all Python-related env vars
Sys.unsetenv(c(
  "RETICULATE_PYTHON",
  "RETICULATE_PYTHON_FALLBACK",
  "PYTHONHOME",
  "PYTHONPATH"
))

# Clear out any cached reticulate data
unlink(
  c(
    "~/.local/share/r-miniconda",
    "~/.virtualenvs",
    Sys.getenv("R_USER_DATA_DIR"),
    Sys.getenv("R_USER_CACHE_DIR"),
    Sys.getenv("R_CACHE_DIR"),
    normalizePath(file.path(Sys.getenv("LOCALAPPDATA"), "R/cache/R/reticulate"), mustWork = FALSE),
    normalizePath(file.path(Sys.getenv("APPDATA"), "R/cache/R/reticulate"), mustWork = FALSE),
    "C:/Users/madel/AppData/Local/R/cache/R/reticulate"
  ),
  recursive = TRUE,
  force = TRUE
)

# Also remove miniconda if it's still there
unlink("C:/Users/madel/miniconda3", recursive = TRUE, force = TRUE)

# Restart R after this line!
message("\n✅ All reticulate and miniconda caches removed. Restart R NOW.\n")

library(reticulate)
Sys.setenv(RETICULATE_PYTHON = "C:/Renvs/r-tensorflow/Scripts/python.exe")
use_python("C:/Renvs/r-tensorflow/Scripts/python.exe", required = TRUE)
py_config()
##############################
library(tidyverse)
library(tidymodels)
library(vroom)

library(keras)

###########################################################
# read in the data
ama_train <- vroom("./train2.csv")
ama_test <- vroom("./test2.csv")

ama_train <- ama_train %>%
  mutate(ACTION = as.factor(ACTION))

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