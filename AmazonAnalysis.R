install.packages("ggmosaic")
install.packages("embed")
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
library(ggplot)
library(ggplot2)
library(ggmosaic)
library(embed)
library(recipes)

setwd("C:\\Users\\madel\\OneDrive\\Documents\\Stat 348\\AmazonEmployeeAccess")

# setwd("C:\\Users\\madel\\OneDrive\\Documents\\Stat 348\\AmazonEmployeeAccess")

##################################################################

# read in the data
ama_train <- vroom("train2.csv")
ama_train[] <- lapply(ama_train, function(x) if(is.numeric(x)) as.factor(x) else x)


ama_test <- vroom("test2.csv")

############################################################

#EDA
ggplot(data=ama_train) + geom_mosaic(aes(x=product(ROLE_TITLE), fill=ACTION))
names(ama_train)

###############################################################
# recipe

my_recipe <- recipe(ACTION ~., data=ama_train) %>%
  step_other(all_nominal_predictors(), -all_outcomes(), threshold = 0.001) %>%
  step_dummy(all_nominal_predictors(), -all_outcomes())


prep <- prep(my_recipe)
baked <- bake(prep, new_data = ama_train)

ncol(baked)






# 1050 is the correct answer
