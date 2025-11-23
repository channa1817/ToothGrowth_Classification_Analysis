# Load necessary libraries
library(datasets)
library(caret)    # For createDataPartition, confusionMatrix
library(e1071)    # For naiveBayes
library(class)    # For knn
library(rpart)    # For Decision Tree
library(rpart.plot) # For plotting the decision tree
library(nnet)     # For Neural Network (nnet)
library(ggplot2)  # For modern visualization

# --- Data Loading and Preparation ---

# Load the ToothGrowth dataset
data("ToothGrowth")

# Convert 'supp' column to factor (categorical target variable)
ToothGrowth$supp <- as.factor(ToothGrowth$supp)

# Separate features (len, dose) and target (supp)
features <- ToothGrowth[, c("dose", "len")]
target <- ToothGrowth$supp

# Split the data into training and testing sets
set.seed(123)
trainIndex <- createDataPartition(target, p = 0.7, list = FALSE)

# Original Data Split
trainData_orig <- ToothGrowth[trainIndex,]
testData_orig <- ToothGrowth[-trainIndex,]

# --- Data Normalization for Distance-Based and Neural Network Models ---

# Pre-process: Center and Scale the numeric features
preProcValues <- preProcess(trainData_orig[, c("dose", "len")], method = c("center", "scale"))

trainData_scaled <- predict(preProcValues, trainData_orig)
testData_scaled <- predict(preProcValues, testData_orig)

# Define accuracy function (though 'caret::confusionMatrix' provides more)
accuracy <- function(pred, actual) {
  mean(pred == actual)
}

# --- 1. K-Nearest Neighbors (KNN) ---
# NOTE: KNN MUST use the scaled data for fair distance calculation
knn_pred <- knn(train = trainData_scaled[, c("dose", "len")],
                test = testData_scaled[, c("dose", "len")],
                cl = trainData_scaled$supp, k = 3)
knn_acc <- accuracy(knn_pred, testData_scaled$supp)
knn_cm <- confusionMatrix(knn_pred, testData_scaled$supp)

# --- 2. Naive Bayes (NB) ---
# NB does not strictly require scaling, using original data is acceptable
nb_model <- naiveBayes(supp ~ dose + len, data = trainData_orig)
nb_pred <- predict(nb_model, testData_orig)
nb_acc <- accuracy(nb_pred, testData_orig$supp)
nb_cm <- confusionMatrix(nb_pred, testData_orig$supp)

# --- 3. Decision Tree (DT) ---
# DT is scale-invariant, using original data
tree_model <- rpart(supp ~ dose + len, data = trainData_orig, method = "class")
tree_pred <- predict(tree_model, testData_orig, type = "class")
tree_acc <- accuracy(tree_pred, testData_orig$supp)
tree_cm <- confusionMatrix(tree_pred, testData_orig$supp)

# Plot Decision Tree (Output suppressed in console, but will display in RStudio/Rmd)
rpart.plot(tree_model, main = "Decision Tree for ToothGrowth Dataset")

# --- 4. Neural Network (NN) ---
# NN uses scaled data for faster convergence and better training
nn_model <- nnet(supp ~ dose + len, data = trainData_scaled, size = 3, maxit = 100, trace = FALSE)

# Predict and ensure prediction levels match test data levels
nn_pred_raw <- predict(nn_model, testData_scaled, type = "class")
# Coerce to factor explicitly to avoid confusionMatrix errors due to missing levels
nn_pred <- factor(nn_pred_raw, levels = levels(testData_scaled$supp))

nn_acc <- accuracy(nn_pred, testData_scaled$supp)
nn_cm <- confusionMatrix(nn_pred, testData_scaled$supp)


# --- Display and Comparative Analysis ---

cat("--- Model Accuracy Summary ---\n")
cat("KNN Accuracy: ", round(knn_acc, 4), "\n")
cat("Naive Bayes Accuracy: ", round(nb_acc, 4), "\n")
cat("Decision Tree Accuracy: ", round(tree_acc, 4), "\n")
cat("Neural Network Accuracy: ", round(nn_acc, 4), "\n")
cat("\n")

# Comparative Analysis Data Frame
model_performance <- data.frame(
  Model = c("K-Nearest Neighbors", "Naive Bayes", "Decision Tree", "Neural Network"),
  Accuracy = c(knn_acc, nb_acc, tree_acc, nn_acc)
)
print(model_performance)

# Print Detailed Confusion Matrices
cat("\n--- Detailed Confusion Matrices and Statistics ---\n")
cat("\nKNN (k=3) Metrics:\n")
print(knn_cm)
cat("\nNaive Bayes Metrics:\n")
print(nb_cm)
cat("\nDecision Tree Metrics:\n")
print(tree_cm)
cat("\nNeural Network (Size 3) Metrics:\n")
print(nn_cm)

# --- Visualization with ggplot2 ---

# Prepare data for ggplot
plot_data <- data.frame(
  Model = c("KNN", "Naive Bayes", "Decision Tree", "Neural Network"),
  Accuracy = c(knn_acc, nb_acc, tree_acc, nn_acc)
)

# Create a bar plot using ggplot2 for a modern, report-ready chart
ggplot(plot_data, aes(x = reorder(Model, -Accuracy), y = Accuracy, fill = Model)) +
  geom_bar(stat = "identity") +
  geom_text(aes(label = round(Accuracy, 3)), vjust = -0.5, size = 4) +
  scale_fill_manual(values = c("KNN" = "red", "Naive Bayes" = "blue", 
                               "Decision Tree" = "green", "Neural Network" = "purple")) +
  ylim(0, 1) +
  labs(title = "Accuracy Comparison of Different Classification Models",
       x = "Model",
       y = "Accuracy") +
  theme_minimal() +
  theme(plot.title = element_text(hjust = 0.5),
        axis.text.x = element_text(angle = 45, hjust = 1))

# --- End of Script ---