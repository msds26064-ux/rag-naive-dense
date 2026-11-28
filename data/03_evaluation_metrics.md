# Model Evaluation Metrics

Choosing the right evaluation metric depends on the problem type and on the cost of different kinds of mistakes.

For classification, accuracy is the fraction of predictions that are correct. Accuracy can be misleading on imbalanced datasets: if 99 percent of transactions are legitimate, a model that always predicts "legitimate" achieves 99 percent accuracy while catching no fraud at all.

The confusion matrix breaks predictions into true positives, false positives, true negatives and false negatives. Precision is true positives divided by all predicted positives; it answers "of the items the model flagged, how many were correct?" Recall, also called sensitivity, is true positives divided by all actual positives; it answers "of the real positives, how many did the model find?" The F1 score is the harmonic mean of precision and recall and is useful when a single balanced number is needed.

The ROC curve plots the true positive rate against the false positive rate at every classification threshold. The area under this curve, ROC-AUC, measures how well the model ranks positives above negatives; 0.5 is random guessing and 1.0 is perfect. For heavily imbalanced data, the precision-recall curve and its area (PR-AUC) are often more informative.

For regression, mean absolute error (MAE) is the average absolute difference between predictions and true values and is robust to outliers. Mean squared error (MSE) squares the differences, so it penalises large errors heavily; root mean squared error (RMSE) is its square root and is in the same units as the target. The coefficient of determination, R-squared, reports the proportion of variance in the target explained by the model.
