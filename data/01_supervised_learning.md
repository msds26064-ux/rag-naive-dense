# Supervised Learning

Supervised learning is a branch of machine learning in which a model learns a mapping from inputs to outputs using labeled examples. Each training example consists of a feature vector and a target label. The goal is to generalize: to make accurate predictions on new, unseen data drawn from the same distribution.

There are two main families of supervised problems. Regression problems predict a continuous quantity, such as the price of a house or tomorrow's temperature. Classification problems predict a discrete category, such as whether an email is spam or which digit appears in an image.

Common regression algorithms include linear regression, ridge regression, lasso regression, and gradient-boosted regression trees. Linear regression fits a straight line (or hyperplane) by minimizing the sum of squared residuals, a method known as ordinary least squares. Ridge regression adds an L2 penalty on the coefficients, while lasso adds an L1 penalty, which can drive some coefficients exactly to zero and therefore performs feature selection.

Common classification algorithms include logistic regression, k-nearest neighbours, support vector machines, decision trees, random forests, and neural networks. Logistic regression models the probability of the positive class using the sigmoid function and is trained by maximizing the log-likelihood, which is equivalent to minimizing cross-entropy loss.

A typical supervised workflow splits the data into a training set, a validation set, and a test set. The model is fit on the training set, hyperparameters are tuned on the validation set, and the final, unbiased estimate of performance is measured once on the test set. When data is limited, k-fold cross-validation is used instead: the data is divided into k folds, and the model is trained k times, each time holding out a different fold for evaluation.
