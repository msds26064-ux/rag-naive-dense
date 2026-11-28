# Bias, Variance and Overfitting

The bias-variance trade-off describes two competing sources of prediction error. Bias is the error that comes from overly simple assumptions in the model; a high-bias model underfits, missing real patterns in the data. Variance is the error that comes from sensitivity to small fluctuations in the training set; a high-variance model overfits, memorising noise instead of signal.

The expected test error of a model can be decomposed into three parts: squared bias, variance, and irreducible noise. Irreducible noise cannot be removed by any model because it comes from randomness inherent in the data itself.

Overfitting is usually detected by comparing training error with validation error. If training error is very low but validation error is much higher, the model is overfitting. If both errors are high, the model is underfitting.

Several techniques reduce overfitting. Regularization, such as L1 or L2 penalties, discourages large weights. Dropout randomly disables neurons during neural network training so the network cannot rely on any single unit. Early stopping halts training when validation loss stops improving. Collecting more training data and using data augmentation also reduce variance. For tree-based models, limiting maximum depth, requiring a minimum number of samples per leaf, and pruning all help.

Ensemble methods address the trade-off directly. Bagging, used by random forests, trains many high-variance models on bootstrap samples and averages them, which lowers variance. Boosting, used by AdaBoost, XGBoost and LightGBM, trains weak learners sequentially, each one correcting the errors of the previous ones, which mainly lowers bias.
