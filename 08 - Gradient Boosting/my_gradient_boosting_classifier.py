import numpy as np

import sys
sys.path.append('../06 - Decision Tree')

from my_decision_tree_regressor import Decision_Tree_Regressor

class Gradient_Boosting_Classifier:
    def __init__(self, max_depth=4, n_estimators=50, learning_rate=0.1, frac_features=1.0):
        self.is_fitted = False
        self.max_depth = max_depth
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.frac_features = frac_features

    def fit(self, X, y):
        class_counts = np.unique_counts(y)
        self.initial_leaf = np.log((class_counts.counts[1] + -1.4e-13) / (class_counts.counts[0] + -1.4e-13))

        self.estimators = np.array([])

        current_raw = np.array([self.initial_leaf] * len(y))
        current_proba = self.__calculate_proba(current_raw)
        current_residuals = y - current_proba

        for _ in range(self.n_estimators):
            tree = Decision_Tree_Regressor(max_depth=self.max_depth, frac_features=self.frac_features)
            tree.fit(X, current_residuals)
            tree_pred = tree.predict(X)

            current_raw += self.learning_rate * tree_pred
            current_proba = self.__calculate_proba(current_raw)
            current_residuals = y - current_proba

            self.estimators = np.append(self.estimators, tree)

        self.is_fitted = True

    def predict(self, X):
        if not self.is_fitted:
            raise ValueError('Model is not fitted')

        y_raw = np.array([self.initial_leaf] * X.shape[0])

        for estimator in self.estimators:
            estimator_pred = estimator.predict(X)
            y_raw += self.learning_rate * estimator_pred

        y_proba = self.__calculate_proba(y_raw)

        y_pred = np.where(y_proba > 0.5, 1, 0)

        return y_pred

    def predict_proba(self, X):
        if not self.is_fitted:
            raise ValueError('Model is not fitted')

        y_raw = np.array([self.initial_leaf] * X.shape[0])

        for estimator in self.estimators:
            estimator_pred = estimator.predict(X)
            y_raw += self.learning_rate * estimator_pred

        y_proba = self.__calculate_proba(y_raw)

        return y_proba

    def __calculate_proba(self, y):
        proba = np.exp(y) / (1 + np.exp(y))
        return proba
