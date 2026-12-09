import numpy as np

import sys
sys.path.append('../06 - Decision Tree')

from my_decision_tree_classifier import Decision_Tree_Classifier

class Random_Forest_Classifier:
    def __init__(self, max_depth=None, n_estimators=100, frac_instances=0.8, frac_features=0.8):
        self.max_depth = max_depth
        self.n_estimators = n_estimators
        self.frac_instances = frac_instances
        self.frac_features = frac_features
        self.is_fitted = False

    def fit(self, X, y):
        self.estimators = np.array([])

        for n in range(self.n_estimators):
            sampled_instances = X.sample(frac=self.frac_instances, replace=True, random_state=n).index

            tree = Decision_Tree_Classifier(max_depth=self.max_depth, frac_features=self.frac_features, random_state=n)
            tree.fit(X.loc[sampled_instances], y[sampled_instances])

            self.estimators = np.append(self.estimators, tree)

        self.is_fitted = True

    def predict(self, X):
        if not self.is_fitted:
            raise ValueError('Model is not fitted')

        predictions = []

        for estimator in self.estimators:
            estimator_predictions = estimator.predict(X)

            predictions.append(estimator_predictions)

        predictions = np.vstack(predictions)

        y_pred = np.array([], dtype='int')

        for i in range(len(X)):
            votes = predictions[:, i]

            pred_counts = np.unique_counts(votes)
            max_count = np.argmax(pred_counts.counts)
            final_pred = pred_counts.values[max_count]

            y_pred = np.append(y_pred, final_pred)

        return y_pred

    def predict_proba(self, X):
        if not self.is_fitted:
            raise ValueError('Model is not fitted')

        probas = []

        for estimator in self.estimators:
            estimator_probas = estimator.predict_proba(X)

            probas.append(estimator_probas)

        probas = np.vstack(probas)

        y_proba = np.array([], dtype='float')

        for i in range(len(X)):
            votes = probas[:, i]

            final_proba = np.sum(votes) / self.n_estimators

            y_proba = np.append(y_proba, final_proba)

        return y_proba
