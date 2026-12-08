import numpy as np

class Logistic_Regression:
    def __init__(self, epochs=1000, learning_rate=0.1, threshold=0.5, random_state=42):
        self.is_fitted = False

        self.epochs = epochs
        self.learning_rate = learning_rate
        self.threshold = threshold
        self.random_state = random_state

        self.bias_ = None
        self.weights_ = None

    def fit(self, X, y):
        np.random.seed(self.random_state)

        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)

        p = X.shape[1]

        w = np.random.randn(p)
        b = np.random.randn()

        for _ in range(self.epochs):
            linear = X @ w.T + b

            proba = self._predict_proba(linear)

            grad_b, grad_w = self._calculate_gradients(X, y, proba)

            b = b - self.learning_rate * grad_b
            w = w - self.learning_rate * grad_w

        self.bias_ = b
        self.weights_ = w
        self.is_fitted = True

    def predict_proba(self, X):
        if not self.is_fitted:
            raise ValueError('Model is not fitted')

        linear = X @ self.weights_.T + self.bias_
        proba = 1 / (1 + np.exp(-linear))

        return proba.values

    def predict(self, X):
        if not self.is_fitted:
            raise ValueError('Model is not fitted')

        proba = self.predict_proba(X)
        y_pred = np.where(proba >= self.threshold, 1, 0)

        return y_pred

    def _predict_proba(self, linear):
        proba = 1 / (1 + np.exp(-linear))

        return proba

    def _calculate_gradients(self, X, y, proba):
        m = y.shape[0]

        grad_b = 1 / m * np.sum(proba - y)
        grad_w = 1 / m * (X.T @ (proba - y))

        return grad_b, grad_w
