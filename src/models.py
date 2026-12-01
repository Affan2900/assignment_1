import numpy as np


class LinearRegression:

    def __init__(self, lr=0.1, n_iter=5000):
        self.lr = lr
        self.n_iter = n_iter

    def fit(self, X, y):
        X_arr = np.asarray(X, dtype=float)
        y_arr = np.asarray(y, dtype=float).ravel()

        self.mu = X_arr.mean(axis=0)
        sd = X_arr.std(axis=0)
        self.sd = np.where(sd == 0, 1.0, sd)

        self.y_mu = y_arr.mean()
        y_sd = y_arr.std()
        self.y_sd = 1.0 if y_sd == 0 else y_sd

        Xs = (X_arr - self.mu) / self.sd
        ys = (y_arr - self.y_mu) / self.y_sd

        n, d = Xs.shape
        self.w = np.zeros(d)
        self.b = 0.0
        self.losses = []

        for _ in range(self.n_iter):
            err = Xs @ self.w + self.b - ys
            self.w -= self.lr * (2 / n) * (Xs.T @ err)
            self.b -= self.lr * (2 / n) * err.sum()
            self.losses.append((err ** 2).mean())

        return self

    def predict(self, X):
        X_arr = np.asarray(X, dtype=float)
        Xs = (X_arr - self.mu) / self.sd
        return (Xs @ self.w + self.b) * self.y_sd + self.y_mu