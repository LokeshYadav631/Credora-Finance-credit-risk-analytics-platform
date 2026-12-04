"""Probability calibration helper (kept in its own module so pickled models load from any entry point)."""

import numpy as np
from sklearn.linear_model import LogisticRegression


class PlattCalibrator:
    """Maps a model's raw score to a true probability (fixes inflation from class_weight='balanced')."""

    def fit(self, p_raw, y):
        self.lr = LogisticRegression(C=1e6, max_iter=1000).fit(self._z(p_raw), y)
        return self

    @staticmethod
    def _z(p):
        p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p)).reshape(-1, 1)

    def predict(self, p_raw):
        return self.lr.predict_proba(self._z(p_raw))[:, 1]
