"""Classical half of the ensemble: Linear SVM (calibrated) + ComplementNB on TF-IDF.

The paper ensembles BiLSTM with Naïve Bayes hybridised with SVM. Soft-voting
those two probability outputs with the DL model's output reproduces that
architecture while staying trainable in seconds on CPU.
"""
from __future__ import annotations

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.naive_bayes import ComplementNB
from sklearn.svm import LinearSVC


def train_classical(X_train, y_train):
    svm = CalibratedClassifierCV(LinearSVC(C=1.0, max_iter=3000, class_weight="balanced"),
                                 cv=3)
    svm.fit(X_train, y_train)
    nb = ComplementNB(alpha=0.1)
    nb.fit(X_train, y_train)
    return svm, nb


def positive_proba(model, X) -> np.ndarray:
    proba = model.predict_proba(X)
    classes = list(model.classes_)
    return proba[:, classes.index(1)] if 1 in classes else proba[:, -1]
