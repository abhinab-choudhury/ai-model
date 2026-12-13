"""Fuzzy-inspired feature selection + TF-IDF utilities.

The paper's fuzzy-rough equations (1)-(6) need an O(n^2) document-similarity
matrix, which is impractical (and undefined for sparse text) at this scale.
Faithful, tractable substitute used here and documented in the README:

  score(feature)  = chi-square statistic vs. the label  (discriminativeness)
  membership(feature) = 1 - exp(-score / median(score))  in [0, 1)   "fuzzy"
  keep top-K features by score; scale TF-IDF columns by membership.

The same chi-square ranking prunes the DL vocabulary.
"""
from __future__ import annotations

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.feature_selection import chi2


class FuzzyFeatureSelector:
    def __init__(self, max_features: int = 5000):
        self.max_features = max_features

    def fit(self, X: sparse.spmatrix, y: np.ndarray) -> "FuzzyFeatureSelector":
        scores, _ = chi2(X, y)
        scores = np.nan_to_num(scores)
        order = np.argsort(scores)[::-1]
        self.indices_ = np.sort(order[: self.max_features])
        kept = scores[self.indices_]
        med = np.median(scores[scores > 0]) if (scores > 0).any() else 1.0
        self.membership_ = 1.0 - np.exp(-kept / (med + 1e-9))   # fuzzy weights
        return self

    def transform(self, X: sparse.spmatrix) -> sparse.spmatrix:
        return X[:, self.indices_].multiply(self.membership_)  # broadcast per-column

    def fit_transform(self, X, y):
        return self.fit(X, y).transform(X)


def build_tfidf() -> TfidfVectorizer:
    """Word n-grams capture phrases; char n-grams capture misspellings/obfuscation,
    both common in offensive text across English/Hindi/German."""
    from sklearn.pipeline import FeatureUnion
    word = TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=2,
                           max_features=30000, sublinear_tf=True)
    char = TfidfVectorizer(lowercase=True, analyzer="char_wb", ngram_range=(3, 5),
                           min_df=2, max_features=30000, sublinear_tf=True)
    return FeatureUnion([("word", word), ("char", char)])


def select_vocabulary(texts: list[str], labels: np.ndarray, vocab_size: int,
                      min_df: int = 2) -> list[str]:
    """Top tokens by chi-square — the DL analogue of the paper's feature selection."""
    vec = CountVectorizer(min_df=min_df, lowercase=True)
    X = vec.fit_transform(texts)
    scores, _ = chi2(X, labels)
    scores = np.nan_to_num(scores)
    order = np.argsort(scores)[::-1][:vocab_size]
    vocab = vec.get_feature_names_out()
    return sorted(vocab[i] for i in order)
