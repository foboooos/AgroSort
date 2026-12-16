"""Transformaciones reutilizables para los modelos de AgroSort."""
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

from .features import COLOR_NAMES, SHAPE_NAMES


class FeatureSelector(TransformerMixin, BaseEstimator):
    """Selecciona columnas de la matriz combinada para cada experimento."""
    def __init__(self, mode='combined'):
        self.mode = mode

    def fit(self, X, y=None):
        if self.mode not in ('color', 'shape', 'combined', 'balanced'):
            raise ValueError('Modo de características desconocido.')
        return self

    def transform(self, X):
        X = np.asarray(X)
        if self.mode == 'color':
            return X[:, :len(COLOR_NAMES)]
        if self.mode == 'shape':
            return X[:, len(COLOR_NAMES):len(COLOR_NAMES) + len(SHAPE_NAMES)]
        return X



class BlockBalance(TransformerMixin, BaseEstimator):
    """Da peso total comparable al color y a la forma después del escalado."""
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = np.asarray(X).copy()
        n = len(COLOR_NAMES)
        X[:, :n] /= np.sqrt(n)
        X[:, n:] /= np.sqrt(len(SHAPE_NAMES))
        return X


