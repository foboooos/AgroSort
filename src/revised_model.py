"""Modelo revisado con equilibrio de características y votos por clase."""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.decomposition import PCA
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .build_features import LABELS, ROOT
from .experiments import score_predictions
from .features import COLOR_NAMES, SHAPE_NAMES, extract_features
from .fruitseg30 import load_fruitseg30
from .preprocessing import preprocess_image, read_image
from .predictor import predict_labels


class WeightedBlocks(TransformerMixin, BaseEstimator):
    def __init__(self, color_weight=0.7):
        self.color_weight = color_weight

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        result = np.asarray(X).copy()
        n = len(COLOR_NAMES)
        result[:, :n] *= self.color_weight / np.sqrt(n)
        result[:, n:] /= np.sqrt(len(SHAPE_NAMES))
        return result


class PriorWeightedKNN(ClassifierMixin, BaseEstimator):
    """Compensa parcialmente la frecuencia de cada clase en los votos."""
    def __init__(self, n_neighbors=3, prior_power=0.7):
        self.n_neighbors = n_neighbors
        self.prior_power = prior_power

    def fit(self, X, y):
        self.knn_ = KNeighborsClassifier(n_neighbors=self.n_neighbors, algorithm='brute', n_jobs=1).fit(X, y)
        self.labels_ = np.asarray(y)
        self.classes_, counts = np.unique(y, return_counts=True)
        self.priors_ = counts / counts.sum()
        return self

    def predict(self, X):
        scores = self.predict_scores(X)
        return self.classes_[scores.argmax(axis=1)]

    def predict_scores(self, X):
        indices = self.knn_.kneighbors(X, return_distance=False)
        labels = self.labels_[indices]
        votes = (labels[:, :, None] == self.classes_[None, None, :]).sum(axis=1)
        return votes / self.priors_**self.prior_power


def make_revised_pipeline(n_neighbors=9, prior_power=1.0):
    return Pipeline([
        ('scale', StandardScaler()),
        ('balance', WeightedBlocks()),
        ('pca', PCA(n_components=0.95, svd_solver='full')),
        ('knn', PriorWeightedKNN(n_neighbors=n_neighbors, prior_power=prior_power)),
    ])


def load_custom_examples(custom_dir: Path):
    """Extrae ejemplos propios ya etiquetados desde data/custom/<Label>."""
    vectors, labels = [], []
    counts = {label: 0 for label in LABELS}
    extensions = {'.jpg', '.jpeg', '.png', '.webp'}
    if not custom_dir.exists():
        return np.empty((0, len(COLOR_NAMES) + len(SHAPE_NAMES)), dtype=np.float32), np.empty(0, dtype=str), counts

    for folder in custom_dir.iterdir():
        if not folder.is_dir():
            continue
        if folder.name not in LABELS:
            raise ValueError(
                f"Etiqueta desconocida en {folder}. Usa solo: {', '.join(LABELS)}."
            )
        paths = sorted(path for path in folder.iterdir()
                       if path.is_file() and path.suffix.lower() in extensions)
        for path in paths:
            processed = preprocess_image(read_image(path))
            vector = extract_features(processed.image_bgr, processed.mask)
            if not np.isfinite(vector).all():
                raise ValueError(f"Las características de {path} contienen valores no finitos.")
            vectors.append(vector)
            labels.append(folder.name)
            counts[folder.name] += 1

    if not vectors:
        return np.empty((0, len(COLOR_NAMES) + len(SHAPE_NAMES)), dtype=np.float32), np.empty(0, dtype=str), counts
    return np.asarray(vectors, dtype=np.float32), np.asarray(labels), counts


def train(processed: Path, model_path: Path, report_path: Path,
          custom_dir: Path | None = None, fruitseg_path: Path | None = None):
    with np.load(processed / 'training_features.npz', allow_pickle=False) as data:
        X = data['X']
    index = pd.read_csv(processed / 'training_index.csv')
    if len(X) != len(index):
        raise ValueError('El índice y las características no coinciden.')
    train_mask = index['partition'].eq('train').to_numpy()
    val_mask = index['partition'].eq('validation').to_numpy()
    y = index['label'].to_numpy()
    if not train_mask.any() or not val_mask.any():
        raise ValueError('Faltan datos de entrenamiento o validación.')
    custom_dir = custom_dir or ROOT / 'data/custom'
    custom_X, custom_y, custom_counts = load_custom_examples(custom_dir)
    fruitseg_path = fruitseg_path or ROOT / 'data/raw/fruitseg30/train-00000-of-00001.parquet'
    fruitseg_train_X, fruitseg_train_y, fruitseg_val_X, fruitseg_val_y, fruitseg_counts = \
        load_fruitseg30(fruitseg_path)
    with threadpool_limits(limits=4):
        validation_X = np.concatenate((X[train_mask], custom_X, fruitseg_train_X), axis=0)
        validation_y = np.concatenate((y[train_mask], custom_y, fruitseg_train_y), axis=0)
        validation_model = make_revised_pipeline().fit(validation_X, validation_y)
        scores, classes, matrix = score_predictions(
            y[val_mask], predict_labels(validation_model, X[val_mask]))
        fruitseg_scores, fruitseg_classes, fruitseg_matrix = score_predictions(
            fruitseg_val_y, predict_labels(validation_model, fruitseg_val_X))
        report = {'scores': scores, 'per_class': classes, 'confusion_matrix': matrix,
                  'note': 'Validación sobre subclases reservadas; incluye reglas visuales de respaldo para naranja, manzana roja, pera verde y silueta de pera. Sin evaluación de fotos domésticas.',
                  'config': {'color_weight': 0.7, 'pca_variance': 0.95, 'k': 9, 'prior_power': 1.0},
                  'validation_components': int(validation_model.named_steps['pca'].n_components_),
                  'custom_training_examples_by_class': custom_counts,
                  'custom_training_examples_total': int(len(custom_y)),
                  'fruitseg30': {
                      'source': 'FruitSeg30_Segmentation, Mendeley Data v3, CC BY 4.0',
                      'examples_by_class': fruitseg_counts,
                      'total_examples': int(sum(fruitseg_counts.values())),
                      'train_examples': int(len(fruitseg_train_y)),
                      'validation_examples': int(len(fruitseg_val_y)),
                      'white_background_compositing': True,
                      'validation_scores': fruitseg_scores,
                      'validation_per_class': fruitseg_classes,
                      'validation_confusion_matrix': fruitseg_matrix,
                      'validation_note': 'Estratificada, semilla 42, separada del ajuste FruitSeg30 y medida con la misma regla visual de despliegue.'
                  }}
        deployment_X = np.concatenate((X, custom_X, fruitseg_train_X, fruitseg_val_X), axis=0)
        deployment_y = np.concatenate((y, custom_y, fruitseg_train_y, fruitseg_val_y), axis=0)
        model = make_revised_pipeline().fit(deployment_X, deployment_y)
        report['deployment_components'] = int(model.named_steps['pca'].n_components_)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    # Importa desde el módulo para que joblib pueda resolver las clases al cargar.
    from src.revised_model import train

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--processed', type=Path, default=ROOT / 'data/processed')
    parser.add_argument('--model', type=Path, default=ROOT / 'models/revised_pipeline.joblib')
    parser.add_argument('--report', type=Path, default=ROOT / 'results/revised/validation.json')
    parser.add_argument('--custom', type=Path, default=ROOT / 'data/custom')
    parser.add_argument('--fruitseg30', type=Path,
                        default=ROOT / 'data/raw/fruitseg30/train-00000-of-00001.parquet')
    args = parser.parse_args()
    train(args.processed, args.model, args.report, args.custom, args.fruitseg30)
