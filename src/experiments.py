"""Compara KNN y PCA usando solo la partición de validación."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .transformers import FeatureSelector, BlockBalance
from .build_features import LABELS, ROOT


def make_pipeline(mode: str, variance: float | None, k: int) -> Pipeline:
    steps = [('features', FeatureSelector(mode)), ('scaler', StandardScaler())]
    if mode == 'balanced':
        steps.append(('balance', BlockBalance()))
    if variance is not None:
        steps.append(('pca', PCA(n_components=variance, svd_solver='full')))
    steps.append(('knn', KNeighborsClassifier(n_neighbors=k, algorithm='brute', n_jobs=1)))
    return Pipeline(steps)


def score_predictions(y_true, predicted):
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, predicted, labels=list(LABELS), average=None, zero_division=0)
    summary = {'accuracy': accuracy_score(y_true, predicted),
               'precision_macro': float(precision.mean()), 'recall_macro': float(recall.mean()),
               'f1_macro': float(f1.mean())}
    classes = [{'label': label, 'precision': float(p), 'recall': float(r),
                'f1': float(f), 'support': int(s)}
               for label, p, r, f, s in zip(LABELS, precision, recall, f1, support)]
    return summary, classes, confusion_matrix(y_true, predicted, labels=list(LABELS)).tolist()


def run_experiments(processed: Path, results: Path, models: Path) -> None:
    data = np.load(processed / 'training_features.npz', allow_pickle=False)
    X = data['X']
    index = pd.read_csv(processed / 'training_index.csv')
    if len(index) != len(X):
        raise ValueError('La matriz y el índice tienen distintas cantidades de filas.')
    train = index['partition'].eq('train').to_numpy()
    val = index['partition'].eq('validation').to_numpy()
    X_train, X_val = X[train], X[val]
    y_train = index.loc[train, 'label'].to_numpy()
    y_val = index.loc[val, 'label'].to_numpy()
    if not len(y_train) or not len(y_val):
        raise ValueError('Se requieren filas de entrenamiento y validación.')
    configs = [('color', None), ('shape', None), ('combined', None)] + [
        ('combined', v) for v in (0.80, 0.90, 0.95, 0.99)]
    configs += [('shape', v) for v in (0.80, 0.90, 0.95, 0.99)]
    configs += [('balanced', None)] + [('balanced', v) for v in (0.80, 0.90, 0.95, 0.99)]
    ks = (3, 5, 7, 9)
    if len(y_train) < max(ks):
        raise ValueError('No hay suficientes filas para los valores de k.')
    metrics, per_class, matrices = [], [], {}
    results.mkdir(parents=True, exist_ok=True)
    models.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=4):
        for mode, variance in configs:
            start = perf_counter()
            selector = FeatureSelector(mode).fit(X_train)
            scaler = StandardScaler()
            Z_train = scaler.fit_transform(selector.transform(X_train))
            if mode == 'balanced':
                Z_train = BlockBalance().fit_transform(Z_train)
            pca = None
            explained = None
            if variance is not None:
                pca = PCA(n_components=variance, svd_solver='full')
                Z_train = pca.fit_transform(Z_train)
                explained = float(pca.explained_variance_ratio_.sum())
            transform_fit_s = perf_counter() - start
            start = perf_counter()
            knn = KNeighborsClassifier(n_neighbors=max(ks), algorithm='brute', n_jobs=1).fit(Z_train, y_train)
            knn_fit_s = perf_counter() - start
            start = perf_counter()
            Z_val = scaler.transform(selector.transform(X_val))
            if mode == 'balanced':
                Z_val = BlockBalance().transform(Z_val)
            if pca is not None:
                Z_val = pca.transform(Z_val)
            transform_val_s = perf_counter() - start
            start = perf_counter()
            neighbors = knn.kneighbors(Z_val, return_distance=False)
            search_s = perf_counter() - start
            config = f'{mode}_pca_{variance if variance is not None else "none"}'
            for k in ks:
                votes = np.stack([(y_train[neighbors[:, :k]] == label).sum(axis=1)
                                  for label in LABELS], axis=1)
                predicted = np.asarray(LABELS)[votes.argmax(axis=1)]
                scores, classes, matrix = score_predictions(y_val, predicted)
                metrics.append({'config': config, 'mode': mode, 'pca_variance': variance,
                                'k': k, 'dimensions': Z_train.shape[1], 'explained_variance': explained,
                                'transform_fit_s': transform_fit_s, 'knn_fit_s': knn_fit_s,
                                'validation_transform_s': transform_val_s,
                                'neighbor_search_s_at_k9': search_s, **scores})
                per_class.extend({'config': config, 'k': k, **item} for item in classes)
                matrices[f'{config}_k{k}'] = matrix
            print(f'{config}: {Z_train.shape[1]} dimensiones, búsqueda {search_s:.2f} s', flush=True)
    table = pd.DataFrame(metrics).sort_values(
        ['f1_macro', 'accuracy', 'dimensions', 'k', 'config'], ascending=[False, False, True, True, True])
    table.to_csv(results / 'validation_metrics.csv', index=False)
    pd.DataFrame(per_class).to_csv(results / 'validation_per_class.csv', index=False)
    (results / 'validation_confusion.json').write_text(json.dumps(matrices, indent=2), encoding='utf-8')
    best = table.iloc[0]
    variance = None if pd.isna(best['pca_variance']) else float(best['pca_variance'])
    pipeline = make_pipeline(str(best['mode']), variance, int(best['k']))
    with threadpool_limits(limits=4):
        start = perf_counter()
        pipeline.fit(X_train, y_train)
        fit_s = perf_counter() - start
        start = perf_counter()
        predicted = pipeline.predict(X_val)
        batch_s = perf_counter() - start
        single_times = []
        for i in range(min(32, len(X_val))):
            start = perf_counter()
            pipeline.predict(X_val[i:i+1])
            single_times.append(perf_counter() - start)
    scores, _, _ = score_predictions(y_val, predicted)
    selection = {'config': str(best['config']), 'mode': str(best['mode']), 'pca_variance': variance,
                 'k': int(best['k']), 'dimensions': int(best['dimensions']),
                 'selection_rule': 'F1 macro, accuracy, fewer dimensions, smaller k',
                 'validation_scores_pipeline': scores, 'pipeline_fit_s': fit_s,
                 'validation_batch_s': batch_s, 'validation_batch_size': len(X_val),
                 'median_single_prediction_ms': float(np.median(single_times) * 1000),
                 'sklearn_version': sklearn.__version__,
                 'note': 'Modelo ajustado solo con train. Test permanece reservado.'}
    joblib.dump(pipeline, models / 'validation_selected.joblib')
    (results / 'selection.json').write_text(json.dumps(selection, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(selection, indent=2, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--processed', type=Path, default=ROOT / 'data/processed')
    parser.add_argument('--results', type=Path, default=ROOT / 'results/validation')
    parser.add_argument('--models', type=Path, default=ROOT / 'models')
    args = parser.parse_args()
    run_experiments(args.processed, args.results, args.models)


if __name__ == '__main__':
    main()
