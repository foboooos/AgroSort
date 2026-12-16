"""Reajusta la configuración elegida y evalúa una vez la partición Test."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import sklearn
from threadpoolctl import threadpool_limits

from .build_features import ROOT, LABELS, EXTENSIONS
from .experiments import make_pipeline, score_predictions
from .features import feature_names, extract_features
from .preprocessing import read_image, preprocess_image


def finalize(processed: Path, dataset: Path, manifest_path: Path, selection_path: Path,
             model_path: Path, results: Path) -> None:
    if (results / 'evaluation.json').exists() or model_path.exists():
        raise FileExistsError('Ya existe una evaluación o modelo final. Conserva esos resultados antes de repetir la ejecución.')
    selection = json.loads(selection_path.read_text(encoding='utf-8-sig'))
    with np.load(processed / 'training_features.npz', allow_pickle=False) as data:
        X_train = data['X']
        names = data['feature_names'].tolist()
    index = pd.read_csv(processed / 'training_index.csv')
    if len(index) != len(X_train) or names != list(feature_names()):
        raise ValueError('El índice o los nombres de características no coinciden con la matriz.')
    y_train = index['label'].to_numpy()
    if set(y_train) != set(LABELS):
        raise ValueError('Faltan etiquetas de entrenamiento o hay etiquetas desconocidas.')
    pipeline = make_pipeline(selection['mode'], selection['pca_variance'], int(selection['k']))
    model_path.parent.mkdir(parents=True, exist_ok=True)
    results.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=4):
        start = perf_counter()
        pipeline.fit(X_train, y_train)
        fit_s = perf_counter() - start
        joblib.dump(pipeline, model_path)
        single_ms = []
        for row in X_train[:32]:
            start = perf_counter()
            pipeline.predict(row.reshape(1, -1))
            single_ms.append((perf_counter() - start) * 1000)
    manifest = pd.read_csv(manifest_path)
    test = manifest[manifest['split'] == 'Test'].sort_values('class_folder')
    if set(test['label']) != set(LABELS):
        raise ValueError('El manifiesto de Test no contiene las cuatro etiquetas esperadas.')
    vectors, rows, failures = [], [], []
    start = perf_counter()
    for item in test.itertuples(index=False):
        folder = dataset / 'Test' / item.class_folder
        if not folder.is_dir():
            raise FileNotFoundError(f'Falta la carpeta {folder}.')
        paths = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in EXTENSIONS)
        if len(paths) != item.image_count:
            raise ValueError(f'El conteo de {folder} difiere del manifiesto.')
        for path in paths:
            relative = path.relative_to(dataset).as_posix()
            try:
                image = preprocess_image(read_image(path))
                vector = extract_features(image.image_bgr, image.mask)
                if not np.isfinite(vector).all():
                    raise ValueError('El vector contiene valores no finitos.')
            except (ValueError, OSError) as exc:
                failures.append({'path': relative, 'label': item.label, 'reason': str(exc)})
                continue
            vectors.append(vector)
            rows.append({'path': relative, 'label': item.label, 'class_folder': item.class_folder})
    preprocessing_s = perf_counter() - start
    pd.DataFrame(failures, columns=['path', 'label', 'reason']).to_csv(results / 'test_failures.csv', index=False)
    if not vectors:
        raise ValueError('No se pudo procesar ninguna imagen de Test.')
    X_test = np.stack(vectors)
    test_index = pd.DataFrame(rows)
    with threadpool_limits(limits=4):
        start = perf_counter()
        predicted = pipeline.predict(X_test)
        prediction_s = perf_counter() - start
    scores, classes, matrix = score_predictions(test_index['label'].to_numpy(), predicted)
    test_index['prediction'] = predicted
    test_index.to_csv(results / 'test_predictions.csv', index=False, encoding='utf-8')
    pd.DataFrame(classes).to_csv(results / 'test_per_class.csv', index=False, encoding='utf-8')
    np.savez_compressed(processed / 'test_features.npz', X=X_test, feature_names=np.asarray(names))
    pca = pipeline.named_steps.get('pca')
    report = {'selection': {k: selection[k] for k in ('config', 'mode', 'pca_variance', 'k')},
              'scores': scores, 'labels': list(LABELS), 'confusion_matrix': matrix,
              'test_expected': int(test['image_count'].sum()), 'test_processed': len(rows),
              'test_failures': len(failures), 'training_images': len(index),
              'pca_components': int(pca.n_components_) if pca is not None else None,
              'explained_variance': float(pca.explained_variance_ratio_.sum()) if pca is not None else None,
              'fit_s': fit_s, 'test_preprocessing_s': preprocessing_s, 'test_prediction_s': prediction_s,
              'median_single_feature_prediction_ms': float(np.median(single_ms)),
              'single_timing_samples': len(single_ms), 'sklearn_version': sklearn.__version__,
              'source_commit': sorted(test['source_commit'].unique().tolist()),
              'note': 'Modelo ajustado con todo Training. Los tiempos de predicción excluyen procesamiento de imágenes.'}
    (results / 'evaluation.json').write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--processed', type=Path, default=ROOT / 'data/processed')
    parser.add_argument('--dataset', type=Path, default=ROOT / 'data/raw/fruits360-source')
    parser.add_argument('--manifest', type=Path, default=ROOT / 'data/manifest.csv')
    parser.add_argument('--selection', type=Path, default=ROOT / 'results/validation/selection.json')
    parser.add_argument('--model', type=Path, default=ROOT / 'models/final_pipeline.joblib')
    parser.add_argument('--results', type=Path, default=ROOT / 'results/final')
    args = parser.parse_args()
    finalize(args.processed, args.dataset, args.manifest, args.selection, args.model, args.results)


if __name__ == '__main__':
    main()
