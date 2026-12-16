"""Genera características de Training y reserva subclases para validación."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .features import extract_features, feature_names
from .preprocessing import preprocess_image, read_image

ROOT = Path(__file__).resolve().parents[1]
LABELS = ('Apple', 'Banana', 'Orange', 'Pear')
EXTENSIONS = {'.jpg', '.jpeg', '.png'}


def validation_folders(manifest: pd.DataFrame, fraction: float, seed: int) -> set[str]:
    """Reserva subclases completas por etiqueta para reducir la fuga entre imágenes similares."""
    if not 0 < fraction < 1:
        raise ValueError('La fracción de validación debe estar entre 0 y 1.')
    rng = np.random.default_rng(seed)
    selected = set()
    for label in LABELS:
        folders = sorted(manifest.loc[manifest['label'] == label, 'class_folder'].unique())
        if len(folders) < 2:
            raise ValueError(f'Se necesitan al menos dos subclases de {label}.')
        count = min(len(folders) - 1, max(1, round(len(folders) * fraction)))
        selected.update(rng.choice(folders, size=count, replace=False).tolist())
    return selected


def build_features(dataset: Path, manifest_path: Path, output: Path,
                   fraction: float = 0.2, seed: int = 42) -> None:
    manifest = pd.read_csv(manifest_path)
    training = manifest.loc[manifest['split'] == 'Training'].copy()
    if training.empty or not set(training['label']).issubset(LABELS):
        raise ValueError('El manifiesto de Training está vacío o contiene etiquetas desconocidas.')
    reserved = validation_folders(training, fraction, seed)
    vectors, index, failures = [], [], []
    for row in training.sort_values('class_folder').itertuples(index=False):
        folder = dataset / 'Training' / row.class_folder
        if not folder.is_dir():
            raise FileNotFoundError(f'Falta la carpeta del manifiesto: {folder}')
        paths = sorted(p for p in folder.iterdir() if p.suffix.lower() in EXTENSIONS and p.is_file())
        if len(paths) != row.image_count:
            raise ValueError(f'El conteo de {folder} difiere del manifiesto.')
        for path in paths:
            relative = path.relative_to(dataset).as_posix()
            try:
                processed = preprocess_image(read_image(path))
                vector = extract_features(processed.image_bgr, processed.mask)
                if not np.isfinite(vector).all():
                    raise ValueError('El vector contiene valores no finitos.')
            except (ValueError, OSError) as exc:
                failures.append({'path': relative, 'label': row.label, 'reason': str(exc)})
                continue
            vectors.append(vector)
            index.append({'path': relative, 'label': row.label, 'class_folder': row.class_folder,
                          'partition': 'validation' if row.class_folder in reserved else 'train'})
        print(f'{row.class_folder}: {len(paths)} imágenes revisadas', flush=True)
    if not vectors:
        raise ValueError('No se pudo extraer ninguna característica.')
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / 'training_features.npz', X=np.stack(vectors),
                        feature_names=np.asarray(feature_names()))
    pd.DataFrame(index).to_csv(output / 'training_index.csv', index=False, encoding='utf-8')
    pd.DataFrame(failures, columns=['path', 'label', 'reason']).to_csv(
        output / 'segmentation_failures.csv', index=False, encoding='utf-8')
    metadata = {'seed': seed, 'validation_fraction_requested': fraction,
                'validation_subclasses': sorted(reserved), 'images_processed': len(index),
                'failures': len(failures), 'feature_mode': 'combined',
                'source_commit': sorted(training['source_commit'].unique().tolist()),
                'dataset_version': sorted(training['dataset_version'].unique().tolist())}
    (output / 'feature_metadata.json').write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'Guardadas {len(index)} imágenes y {len(failures)} fallos en {output}', flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset-root', type=Path, default=ROOT / 'data/raw/fruits360-source')
    parser.add_argument('--manifest', type=Path, default=ROOT / 'data/manifest.csv')
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'data/processed')
    parser.add_argument('--validation-fraction', type=float, default=0.2)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    build_features(args.dataset_root, args.manifest, args.output_dir, args.validation_fraction, args.seed)


if __name__ == '__main__':
    main()
