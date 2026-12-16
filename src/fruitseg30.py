"""Importa y prepara el subconjunto objetivo de FruitSeg30."""
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq

from .build_features import LABELS
from .features import COLOR_NAMES, SHAPE_NAMES, extract_features
from .preprocessing import preprocess_image


SOURCE_LABELS = {
    'Apple_Gala': 'Apple',
    'Apple_Golden Delicious': 'Apple',
    'Banana': 'Banana',
    'Orange': 'Orange',
    'White Pear': 'Pear',
}
FEATURE_COUNT = len(COLOR_NAMES) + len(SHAPE_NAMES)


def load_fruitseg30(path: Path, seed: int = 42, validation_fraction: float = 0.2):
    """Devuelve características en fondo blanco y una reserva estratificada."""
    if not 0 < validation_fraction < 1:
        raise ValueError('La fracción de validación debe estar entre 0 y 1.')
    if not path.is_file():
        raise FileNotFoundError(f'No se encuentra el archivo FruitSeg30: {path}')

    by_class = {label: [] for label in LABELS}
    source_counts = {label: 0 for label in LABELS}
    parquet = pq.ParquetFile(path)
    for batch in parquet.iter_batches(batch_size=64):
        for row in batch.to_pylist():
            label = SOURCE_LABELS.get(row['crop_type'])
            if label is None:
                continue
            image_data = row['image'].get('bytes')
            mask_data = row['mask'].get('bytes')
            image = cv2.imdecode(np.frombuffer(image_data, dtype=np.uint8), cv2.IMREAD_COLOR)
            mask = cv2.imdecode(np.frombuffer(mask_data, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
            if image is None or mask is None or image.shape[:2] != mask.shape:
                raise ValueError(f"Imagen o máscara inválida en {row['image'].get('path')}.")
            foreground = mask > 0
            if not foreground.any():
                raise ValueError(f"Máscara vacía en {row['mask'].get('path')}.")
            white_background = np.full_like(image, 255)
            white_background[foreground] = image[foreground]
            processed = preprocess_image(white_background)
            vector = extract_features(processed.image_bgr, processed.mask)
            if vector.shape != (FEATURE_COUNT,) or not np.isfinite(vector).all():
                raise ValueError(f"Características inválidas en {row['image'].get('path')}.")
            by_class[label].append(vector)
            source_counts[label] += 1

    rng = np.random.default_rng(seed)
    train_vectors, train_labels, validation_vectors, validation_labels = [], [], [], []
    for label in LABELS:
        examples = by_class[label]
        if len(examples) < 2:
            raise ValueError(f'FruitSeg30 no contiene suficientes imágenes para {label}.')
        order = rng.permutation(len(examples))
        validation_count = min(len(examples) - 1,
                               max(1, round(len(examples) * validation_fraction)))
        validation_indices = set(order[:validation_count].tolist())
        for index, vector in enumerate(examples):
            if index in validation_indices:
                validation_vectors.append(vector)
                validation_labels.append(label)
            else:
                train_vectors.append(vector)
                train_labels.append(label)

    counts = {label: source_counts[label] for label in LABELS}
    return (
        np.asarray(train_vectors, dtype=np.float32), np.asarray(train_labels),
        np.asarray(validation_vectors, dtype=np.float32), np.asarray(validation_labels),
        counts,
    )
