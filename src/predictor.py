"""Clasificación de imágenes con el modelo guardado de AgroSort."""
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import cv2
import joblib
import numpy as np

from .features import extract_features
from .preprocessing import preprocess_image

LABEL_ES = {'Apple': 'Manzana', 'Banana': 'Plátano', 'Orange': 'Naranja', 'Pear': 'Pera'}


def has_orange_color_and_shape(features: np.ndarray) -> bool:
    """Detecta cáscara naranja saturada en una silueta redondeada."""
    hsv_histogram = features[:144].reshape(18, 8)
    orange_hue_fraction = float(hsv_histogram[1].sum())
    vivid_fraction = float(hsv_histogram[:, 6:].sum())
    circularity = float(features[154])
    aspect_ratio = float(features[155])
    return (
        orange_hue_fraction > 0.60
        and vivid_fraction > 0.50
        and circularity > 0.72
        and aspect_ratio < 1.30
    )


def has_red_apple_color_and_shape(features: np.ndarray) -> bool:
    """Detecta rojo saturado en una silueta redondeada, compatible con manzana."""
    hsv_histogram = features[:144].reshape(18, 8)
    red_fraction = float(hsv_histogram[[0, 17], 5:].sum())
    circularity = float(features[154])
    aspect_ratio = float(features[155])
    return red_fraction > 0.35 and circularity > 0.72 and aspect_ratio < 1.15


def has_green_pear_color_and_shape(features: np.ndarray) -> bool:
    """Detecta una pera verde compacta que el KNN puede confundir con plátano."""
    hsv_histogram = features[:144].reshape(18, 8)
    green_fraction = float(hsv_histogram[3:9, :].sum())
    circularity = float(features[154])
    aspect_ratio = float(features[155])
    return green_fraction > 0.70 and circularity > 0.45 and aspect_ratio < 1.70


def predict_labels(pipeline, features: np.ndarray) -> np.ndarray:
    """Predice etiquetas y aplica correcciones visuales conservadoras."""
    features = np.atleast_2d(np.asarray(features))
    knn = pipeline.named_steps.get('knn')
    if hasattr(knn, 'predict_scores'):
        transformed = pipeline[:-1].transform(features)
        scores = knn.predict_scores(transformed)
        labels = knn.classes_
        predicted = labels[scores.argmax(axis=1)].copy()
        orange_index = np.flatnonzero(labels == 'Orange')
        if orange_index.size:
            hsv_histogram = features[:, :144].reshape(-1, 18, 8)
            orange_hue_fraction = hsv_histogram[:, 1, :].sum(axis=1)
            reject_orange = (predicted == 'Orange') & (orange_hue_fraction < 0.06)
            scores[reject_orange, orange_index[0]] = -np.inf
            predicted[reject_orange] = labels[scores[reject_orange].argmax(axis=1)]
    else:
        predicted = pipeline.predict(features)

    pear_shape = (features[:, 155] > 1.30) & (features[:, 154] < 0.70)
    predicted[(predicted == 'Apple') & pear_shape] = 'Pear'

    for index, vector in enumerate(features):
        if predicted[index] == 'Banana' and has_green_pear_color_and_shape(vector):
            predicted[index] = 'Pear'
        if predicted[index] == 'Pear' and has_red_apple_color_and_shape(vector):
            predicted[index] = 'Apple'
        if has_orange_color_and_shape(vector):
            predicted[index] = 'Orange'
    return predicted


@dataclass
class Prediction:
    label: str
    image_bgr: np.ndarray
    mask: np.ndarray
    elapsed_ms: float


class FruitClassifier:
    def __init__(self, model_path: Path):
        self.pipeline = joblib.load(model_path)

    def classify(self, content: bytes) -> Prediction:
        start = perf_counter()
        if not content:
            raise ValueError('El archivo está vacío.')
        if len(content) > 15 * 1024 * 1024:
            raise ValueError('La imagen supera el límite de 15 MB.')
        try:
            image = cv2.imdecode(np.frombuffer(content, dtype=np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError('El archivo no contiene una imagen compatible.')
            processed = preprocess_image(image)
            features = extract_features(processed.image_bgr, processed.mask)
            label = str(predict_labels(self.pipeline, features.reshape(1, -1))[0])
        except cv2.error as exc:
            raise ValueError('No se pudo procesar la imagen.') from exc
        return Prediction(label, processed.image_bgr, processed.mask, (perf_counter() - start) * 1000)
