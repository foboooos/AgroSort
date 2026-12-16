"""Descriptores numéricos de color y forma sobre la máscara de una fruta."""
import cv2
import numpy as np


SHAPE_NAMES = ('area_relative', 'perimeter_normalized', 'circularity',
               'aspect_ratio', 'solidity', 'eccentricity', 'extent')
COLOR_NAMES = tuple(f'hs_{h}_{s}' for h in range(18) for s in range(8)) + tuple(
    f'value_{v}' for v in range(8))


def color_features(image_bgr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Histogramas HSV normalizados por el número de píxeles de la fruta."""
    if mask.shape != image_bgr.shape[:2] or not np.any(mask):
        raise ValueError("La máscara de color está vacía o tiene tamaño incorrecto.")
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    hs = cv2.calcHist([hsv], [0, 1], mask, [18, 8], [0, 180, 0, 256]).ravel()
    value = cv2.calcHist([hsv], [2], mask, [8], [0, 256]).ravel()
    return np.concatenate((hs / hs.sum(), value / value.sum())).astype(np.float32)


def shape_features(mask: np.ndarray) -> np.ndarray:
    """Describe la silueta mediante medidas relativas y de geometría."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise ValueError("La máscara no contiene contornos.")
    contour = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(contour)
    perimeter = cv2.arcLength(contour, True)
    hull_area = cv2.contourArea(cv2.convexHull(contour))
    _, (width, height), _ = cv2.minAreaRect(contour)
    moments = cv2.moments(contour)
    if min(area, perimeter, hull_area, width, height, moments['m00']) <= 0:
        raise ValueError("La silueta es demasiado pequeña para medir su forma.")
    covariance = np.array([[moments['mu20'], moments['mu11']],
                           [moments['mu11'], moments['mu02']]]) / moments['m00']
    eigenvalues = np.maximum(np.linalg.eigvalsh(covariance), 0)
    eccentricity = np.sqrt(max(0.0, 1 - eigenvalues[0] / max(eigenvalues[1], 1e-12)))
    values = (area / mask.size, perimeter / np.sqrt(mask.size),
              4 * np.pi * area / perimeter**2, max(width, height) / min(width, height),
              area / hull_area, eccentricity, area / (width * height))
    return np.asarray(values, dtype=np.float32)


def feature_names(mode: str = 'combined') -> tuple[str, ...]:
    if mode == 'color':
        return COLOR_NAMES
    if mode == 'shape':
        return SHAPE_NAMES
    if mode == 'combined':
        return COLOR_NAMES + SHAPE_NAMES
    raise ValueError('mode debe ser color, shape o combined.')


def extract_features(image_bgr: np.ndarray, mask: np.ndarray, mode: str = 'combined') -> np.ndarray:
    """Devuelve un vector en el mismo orden que feature_names(mode)."""
    if mode == 'color':
        return color_features(image_bgr, mask)
    if mode == 'shape':
        return shape_features(mask)
    if mode == 'combined':
        return np.concatenate((color_features(image_bgr, mask), shape_features(mask)))
    raise ValueError('mode debe ser color, shape o combined.')
