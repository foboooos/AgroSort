"""Lectura, ajuste de tamaño y segmentación de una fruta por imagen."""
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class PreprocessedImage:
    image_bgr: np.ndarray
    mask: np.ndarray


def read_image(path: str | Path) -> np.ndarray:
    """Lee imágenes incluso cuando la ruta de Windows contiene tildes."""
    try:
        data = np.fromfile(path, dtype=np.uint8)
        image = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    except (OSError, ValueError) as exc:
        raise ValueError(f"No se pudo leer la imagen: {path}") from exc
    if image is None:
        raise ValueError(f"Archivo de imagen inválido: {path}")
    return image


def resize_with_padding(image: np.ndarray, size: tuple[int, int] = (100, 100)) -> np.ndarray:
    """Ajusta a (ancho, alto) sin deformar la fruta; rellena con blanco."""
    if image is None or image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise ValueError("Se requiere una imagen BGR uint8 de tres canales.")
    height, width = image.shape[:2]
    target_w, target_h = size
    if min(height, width, target_w, target_h) <= 0:
        raise ValueError("Las dimensiones deben ser positivas.")
    scale = min(target_w / width, target_h / height)
    new_w = max(1, min(target_w, round(width * scale)))
    new_h = max(1, min(target_h, round(height * scale)))
    interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    resized = cv2.resize(image, (new_w, new_h), interpolation=interpolation)
    left = (target_w - new_w) // 2
    top = (target_h - new_h) // 2
    return cv2.copyMakeBorder(resized, top, target_h - new_h - top,
                              left, target_w - new_w - left,
                              cv2.BORDER_CONSTANT, value=(255, 255, 255))


def segment_fruit(image_bgr: np.ndarray) -> np.ndarray:
    """Separa un objeto de un fondo aproximadamente uniforme usando el borde."""
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    border = np.concatenate((lab[0], lab[-1], lab[:, 0], lab[:, -1]), axis=0)
    background = np.median(border, axis=0)
    distance = np.linalg.norm(lab - background, axis=2)
    distance_u8 = np.clip(distance, 0, 255).astype(np.uint8)
    threshold, _ = cv2.threshold(distance_u8, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    mask = np.where(distance_u8 > max(12, min(threshold, 20)), 255, 0).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise ValueError("No se detectó una fruta en la imagen.")
    contour = max(contours, key=cv2.contourArea)
    fraction = cv2.contourArea(contour) / mask.size
    if not 0.015 <= fraction <= 0.95:
        raise ValueError("La región detectada tiene un tamaño poco fiable.")
    clean = np.zeros_like(mask)
    cv2.drawContours(clean, [contour], -1, 255, cv2.FILLED)
    return clean


def preprocess_image(image_bgr: np.ndarray) -> PreprocessedImage:
    """Aplica el mismo ajuste y segmentación en entrenamiento e inferencia."""
    resized = resize_with_padding(image_bgr)
    return PreprocessedImage(resized, segment_fruit(resized))

