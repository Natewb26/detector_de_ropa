from pathlib import Path

import cv2
import numpy as np


def leer_imagen(ruta: Path):
    """Lee una imagen con una ruta que puede contener tildes o espacios."""
    contenido = ruta.read_bytes()
    imagen = cv2.imdecode(np.frombuffer(contenido, dtype=np.uint8), cv2.IMREAD_COLOR) if contenido else None
    if imagen is None:
        raise ValueError(f"No se pudo leer la imagen: {ruta}")
    return imagen


def preprocesar(imagen):
    """Convierte una región BGR o gris en un lote float32 de forma (1, 28, 28)."""
    if imagen is None or imagen.size == 0 or min(imagen.shape[:2]) < 3:
        raise ValueError("Usa una imagen o un recorte de al menos 3 × 3 píxeles.")

    gris = cv2.cvtColor(imagen, cv2.COLOR_BGR2GRAY) if imagen.ndim == 3 else imagen
    # El borde estima el fondo si la prenda queda dentro del recuadro.
    borde = np.concatenate((gris[0], gris[-1], gris[:, 0], gris[:, -1]))
    fondo = int(np.median(borde))
    diferencia = cv2.absdiff(gris, np.full_like(gris, fondo))
    if diferencia.max() < 12:
        raise ValueError("Hay muy poco contraste. Coloca la prenda sobre un fondo liso que contraste.")

    _, mascara = cv2.threshold(diferencia, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    cantidad, etiquetas, regiones, _ = cv2.connectedComponentsWithStats(mascara)
    # El componente mayor suele corresponder a la prenda en un fondo sencillo.
    if cantidad > 1:
        principal = 1 + int(np.argmax(regiones[1:, cv2.CC_STAT_AREA]))
        x, y, ancho, alto, area = regiones[principal]
        if area >= max(4, mascara.size * 0.01):
            diferencia = np.where(etiquetas == principal, diferencia, 0)[y:y + alto, x:x + ancho]

    # La diferencia absoluta produce una prenda clara tanto con fondo claro como oscuro.
    prenda = np.round(diferencia.astype(np.float32) * (255.0 / diferencia.max())).astype(np.uint8)
    alto, ancho = prenda.shape
    escala = 24 / max(alto, ancho)
    ancho_nuevo, alto_nuevo = max(1, round(ancho * escala)), max(1, round(alto * escala))
    interpolacion = cv2.INTER_AREA if escala < 1 else cv2.INTER_LINEAR
    prenda = cv2.resize(prenda, (ancho_nuevo, alto_nuevo), interpolation=interpolacion)
    lienzo = np.zeros((28, 28), dtype=np.float32)
    x, y = (28 - ancho_nuevo) // 2, (28 - alto_nuevo) // 2
    lienzo[y:y + alto_nuevo, x:x + ancho_nuevo] = prenda / 255.0
    return lienzo[np.newaxis, :, :]
