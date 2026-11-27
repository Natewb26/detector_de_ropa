from pathlib import Path

import numpy as np


RUTA_MODELO = Path(__file__).resolve().parents[1] / "modelos" / "fashion_mnist.keras"
CATEGORIAS = (
    ("T-shirt/top", "Camiseta o top"),
    ("Trouser", "Pantalón"),
    ("Pullover", "Suéter"),
    ("Dress", "Vestido"),
    ("Coat", "Abrigo"),
    ("Sandal", "Sandalia"),
    ("Shirt", "Camisa"),
    ("Sneaker", "Zapatilla deportiva"),
    ("Bag", "Bolso"),
    ("Ankle boot", "Botín"),
)


def cargar_modelo():
    if not RUTA_MODELO.is_file():
        raise FileNotFoundError(
            "Falta modelos/fashion_mnist.keras. Ejecuta primero operacion_01/02_red_neuronal.py."
        )
    import keras

    return keras.models.load_model(RUTA_MODELO, compile=False)


def predecir(modelo, entrada):
    puntuaciones = modelo(entrada, training=False).numpy()[0]
    mejores_indices = np.argsort(-puntuaciones, kind="stable")[:3]
    return [(CATEGORIAS[indice], float(puntuaciones[indice])) for indice in mejores_indices]
