import argparse
from pathlib import Path

import cv2
import matplotlib.pyplot as plt

from clasificacion import cargar_modelo, predecir
from preprocesamiento import leer_imagen, preprocesar


def main():
    parser = argparse.ArgumentParser(description="Clasifica una imagen con el modelo de Fashion MNIST.")
    parser.add_argument("imagen", type=Path, help="Ruta a una imagen local.")
    parser.add_argument("--sin-ventana", action="store_true", help="Muestra solo los resultados en consola.")
    argumentos = parser.parse_args()

    try:
        original = leer_imagen(argumentos.imagen)
        entrada = preprocesar(original)
        mejores = predecir(cargar_modelo(), entrada)
    except (OSError, ValueError, cv2.error) as error:
        parser.exit(1, f"{error}\n")

    resultados = [
        f"{puesto}. {espanol} ({original_ingles}) — {puntuacion:.1%}"
        for puesto, ((original_ingles, espanol), puntuacion) in enumerate(mejores, 1)
    ]
    print("Tres categorías con mayor puntuación Softmax:")
    print("\n".join(resultados))
    if argumentos.sin_ventana:
        return

    figura, ejes = plt.subplots(1, 2, figsize=(10, 6), layout="constrained")
    figura.suptitle("Puntuaciones Softmax\n" + "\n".join(resultados))
    ejes[0].imshow(cv2.cvtColor(original, cv2.COLOR_BGR2RGB))
    ejes[0].set_title("Original")
    ejes[1].imshow(entrada[0], cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    ejes[1].set_title("Entrada de 28 × 28")
    for eje in ejes:
        eje.axis("off")
    plt.show()
    plt.close(figura)


if __name__ == "__main__":
    main()
