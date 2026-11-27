import argparse
from pathlib import Path

import cv2
import matplotlib.pyplot as plt

from preprocesamiento import leer_imagen, preprocesar


def main():
    parser = argparse.ArgumentParser(description="Muestra cómo se transforma una imagen para Fashion MNIST.")
    parser.add_argument("imagen", type=Path, help="Ruta a una imagen local.")
    parser.add_argument("--sin-ventana", action="store_true", help="Omite la ventana de Matplotlib.")
    argumentos = parser.parse_args()

    try:
        original = leer_imagen(argumentos.imagen)
        entrada = preprocesar(original)
    except (OSError, ValueError, cv2.error) as error:
        parser.exit(1, f"{error}\n")

    print(f"Entrada del modelo: {entrada.shape}, {entrada.dtype}, rango {entrada.min():.2f}–{entrada.max():.2f}")
    figura, ejes = plt.subplots(1, 2, figsize=(8, 4), layout="constrained")
    ejes[0].imshow(cv2.cvtColor(original, cv2.COLOR_BGR2RGB))
    ejes[0].set_title("Original")
    ejes[1].imshow(entrada[0], cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    ejes[1].set_title("Entrada de 28 × 28")
    for eje in ejes:
        eje.axis("off")
    if not argumentos.sin_ventana:
        plt.show()
    plt.close(figura)


if __name__ == "__main__":
    main()
