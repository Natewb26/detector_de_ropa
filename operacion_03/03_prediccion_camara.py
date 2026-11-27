import argparse
import unicodedata

import cv2
import numpy as np

from clasificacion import cargar_modelo, predecir
from preprocesamiento import preprocesar


VENTANA = "Fashion MNIST - Camara"
UMBRAL_PUNTUACION = 0.60


def mostrar_camara(modelo):
    camara = cv2.VideoCapture(0)
    try:
        if not camara.isOpened():
            raise RuntimeError("No se pudo abrir la cámara. Revisa los permisos y si otra aplicación la está usando.")

        estado = "Coloca la prenda dentro del recuadro"
        vista = None
        color = (255, 255, 255)
        while True:
            exito, cuadro = camara.read()
            if not exito or cuadro is None:
                raise RuntimeError("No se pudo leer el video de la cámara.")

            alto, ancho = cuadro.shape[:2]
            lado = min(alto, ancho) * 3 // 5
            x, y = (ancho - lado) // 2, (alto - lado) // 2
            pantalla = cuadro.copy()
            cv2.rectangle(pantalla, (x, y), (x + lado - 1, y + lado - 1), (0, 220, 0), 2)
            cv2.rectangle(pantalla, (0, 0), (ancho, 60), (0, 0, 0), -1)
            cv2.putText(pantalla, "ESPACIO: clasificar | ESC o Q: salir", (10, 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(pantalla, estado, (10, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
            cv2.imshow(VENTANA, pantalla)
            if vista is not None:
                cv2.imshow("Entrada de 28 x 28", vista)

            tecla = cv2.waitKey(1) & 0xFF
            if tecla in (27, ord("q"), ord("Q")) or cv2.getWindowProperty(VENTANA, cv2.WND_PROP_VISIBLE) < 1:
                break
            if tecla == ord(" "):
                try:
                    # Usa el cuadro original para evitar que el recuadro altere la predicción.
                    entrada = preprocesar(cuadro[y:y + lado, x:x + lado])
                    (_, categoria), puntuacion = predecir(modelo, entrada)[0]
                    categoria = unicodedata.normalize("NFKD", categoria).encode("ascii", "ignore").decode("ascii")
                    estado = f"{categoria} | Softmax {puntuacion:.1%}"
                    color = (255, 255, 255)
                    if puntuacion < UMBRAL_PUNTUACION:
                        estado += " | Puntuacion baja"
                        color = (0, 220, 255)
                    pixeles = np.round(entrada[0] * 255).astype(np.uint8)
                    vista = cv2.resize(pixeles, (168, 168), interpolation=cv2.INTER_NEAREST)
                except ValueError:
                    estado, color = "Aumenta el contraste y vuelve a capturar", (0, 220, 255)
                    if vista is not None:
                        vista = np.zeros_like(vista)
    finally:
        camara.release()
        cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description="Clasifica prendas desde la cámara al pulsar ESPACIO.")
    parser.parse_args()
    try:
        mostrar_camara(cargar_modelo())
    except (OSError, RuntimeError, ValueError, cv2.error) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
