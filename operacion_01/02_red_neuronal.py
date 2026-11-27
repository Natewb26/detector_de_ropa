import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt


RAIZ = Path(__file__).resolve().parents[1]
RUTA_MODELO = RAIZ / "modelos" / "fashion_mnist.keras"
RUTA_HISTORIAL = RAIZ / "resultados" / "fashion_mnist_historial.json"
RUTA_GRAFICA = RAIZ / "resultados" / "fashion_mnist_entrenamiento.png"


def guardar_graficas(historial):
    epocas = range(1, len(historial["accuracy"]) + 1)
    figura, ejes = plt.subplots(1, 2, figsize=(14, 5), layout="constrained")

    for eje, metrica, titulo in zip(
        ejes, ("accuracy", "loss"), ("Exactitud (accuracy)", "Pérdida")
    ):
        eje.plot(epocas, historial[metrica], marker="o", label="Entrenamiento")
        eje.plot(epocas, historial[f"val_{metrica}"], marker="o", label="Validación")
        eje.set(title=titulo, xlabel="Épocas", xticks=list(epocas))
        eje.legend()
        eje.grid(alpha=0.3)

    figura.savefig(RUTA_GRAFICA, dpi=220)


def entrenar(validacion_independiente):
    import keras

    (imagenes_entrenamiento, etiquetas_entrenamiento), (imagenes_prueba, etiquetas_prueba) = (
        keras.datasets.fashion_mnist.load_data()
    )
    imagenes_entrenamiento = imagenes_entrenamiento.astype("float32") / 255.0
    imagenes_prueba = imagenes_prueba.astype("float32") / 255.0

    if validacion_independiente:
        from sklearn.model_selection import train_test_split

        imagenes_entrenamiento, imagenes_validacion, etiquetas_entrenamiento, etiquetas_validacion = (
            train_test_split(
                imagenes_entrenamiento, etiquetas_entrenamiento,
                test_size=0.1, random_state=42, stratify=etiquetas_entrenamiento,
            )
        )
    else:
        imagenes_validacion, etiquetas_validacion = imagenes_prueba, etiquetas_prueba

    modelo = keras.Sequential([
        keras.Input(shape=(28, 28)),
        keras.layers.Flatten(),
        keras.layers.Dense(128, activation="relu"),
        keras.layers.Dense(10, activation="softmax"),
    ])
    modelo.summary()
    modelo.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    historial = modelo.fit(
        imagenes_entrenamiento,
        etiquetas_entrenamiento,
        epochs=10,
        validation_data=(imagenes_validacion, etiquetas_validacion),
    )
    perdida, exactitud = modelo.evaluate(imagenes_prueba, etiquetas_prueba, verbose=0)
    print(f"Prueba | Pérdida {perdida:.4f} | Exactitud {exactitud:.2%}")

    RUTA_MODELO.parent.mkdir(exist_ok=True)
    RUTA_HISTORIAL.parent.mkdir(exist_ok=True)
    modelo.save(RUTA_MODELO)
    datos = {
        "validacion": "independiente" if validacion_independiente else "conjunto_de_prueba",
        "evaluacion_prueba": {"loss": perdida, "accuracy": exactitud},
        "historial": historial.history,
    }
    RUTA_HISTORIAL.write_text(json.dumps(datos, indent=2) + "\n", encoding="utf-8")
    guardar_graficas(historial.history)
    for ruta in (RUTA_MODELO, RUTA_HISTORIAL, RUTA_GRAFICA):
        print(f"Guardado en {ruta}")


def main():
    parser = argparse.ArgumentParser(description="Entrena Fashion MNIST o consulta su gráfica guardada.")
    modo = parser.add_mutually_exclusive_group()
    modo.add_argument("--ver-graficas", action="store_true", help="Abre el PNG existente.")
    modo.add_argument(
        "--validacion-independiente", action="store_true",
        help="Reserva el 10 %% del conjunto de entrenamiento para validación.",
    )
    parser.add_argument("--sin-ventana", action="store_true", help="Omite la ventana de Matplotlib.")
    argumentos = parser.parse_args()

    if argumentos.ver_graficas:
        if not RUTA_GRAFICA.is_file():
            parser.exit(1, "Todavía no existe la gráfica. Ejecuta primero el entrenamiento.\n")
        _, eje = plt.subplots(figsize=(14, 5), layout="constrained")
        eje.imshow(plt.imread(RUTA_GRAFICA))
        eje.axis("off")
        print(f"Gráfica guardada en {RUTA_GRAFICA}")
    else:
        entrenar(argumentos.validacion_independiente)

    if not argumentos.sin_ventana:
        plt.show()
    plt.close("all")


if __name__ == "__main__":
    main()
