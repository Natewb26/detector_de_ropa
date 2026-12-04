from pathlib import Path
import argparse
import json
import time

import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
import keras

from PIL import Image, ImageOps

# ==========================================
# 1. CONFIGURACIÓN DE RUTAS
# ==========================================

RAIZ = Path(__file__).resolve().parents[1]

RUTA_MODELO = (
    RAIZ / "modelos" / "fashion_mobilenet.keras"
)

RUTA_RESULTADOS = (
    RAIZ / "resultados" / "modelo_v2"
)

RUTA_CONFIG = (
    RUTA_RESULTADOS / "configuracion_v2.json"
)

RUTA_CATEGORIAS = (
    RUTA_RESULTADOS / "categorias_v2.json"
)

UMBRAL_CONFIANZA = 0.60

NOMBRES = {
    "abrigo": "Abrigo",
    "bolso": "Bolso",
    "camisa": "Camisa",
    "camiseta": "Camiseta",
    "falda": "Falda",
    "mochila": "Mochila",
    "pantalon": "Pantalón",
    "sandalia": "Sandalia",
    "short": "Short",
    "sudadera": "Sudadera",
    "sueter": "Suéter",
    "top": "Top",
    "vestido": "Vestido",
    "zapatilla": "Zapatilla deportiva",
    "zapato_casual": "Zapato casual",
    "zapato_formal": "Zapato formal"
}


# ==========================================
# 2. CARGAR MODELO Y CONFIGURACIÓN
# ==========================================

def cargar_recursos():

    for ruta in [
        RUTA_MODELO,
        RUTA_CONFIG,
        RUTA_CATEGORIAS
    ]:

        if not ruta.is_file():
            raise FileNotFoundError(
                f"No se encontró: {ruta}"
            )

    modelo = keras.models.load_model(
        RUTA_MODELO,
        compile=False
    )

    with open(
        RUTA_CONFIG, "r", encoding="utf-8"
    ) as archivo:

        configuracion = json.load(archivo)

    with open(
        RUTA_CATEGORIAS, "r", encoding="utf-8"
    ) as archivo:

        categorias = json.load(archivo)

    dimensiones = tuple(
        configuracion["input_size"][:2]
    )

    if modelo.output_shape[-1] != len(categorias):

        raise ValueError(
            "Las categorías no coinciden con el modelo."
        )

    return modelo, categorias, dimensiones


# ==========================================
# 3. PREPROCESAMIENTO DE IMAGEN
# ==========================================

def preparar_imagen(ruta, dimensiones):

    with Image.open(ruta) as imagen:

        original = ImageOps.exif_transpose(
            imagen
        ).convert("RGB")

    arreglo = np.asarray(
        original,
        dtype=np.float32
    )

    procesada = keras.ops.image.resize(
        arreglo,
        size=dimensiones,
        interpolation="bilinear",
        pad_to_aspect_ratio=True
    )

    procesada = np.asarray(
        procesada,
        dtype=np.float32
    )

    entrada = np.expand_dims(
        procesada,
        axis=0
    )

    # No dividir entre 255.
    # La normalización está incluida en el modelo.

    return original, procesada, entrada


# ==========================================
# 4. REALIZAR PREDICCIÓN
# ==========================================

def predecir(modelo, entrada, categorias):

    inicio = time.perf_counter()

    puntuaciones = modelo(
        entrada,
        training=False
    ).numpy()[0]

    tiempo_ms = (
        time.perf_counter() - inicio
    ) * 1000

    indices = np.argsort(
        puntuaciones
    )[::-1][:3]

    resultados = []

    for indice in indices:

        categoria = categorias[indice]

        resultados.append({
            "categoria": categoria,
            "nombre": NOMBRES.get(
                categoria, categoria
            ),
            "confianza": float(
                puntuaciones[indice]
            )
        })

    return resultados, tiempo_ms


# ==========================================
# 5. VISUALIZACIÓN DE RESULTADOS
# ==========================================

def mostrar_resultados(
    original,
    procesada,
    resultados,
    tiempo_ms,
    ruta
):

    principal = resultados[0]

    figura, ejes = plt.subplots(
        1, 3, figsize=(15, 6)
    )

    figura.suptitle(
        "Clasificador de prendas - MobileNetV2",
        fontsize=17,
        fontweight="bold"
    )

    # Imagen original
    ejes[0].imshow(original)
    ejes[0].set_title("Imagen original")
    ejes[0].axis("off")

    # Imagen preparada para el modelo
    ejes[1].imshow(
        np.clip(
            procesada, 0, 255
        ).astype(np.uint8),
        interpolation="bicubic"
    )

    alto, ancho = procesada.shape[:2]

    ejes[1].set_title(
        f"Imagen procesada\n{ancho} x {alto} RGB"
    )

    ejes[1].axis("off")

    # Tres mejores predicciones
    nombres = [
        item["nombre"]
        for item in resultados
    ]

    porcentajes = [
        item["confianza"] * 100
        for item in resultados
    ]

    color_principal = (
        "seagreen"
        if principal["confianza"] >= UMBRAL_CONFIANZA
        else "darkorange"
    )

    barras = ejes[2].barh(
        nombres,
        porcentajes,
        color=[
            color_principal,
            "steelblue",
            "steelblue"
        ]
    )

    ejes[2].invert_yaxis()
    ejes[2].set_xlim(0, 110)

    ejes[2].bar_label(
        barras,
        fmt="%.2f%%",
        padding=4
    )

    ejes[2].set_title(
        "Resultados de clasificación"
    )

    ejes[2].set_xlabel(
        "Puntuación Softmax (%)"
    )

    ejes[2].grid(
        axis="x", alpha=0.2
    )

    if principal["confianza"] >= UMBRAL_CONFIANZA:

        estado = (
            f"Prenda identificada: "
            f"{principal['nombre']}"
        )

    else:

        estado = (
            f"Predicción poco fiable: "
            f"{principal['nombre']}"
        )

    figura.text(
        0.5,
        0.08,
        estado,
        ha="center",
        fontsize=14,
        fontweight="bold",
        color=color_principal
    )

    figura.text(
        0.5,
        0.035,
        f"Puntuación: {principal['confianza']:.2%}"
        f" | Inferencia: {tiempo_ms:.2f} ms",
        ha="center",
        fontsize=11
    )

    figura.tight_layout(
        rect=[0, 0.13, 1, 0.92]
    )

    destino = (
        RUTA_RESULTADOS / "predicciones_imagenes"
    )

    destino.mkdir(
        parents=True,
        exist_ok=True
    )

    ruta_grafica = (
        destino / f"prediccion_{ruta.stem}.png"
    )

    figura.savefig(
        ruta_grafica,
        dpi=200,
        bbox_inches="tight"
    )

    print(f"\nGráfica guardada: {ruta_grafica}")

    plt.show()
    plt.close(figura)


# ==========================================
# 6. PROGRAMA PRINCIPAL
# ==========================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Clasificación de prendas con MobileNetV2"
        )
    )

    parser.add_argument(
        "imagen",
        type=Path,
        help="Ruta de la imagen que se clasificará"
    )

    args = parser.parse_args()

    ruta = args.imagen

    if not ruta.is_file():
        parser.error(
            f"No se encontró la imagen: {ruta}"
        )

    print("=" * 65)
    print("PREDICCIÓN DE PRENDAS - MODELO V2")
    print("=" * 65)

    modelo, categorias, dimensiones = (
        cargar_recursos()
    )

    print("\nModelo cargado correctamente.")
    print(f"Categorías: {len(categorias)}")
    print(f"Resolución: {dimensiones}")

    original, procesada, entrada = (
        preparar_imagen(ruta, dimensiones)
    )

    # Calentamiento para reducir el efecto
    # de la primera ejecución en la medición.
    modelo(
        tf.zeros_like(entrada),
        training=False
    ).numpy()

    resultados, tiempo_ms = predecir(
        modelo,
        entrada,
        categorias
    )

    print(f"\nImagen: {ruta.name}")

    print("\nMEJORES PREDICCIONES:")

    for posicion, item in enumerate(
        resultados, start=1
    ):

        print(
            f"{posicion}. "
            f"{item['nombre']} - "
            f"{item['confianza']:.2%}"
        )

    principal = resultados[0]

    print("\nRESULTADO FINAL:")

    if principal["confianza"] >= UMBRAL_CONFIANZA:

        print(
            f"Prenda: {principal['nombre']}"
        )

    else:

        print(
            "Advertencia: predicción poco fiable."
        )

        print(
            f"Posible prenda: {principal['nombre']}"
        )

    print(
        f"Puntuación: {principal['confianza']:.2%}"
    )

    print(
        f"Tiempo de inferencia: {tiempo_ms:.2f} ms"
    )

    mostrar_resultados(
        original,
        procesada,
        resultados,
        tiempo_ms,
        ruta
    )


if __name__ == "__main__":
    main()