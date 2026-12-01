from pathlib import Path
import argparse
import json
import time

import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
import keras

from keras import layers
from sklearn.utils.class_weight import compute_class_weight

# ==========================================
# 1. CONFIGURACIÓN GENERAL
# ==========================================

RAIZ = Path(__file__).resolve().parents[1]

RUTA_DATASET = RAIZ / "datasets" / "dataset_procesado"
RUTA_MODELOS = RAIZ / "modelos"
RUTA_RESULTADOS = RAIZ / "resultados" / "modelo_v2"

IMG_SIZE = (160, 160)
BATCH_SIZE = 32
SEMILLA = 42


def main():

    parser = argparse.ArgumentParser(
        description="Entrenamiento de MobileNetV2"
    )

    parser.add_argument(
        "--epocas",
        type=int,
        default=20
    )

    parser.add_argument(
        "--prueba",
        action="store_true",
        help="Ejecuta una prueba corta de entrenamiento"
    )

    args = parser.parse_args()

    if args.epocas < 1:
        parser.error("Las épocas deben ser mayores que cero.")

    tf.keras.utils.set_random_seed(SEMILLA)

    # Separar las pruebas del modelo definitivo
    nombre = (
        "fashion_mobilenet_prueba"
        if args.prueba
        else "fashion_mobilenet"
    )

    ruta_modelo = RUTA_MODELOS / f"{nombre}.keras"

    resultados = (
        RUTA_RESULTADOS / "prueba_entrenamiento"
        if args.prueba
        else RUTA_RESULTADOS
    )

    RUTA_MODELOS.mkdir(
        parents=True, exist_ok=True
    )

    resultados.mkdir(
        parents=True, exist_ok=True
    )

    inicio = time.perf_counter()

    print("=" * 65)
    print("ENTRENAMIENTO DEL MODELO V2 - MOBILENETV2")
    print("=" * 65)

    print("\nTensorFlow:", tf.__version__)
    print("GPU:", tf.config.list_physical_devices("GPU"))
    print("Resolución:", IMG_SIZE)
    print("Batch size:", BATCH_SIZE)

    # ==========================================
    # 2. VERIFICACIÓN DEL DATASET
    # ==========================================

    for conjunto in ["train", "validation", "test"]:

        ruta = RUTA_DATASET / conjunto

        if not ruta.is_dir():
            raise FileNotFoundError(
                f"No se encontró: {ruta}"
            )

    # ==========================================
    # 3. CARGA DE IMÁGENES
    # ==========================================

    train_ds = keras.utils.image_dataset_from_directory(
        RUTA_DATASET / "train",
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        color_mode="rgb",
        pad_to_aspect_ratio=True,
        shuffle=True,
        seed=SEMILLA
    )

    clases = train_ds.class_names
    num_clases = len(clases)

    if num_clases != 16:
        raise ValueError(
            f"Se esperaban 16 categorías, "
            f"pero se encontraron {num_clases}."
        )

    val_ds = keras.utils.image_dataset_from_directory(
        RUTA_DATASET / "validation",
        class_names=clases,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        color_mode="rgb",
        pad_to_aspect_ratio=True,
        shuffle=False
    )

    print("\nCATEGORÍAS DEL MODELO:")

    for indice, categoria in enumerate(clases):
        print(f"{indice:2} - {categoria}")

    # ==========================================
    # 4. DATA AUGMENTATION
    # ==========================================

    data_augmentation = keras.Sequential([

        layers.RandomFlip("horizontal"),

        layers.RandomRotation(0.08),

        layers.RandomZoom(
            height_factor=0.15,
            width_factor=0.15
        ),

        layers.RandomTranslation(
            height_factor=0.10,
            width_factor=0.10
        ),

        layers.RandomContrast(0.20),

        layers.RandomBrightness(
            factor=0.20,
            value_range=(0, 255)
        )

    ], name="data_augmentation")

    print("\nData Augmentation configurado.")

    # ==========================================
    # 5. VISUALIZAR DATA AUGMENTATION
    # ==========================================

    figura, ejes = plt.subplots(
        3, 4, figsize=(12, 9)
    )

    for imagenes, etiquetas in train_ds.take(1):

        imagen_original = imagenes[0:1]

        categoria = clases[
            int(etiquetas[0].numpy())
        ]

        for i, eje in enumerate(ejes.flat):

            imagen_aumentada = data_augmentation(
                imagen_original,
                training=True
            )

            imagen = tf.cast(
                tf.clip_by_value(
                    imagen_aumentada[0],
                    0,
                    255
                ),
                tf.uint8
            ).numpy()

            eje.imshow(imagen)
            eje.set_title(f"Variación {i + 1}")
            eje.axis("off")

    figura.suptitle(
        f"Data Augmentation - {categoria}"
    )

    figura.tight_layout()

    figura.savefig(
        resultados / "data_augmentation_v2.png",
        dpi=200
    )

    plt.close(figura)

    # ==========================================
    # 6. CALCULAR PESOS POR CATEGORÍA
    # ==========================================

    etiquetas_train = []

    print("\nDISTRIBUCIÓN DE ENTRENAMIENTO:")

    for indice, categoria in enumerate(clases):

        carpeta = (
            RUTA_DATASET / "train" / categoria
        )

        cantidad = sum(
            1
            for archivo in carpeta.iterdir()
            if archivo.is_file()
            and archivo.suffix.lower() in {
                ".jpg", ".jpeg", ".png"
            }
        )

        if cantidad == 0:
            raise ValueError(
                f"Categoría sin imágenes: {categoria}"
            )

        etiquetas_train.extend(
            [indice] * cantidad
        )

        print(
            f"{categoria:20} | "
            f"{cantidad:5} imágenes"
        )

    pesos = compute_class_weight(
        class_weight="balanced",
        classes=np.arange(num_clases),
        y=np.array(etiquetas_train)
    )

    class_weights = {
        indice: float(peso)
        for indice, peso in enumerate(pesos)
    }

    print("\nPESOS POR CATEGORÍA:")

    for indice, categoria in enumerate(clases):

        print(
            f"{categoria:20} | "
            f"{class_weights[indice]:.4f}"
        )

    # ==========================================
    # 7. CONSTRUCCIÓN DE MOBILENETV2
    # ==========================================

    base_model = keras.applications.MobileNetV2(
        input_shape=(160, 160, 3),
        include_top=False,
        weights="imagenet"
    )

    # Congelar las capas preentrenadas
    base_model.trainable = False

    entrada = keras.Input(
        shape=(160, 160, 3)
    )

    x = data_augmentation(entrada)

    # Normalización de 0-255 a -1 y 1
    x = layers.Rescaling(
        scale=1.0 / 127.5,
        offset=-1
    )(x)

    x = base_model(
        x,
        training=False
    )

    x = layers.GlobalAveragePooling2D()(x)

    x = layers.Dense(
        256,
        activation="relu"
    )(x)

    x = layers.Dropout(0.3)(x)

    salida = layers.Dense(
        num_clases,
        activation="softmax"
    )(x)

    modelo = keras.Model(
        entrada,
        salida,
        name="Fashion_MobileNetV2"
    )

    modelo.summary()

    # ==========================================
    # 8. COMPILACIÓN DEL MODELO
    # ==========================================

    modelo.compile(
        optimizer=keras.optimizers.Adam(
            learning_rate=0.001
        ),

        loss="sparse_categorical_crossentropy",

        metrics=["accuracy"]
    )

    # ==========================================
    # 9. OPTIMIZACIÓN DE CARGA
    # ==========================================

    if args.prueba:

        print("\nMODO DE PRUEBA ACTIVADO")

        train_ds = train_ds.take(5)
        val_ds = val_ds.take(2)

        epocas = 1

    else:

        epocas = args.epocas

    train_ds = train_ds.prefetch(
        tf.data.AUTOTUNE
    )

    val_ds = val_ds.prefetch(
        tf.data.AUTOTUNE
    )

    # ==========================================
    # 10. CALLBACKS
    # ==========================================

    callbacks = [

        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=5,
            restore_best_weights=True
        ),

        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=1e-6
        ),

        keras.callbacks.ModelCheckpoint(
            filepath=str(ruta_modelo),
            monitor="val_loss",
            save_best_only=True
        ),

        keras.callbacks.CSVLogger(
            str(resultados / "registro_entrenamiento.csv")
        ),

        keras.callbacks.TerminateOnNaN()
    ]

    # ==========================================
    # 11. ENTRENAMIENTO
    # ==========================================

    print("\nINICIANDO ENTRENAMIENTO...")
    print("Épocas:", epocas)

    historial = modelo.fit(
        train_ds,

        validation_data=val_ds,

        epochs=epocas,

        class_weight=class_weights,

        callbacks=callbacks
    )

    if not ruta_modelo.is_file():
        raise RuntimeError(
            "No se generó un modelo válido."
        )

    # Recuperar el mejor modelo guardado
    mejor_modelo = keras.models.load_model(
        ruta_modelo
    )

    metricas = mejor_modelo.evaluate(
        val_ds,
        verbose=0,
        return_dict=True
    )

    # ==========================================
    # 12. GRÁFICAS DEL ENTRENAMIENTO
    # ==========================================

    historia = historial.history

    eje_epocas = range(
        1,
        len(historia["accuracy"]) + 1
    )

    figura, ejes = plt.subplots(
        1, 2, figsize=(15, 5)
    )

    ejes[0].plot(
        eje_epocas,
        historia["accuracy"],
        label="Entrenamiento",
        marker="o"
    )

    ejes[0].plot(
        eje_epocas,
        historia["val_accuracy"],
        label="Validación",
        marker="o"
    )

    ejes[0].set_title(
        "Exactitud - MobileNetV2"
    )

    ejes[0].set_xlabel("Épocas")
    ejes[0].set_ylabel("Accuracy")
    ejes[0].legend()
    ejes[0].grid(alpha=0.3)

    ejes[1].plot(
        eje_epocas,
        historia["loss"],
        label="Entrenamiento",
        marker="o"
    )

    ejes[1].plot(
        eje_epocas,
        historia["val_loss"],
        label="Validación",
        marker="o"
    )

    ejes[1].set_title(
        "Pérdida - MobileNetV2"
    )

    ejes[1].set_xlabel("Épocas")
    ejes[1].set_ylabel("Loss")
    ejes[1].legend()
    ejes[1].grid(alpha=0.3)

    figura.tight_layout()

    figura.savefig(
        resultados / "entrenamiento_mobilenet.png",
        dpi=200
    )

    # ==========================================
    # 13. GUARDAR ETIQUETAS Y CONFIGURACIÓN
    # ==========================================

    configuracion = {
        "arquitectura": "MobileNetV2",
        "input_size": [160, 160, 3],
        "categorias": clases,
        "num_clases": num_clases,
        "batch_size": BATCH_SIZE,
        "pesos_iniciales": "imagenet",
        "normalizacion": "incluida_en_el_modelo",
        "rango_entrada": [0, 255],
        "modo_prueba": args.prueba
    }

    with open(
        resultados / "configuracion_v2.json",
        "w",
        encoding="utf-8"
    ) as archivo:

        json.dump(
            configuracion,
            archivo,
            indent=4,
            ensure_ascii=False
        )

    with open(
        resultados / "categorias_v2.json",
        "w",
        encoding="utf-8"
    ) as archivo:

        json.dump(
            clases,
            archivo,
            indent=4,
            ensure_ascii=False
        )

    # ==========================================
    # 14. GUARDAR HISTORIAL Y RESULTADOS
    # ==========================================

    tiempo_total = time.perf_counter() - inicio

    datos = {
        "historial": {
            clave: [float(v) for v in valores]
            for clave, valores in historia.items()
        },

        "epocas_realizadas": len(
            historia["accuracy"]
        ),

        "exactitud_validacion": float(
            metricas["accuracy"]
        ),

        "perdida_validacion": float(
            metricas["loss"]
        ),

        "tiempo_segundos": tiempo_total,

        "modo_prueba": args.prueba
    }

    with open(
        resultados / "historial_v2.json",
        "w",
        encoding="utf-8"
    ) as archivo:

        json.dump(
            datos,
            archivo,
            indent=4,
            ensure_ascii=False
        )

    # ==========================================
    # 15. RESULTADOS FINALES
    # ==========================================

    print("\n" + "=" * 65)
    print("ENTRENAMIENTO FINALIZADO")
    print("=" * 65)

    print(
        f"Exactitud de validación: "
        f"{metricas['accuracy']:.2%}"
    )

    print(
        f"Pérdida de validación: "
        f"{metricas['loss']:.4f}"
    )

    print(
        f"Tiempo total: "
        f"{tiempo_total / 60:.2f} minutos"
    )

    print(f"\nModelo guardado: {ruta_modelo}")
    print(f"Resultados: {resultados}")

    plt.show()


if __name__ == "__main__":
    main()