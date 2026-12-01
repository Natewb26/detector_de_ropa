from pathlib import Path
import json

import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
import keras

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# ==========================================
# 1. CONFIGURACIÓN DE RUTAS
# ==========================================

RAIZ = Path(__file__).resolve().parents[1]

RUTA_DATASET = RAIZ / "datasets" / "dataset_procesado"
RUTA_MODELO = RAIZ / "modelos" / "fashion_mobilenet.keras"
RUTA_RESULTADOS = RAIZ / "resultados" / "modelo_v2"

IMG_SIZE = (160, 160)
BATCH_SIZE = 32

# ==========================================
# 2. VERIFICACIÓN DE ARCHIVOS
# ==========================================

if not RUTA_MODELO.is_file():
    raise FileNotFoundError(
        f"No se encontró el modelo: {RUTA_MODELO}"
    )

if not (RUTA_DATASET / "test").is_dir():
    raise FileNotFoundError(
        "No se encontró la carpeta de prueba."
    )

RUTA_RESULTADOS.mkdir(parents=True, exist_ok=True)

print("=" * 65)
print("EVALUACIÓN DEL MODELO V2 - MOBILENETV2")
print("=" * 65)

print(f"\nModelo: {RUTA_MODELO}")

# ==========================================
# 3. CARGA DEL MODELO
# ==========================================

modelo = keras.models.load_model(RUTA_MODELO)

print("\nModelo cargado correctamente.")

# ==========================================
# 4. CARGA DEL CONJUNTO DE PRUEBA
# ==========================================

test_ds = keras.utils.image_dataset_from_directory(
    RUTA_DATASET / "test",
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    color_mode="rgb",
    pad_to_aspect_ratio=True,
    shuffle=False
)

clases = test_ds.class_names

print("\nCategorías:")
for i, categoria in enumerate(clases):
    print(f"{i:2} - {categoria}")

test_ds = test_ds.prefetch(tf.data.AUTOTUNE)

# ==========================================
# 5. EVALUACIÓN GENERAL
# ==========================================

metricas = modelo.evaluate(
    test_ds,
    verbose=1,
    return_dict=True
)

print("\nRESULTADOS GENERALES:")
print(f"Accuracy de prueba: {metricas['accuracy']:.2%}")
print(f"Loss de prueba: {metricas['loss']:.4f}")

# ==========================================
# 6. PREDICCIONES
# ==========================================

y_true = []
y_pred = []

for imagenes, etiquetas in test_ds:
    predicciones = modelo.predict(imagenes, verbose=0)
    clases_predichas = np.argmax(predicciones, axis=1)

    y_true.extend(etiquetas.numpy())
    y_pred.extend(clases_predichas)

y_true = np.array(y_true)
y_pred = np.array(y_pred)

# ==========================================
# 7. REPORTE DE CLASIFICACIÓN
# ==========================================

reporte_dict = classification_report(
    y_true,
    y_pred,
    target_names=clases,
    output_dict=True,
    zero_division=0
)

reporte_texto = classification_report(
    y_true,
    y_pred,
    target_names=clases,
    zero_division=0
)

print("\nREPORTE DE CLASIFICACIÓN:\n")
print(reporte_texto)

with open(
    RUTA_RESULTADOS / "classification_report_v2.txt",
    "w",
    encoding="utf-8"
) as archivo:
    archivo.write(reporte_texto)

with open(
    RUTA_RESULTADOS / "classification_report_v2.json",
    "w",
    encoding="utf-8"
) as archivo:
    json.dump(reporte_dict, archivo, indent=4, ensure_ascii=False)

# ==========================================
# 8. MATRIZ DE CONFUSIÓN
# ==========================================

matriz = confusion_matrix(y_true, y_pred)

figura, eje = plt.subplots(figsize=(12, 10))

disp = ConfusionMatrixDisplay(
    confusion_matrix=matriz,
    display_labels=clases
)

disp.plot(
    ax=eje,
    cmap="Blues",
    xticks_rotation=45,
    colorbar=False
)

plt.title("Matriz de confusión - Modelo V2")
plt.tight_layout()

plt.savefig(
    RUTA_RESULTADOS / "matriz_confusion_v2.png",
    dpi=200
)

# ==========================================
# 9. MÉTRICAS POR CATEGORÍA
# ==========================================

categorias = []
precision = []
recall = []
f1 = []

for categoria in clases:
    datos = reporte_dict[categoria]
    categorias.append(categoria)
    precision.append(datos["precision"])
    recall.append(datos["recall"])
    f1.append(datos["f1-score"])

x = np.arange(len(categorias))
ancho = 0.25

figura2, eje2 = plt.subplots(figsize=(14, 7))

eje2.bar(x - ancho, precision, ancho, label="Precision")
eje2.bar(x, recall, ancho, label="Recall")
eje2.bar(x + ancho, f1, ancho, label="F1-score")

eje2.set_title("Métricas por categoría - Modelo V2")
eje2.set_xlabel("Categoría")
eje2.set_ylabel("Valor")
eje2.set_xticks(x)
eje2.set_xticklabels(categorias, rotation=45, ha="right")
eje2.legend()
eje2.grid(axis="y", alpha=0.2)

plt.tight_layout()

plt.savefig(
    RUTA_RESULTADOS / "metricas_por_categoria_v2.png",
    dpi=200
)

# ==========================================
# 10. GUARDAR RESUMEN GENERAL
# ==========================================

resumen = {
    "accuracy_test": float(metricas["accuracy"]),
    "loss_test": float(metricas["loss"]),
    "total_imagenes_test": int(len(y_true)),
    "categorias": clases
}

with open(
    RUTA_RESULTADOS / "evaluacion_test_v2.json",
    "w",
    encoding="utf-8"
) as archivo:
    json.dump(resumen, archivo, indent=4, ensure_ascii=False)

print("\n" + "=" * 65)
print("EVALUACIÓN FINALIZADA")
print("=" * 65)

print(f"\nResultados guardados en: {RUTA_RESULTADOS}")

plt.show()