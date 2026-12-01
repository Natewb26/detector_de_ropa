from pathlib import Path
import random

import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image

# ==========================================
# 1. CONFIGURACIÓN DE RUTAS
# ==========================================

RAIZ = Path(__file__).resolve().parents[1]

RUTA_DATASET = RAIZ / "datasets" / "fashion_product"
RUTA_IMAGENES = RUTA_DATASET / "images"
RUTA_CSV = RUTA_DATASET / "styles.csv"

RUTA_RESULTADOS = RAIZ / "resultados" / "modelo_v2"
RUTA_RESULTADOS.mkdir(parents=True, exist_ok=True)

# ==========================================
# 2. VERIFICACIÓN DEL DATASET
# ==========================================

if not RUTA_CSV.is_file():
    raise FileNotFoundError(
        f"No se encontró styles.csv en: {RUTA_CSV}"
    )

if not RUTA_IMAGENES.is_dir():
    raise FileNotFoundError(
        f"No se encontró la carpeta: {RUTA_IMAGENES}"
    )

# ==========================================
# 3. CARGA DEL DATASET
# ==========================================

df = pd.read_csv(
    RUTA_CSV,
    on_bad_lines="warn"
)

columnas_requeridas = {
    "id",
    "masterCategory",
    "subCategory",
    "articleType"
}

if not columnas_requeridas.issubset(df.columns):
    raise ValueError(
        "El CSV no contiene todas las columnas requeridas."
    )

print("=" * 60)
print("ANÁLISIS DEL DATASET FASHION PRODUCT IMAGES")
print("=" * 60)

print(f"\nTotal de registros: {len(df)}")
print(f"Total de columnas: {len(df.columns)}")

print("\nColumnas disponibles:")
print(df.columns.tolist())

print("\nPrimeros 5 registros:")
print(df.head().to_string())

# ==========================================
# 4. ANÁLISIS DE VALORES NULOS
# ==========================================

print("\nVALORES NULOS POR COLUMNA:")
print(df.isnull().sum())

print("\nIdentificadores duplicados:")
print(df["id"].duplicated().sum())

# ==========================================
# 5. VERIFICACIÓN DE IMÁGENES
# ==========================================

archivos = {
    archivo.stem: archivo
    for archivo in RUTA_IMAGENES.iterdir()
    if archivo.is_file()
    and archivo.suffix.lower() in {
        ".jpg", ".jpeg", ".png"
    }
}

df["ruta_imagen"] = (
    df["id"]
    .astype("string")
    .map(archivos)
)

df["imagen_existe"] = df["ruta_imagen"].notna()

df_valido = df[df["imagen_existe"]].copy()

print("\nVERIFICACIÓN DE IMÁGENES:")
print(f"Archivos encontrados: {len(archivos)}")
print(f"Registros con imagen: {len(df_valido)}")
print(f"Registros sin imagen: {len(df) - len(df_valido)}")

if df_valido.empty:
    raise ValueError(
        "No se encontraron imágenes asociadas al CSV."
    )

# ==========================================
# 6. ANÁLISIS DE CATEGORÍAS
# ==========================================

print("\nCATEGORÍAS PRINCIPALES:")
print(df_valido["masterCategory"].value_counts())

print("\nSUBCATEGORÍAS:")
print(df_valido["subCategory"].value_counts())

print("\nTIPOS DE PRENDAS Y PRODUCTOS:")
print(df_valido["articleType"].value_counts().to_string())

# ==========================================
# 7. ANÁLISIS DE RESOLUCIÓN
# ==========================================

muestra = random.Random(42).sample(
    list(archivos.values()),
    min(500, len(archivos))
)

resoluciones = []
canales = []
errores = 0

for ruta in muestra:
    try:
        with Image.open(ruta) as imagen:
            imagen.load()
            resoluciones.append(imagen.size)
            canales.append(imagen.mode)

    except (OSError, ValueError):
        errores += 1

print("\nRESOLUCIONES DE LAS IMÁGENES (MUESTRA):")
print(pd.Series(resoluciones, dtype="object").value_counts())

print("\nMODOS DE COLOR:")
print(pd.Series(canales, dtype="object").value_counts())

print(f"\nImágenes analizadas: {len(muestra)}")
print(f"Imágenes dañadas en la muestra: {errores}")

# ==========================================
# 8. GRÁFICA DE CATEGORÍAS PRINCIPALES
# ==========================================

categorias = df_valido["masterCategory"].value_counts()

plt.figure(figsize=(10, 6))

categorias.plot(
    kind="bar",
    color="steelblue",
    edgecolor="black"
)

plt.title("Distribución de categorías principales")
plt.xlabel("Categoría")
plt.ylabel("Cantidad de imágenes")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()

plt.savefig(
    RUTA_RESULTADOS / "categorias_principales.png",
    dpi=200
)

# ==========================================
# 9. GRÁFICA DE LOS 20 TIPOS MÁS FRECUENTES
# ==========================================

tipos = df_valido["articleType"].value_counts()

plt.figure(figsize=(12, 8))

tipos.head(20).sort_values().plot(
    kind="barh",
    color="seagreen",
    edgecolor="black"
)

plt.title("20 tipos de productos más frecuentes")
plt.xlabel("Cantidad de imágenes")
plt.ylabel("Tipo de producto")
plt.tight_layout()

plt.savefig(
    RUTA_RESULTADOS / "tipos_productos.png",
    dpi=200
)

# ==========================================
# 10. VISUALIZACIÓN DE IMÁGENES
# ==========================================

muestra_df = df_valido.sample(
    n=min(20, len(df_valido)),
    random_state=42
)

figura, ejes = plt.subplots(
    4, 5, figsize=(14, 10)
)

for eje in ejes.flat:
    eje.axis("off")

for eje, (_, fila) in zip(
    ejes.flat, muestra_df.iterrows()
):
    try:
        with Image.open(fila["ruta_imagen"]) as imagen:
            eje.imshow(imagen.convert("RGB"))
            eje.set_title(
                str(fila["articleType"]),
                fontsize=9
            )

    except (OSError, ValueError):
        eje.set_title("Imagen no válida")

figura.suptitle(
    "Exploración de Fashion Product Images",
    fontsize=16
)

figura.tight_layout()

figura.savefig(
    RUTA_RESULTADOS / "muestra_dataset.png",
    dpi=200
)

# ==========================================
# 11. EXPORTAR RESUMEN
# ==========================================

tipos.rename("cantidad").to_csv(
    RUTA_RESULTADOS / "distribucion_categorias.csv"
)

print("\n" + "=" * 60)
print("ANÁLISIS FINALIZADO")
print("=" * 60)

print(f"\nResultados guardados en: {RUTA_RESULTADOS}")

plt.show()