from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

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
# 2. CARGA DEL DATASET
# ==========================================

df = pd.read_csv(
    RUTA_CSV,
    on_bad_lines="warn",
    dtype={"id": "string"}
)

print("=" * 65)
print("SELECCIÓN DE CATEGORÍAS - MODELO V2")
print("=" * 65)

print(f"\nRegistros originales: {len(df)}")

# ==========================================
# 3. LIMPIEZA INICIAL
# ==========================================

df = df.dropna(
    subset=["id", "articleType"]
).copy()

df = df.drop_duplicates(
    subset=["id"]
).copy()

df["id"] = df["id"].str.strip()

df["articleType"] = (
    df["articleType"]
    .astype("string")
    .str.strip()
)

archivos = {
    archivo.stem: archivo.name
    for archivo in RUTA_IMAGENES.iterdir()
    if archivo.is_file()
    and archivo.suffix.lower() in {
        ".jpg", ".jpeg", ".png"
    }
}

df["archivo"] = df["id"].map(archivos)

df = df[df["archivo"].notna()].copy()

print(f"Registros con imágenes disponibles: {len(df)}")

# ==========================================
# 4. CATEGORÍAS PROPUESTAS
# ==========================================

CATEGORIAS = {
    "camiseta": ["Tshirts"],
    "camisa": ["Shirts"],
    "top": ["Tops"],
    "pantalon": ["Jeans", "Trousers", "Track Pants"],
    "short": ["Shorts"],
    "sueter": ["Sweaters"],
    "sudadera": ["Sweatshirts"],
    "abrigo": ["Jackets", "Coats"],
    "vestido": ["Dresses"],
    "falda": ["Skirts"],
    "zapatilla": ["Sports Shoes"],
    "zapato_casual": ["Casual Shoes"],
    "zapato_formal": ["Formal Shoes"],
    "sandalia": ["Sandals", "Flip Flops"],
    "bolso": ["Handbags"],
    "mochila": ["Backpacks"],
    "botin": ["Boots"]
}

# ==========================================
# 5. MAPEO DE CATEGORÍAS
# ==========================================

mapa_categorias = {
    etiqueta.casefold(): categoria
    for categoria, etiquetas in CATEGORIAS.items()
    for etiqueta in etiquetas
}

df["categoria"] = (
    df["articleType"]
    .str.casefold()
    .map(mapa_categorias)
)

df_seleccionado = df[
    df["categoria"].notna()
].copy()

# ==========================================
# 6. VERIFICAR CATEGORÍAS ORIGINALES
# ==========================================

print("\nETIQUETAS ORIGINALES DEL DATASET:\n")

conteos = (
    df["articleType"]
    .str.casefold()
    .value_counts()
)

for categoria, etiquetas in CATEGORIAS.items():

    print(f"\nCategoría propuesta: {categoria}")

    for etiqueta in etiquetas:

        cantidad = int(
            conteos.get(etiqueta.casefold(), 0)
        )

        estado = (
            "Disponible"
            if cantidad > 0
            else "No encontrada"
        )

        print(
            f"  {etiqueta}: "
            f"{cantidad} imágenes - {estado}"
        )

# ==========================================
# 7. DISTRIBUCIÓN DE CATEGORÍAS
# ==========================================

distribucion = (
    df_seleccionado["categoria"]
    .value_counts()
    .reindex(CATEGORIAS.keys(), fill_value=0)
    .sort_values(ascending=False)
)

resumen = distribucion.rename(
    "cantidad"
).rename_axis("categoria").reset_index()

print("\n" + "=" * 65)
print("DISTRIBUCIÓN DE CATEGORÍAS SELECCIONADAS")
print("=" * 65)

print(resumen.to_string(index=False))

print(
    f"\nTotal de imágenes seleccionadas: "
    f"{len(df_seleccionado)}"
)

print(
    f"Categorías disponibles: "
    f"{df_seleccionado['categoria'].nunique()}"
)

# ==========================================
# 8. REVISIÓN DEL EQUILIBRIO
# ==========================================

MINIMO_IMAGENES = 300

print("\nREVISIÓN DE CANTIDAD POR CATEGORÍA:")

for categoria, cantidad in distribucion.items():

    if cantidad == 0:
        estado = "SIN IMÁGENES"

    elif cantidad < MINIMO_IMAGENES:
        estado = "REQUIERE MÁS IMÁGENES"

    else:
        estado = "CANTIDAD INICIAL ACEPTABLE"

    print(
        f"{categoria:20} | "
        f"{cantidad:5} | {estado}"
    )

# ==========================================
# 9. GRÁFICA DE DISTRIBUCIÓN
# ==========================================

figura, eje = plt.subplots(
    figsize=(12, 8)
)

datos_grafica = distribucion.sort_values()

colores = [
    "seagreen" if cantidad >= MINIMO_IMAGENES
    else "coral"
    for cantidad in datos_grafica
]

barras = eje.barh(
    datos_grafica.index,
    datos_grafica.values,
    color=colores,
    edgecolor="black"
)

eje.bar_label(barras, padding=4)

eje.axvline(
    MINIMO_IMAGENES,
    color="red",
    linestyle="--",
    label="Referencia inicial: 300 imágenes"
)

eje.set_title(
    "Distribución de categorías - Modelo V2"
)

eje.set_xlabel("Cantidad de imágenes")
eje.set_ylabel("Categoría")

eje.grid(
    axis="x",
    alpha=0.2
)

eje.legend()
eje.margins(x=0.12)

figura.tight_layout()

figura.savefig(
    RUTA_RESULTADOS / "categorias_modelo_v2.png",
    dpi=200
)

# ==========================================
# 10. EXPORTAR RESULTADOS
# ==========================================

resumen.to_csv(
    RUTA_RESULTADOS / "resumen_categorias_v2.csv",
    index=False,
    encoding="utf-8-sig"
)

df_seleccionado.to_csv(
    RUTA_RESULTADOS / "categorias_seleccionadas.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\n" + "=" * 65)
print("SELECCIÓN PRELIMINAR FINALIZADA")
print("=" * 65)

print(
    f"\nResultados guardados en: "
    f"{RUTA_RESULTADOS}"
)

plt.show()