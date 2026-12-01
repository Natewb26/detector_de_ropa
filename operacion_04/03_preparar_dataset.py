from pathlib import Path
import hashlib
import shutil

import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image

# ==========================================
# 1. CONFIGURACIÓN DE RUTAS
# ==========================================

RAIZ = Path(__file__).resolve().parents[1]

RUTA_IMAGENES = (
    RAIZ / "datasets" / "fashion_product" / "images"
)

RUTA_RESULTADOS = RAIZ / "resultados" / "modelo_v2"

RUTA_CSV = (
    RUTA_RESULTADOS / "categorias_seleccionadas.csv"
)

RUTA_DESTINO = (
    RAIZ / "datasets" / "dataset_procesado"
)

RUTA_RESULTADOS.mkdir(
    parents=True, exist_ok=True
)

RUTA_DESTINO.mkdir(
    parents=True, exist_ok=True
)

SEMILLA = 42
MAXIMO_IMAGENES = 1500

# ==========================================
# 2. VERIFICACIÓN DE ARCHIVOS
# ==========================================

if not RUTA_CSV.is_file():
    raise FileNotFoundError(
        "Primero ejecuta 02_seleccionar_categorias.py"
    )

if any(RUTA_DESTINO.iterdir()):
    raise RuntimeError(
        "dataset_procesado debe estar vacío "
        "antes de generar una nueva división."
    )

df = pd.read_csv(
    RUTA_CSV,
    dtype={"id": "string"}
)

df = df.dropna(
    subset=["archivo", "categoria"]
).copy()

df = df.drop_duplicates(
    subset=["archivo"]
).copy()

print("=" * 65)
print("PREPARACIÓN DEL DATASET - MODELO V2")
print("=" * 65)

print(f"\nImágenes candidatas: {len(df)}")

# ==========================================
# 3. VALIDACIÓN DE IMÁGENES
# ==========================================

registros_validos = []
imagenes_danadas = 0

print("\nVerificando fotografías...")

for posicion, (_, fila) in enumerate(
    df.iterrows(), start=1
):

    ruta = RUTA_IMAGENES / fila["archivo"]

    try:
        with Image.open(ruta) as imagen:

            imagen = imagen.convert("RGB")
            imagen.load()

            # Identificar imágenes con píxeles idénticos
            contenido = (
                str(imagen.size).encode()
                + imagen.tobytes()
            )

            huella = hashlib.sha256(
                contenido
            ).hexdigest()

        registros_validos.append({
            "archivo": fila["archivo"],
            "categoria": fila["categoria"],
            "hash": huella
        })

    except (OSError, ValueError):
        imagenes_danadas += 1

    if posicion % 1000 == 0:
        print(
            f"Verificadas: {posicion}/{len(df)}"
        )

df_valido = pd.DataFrame(registros_validos)

if df_valido.empty:
    raise ValueError(
        "No se encontraron imágenes válidas."
    )

# ==========================================
# 4. ELIMINACIÓN DE DUPLICADOS
# ==========================================

# Detectar imágenes idénticas con etiquetas
# de categorías diferentes.

conflictos = (
    df_valido.groupby("hash")["categoria"]
    .nunique()
)

hash_conflictivos = conflictos[
    conflictos > 1
].index

cantidad_anterior = len(df_valido)

df_valido = df_valido[
    ~df_valido["hash"].isin(hash_conflictivos)
].copy()

imagenes_conflictivas = (
    cantidad_anterior - len(df_valido)
)

cantidad_anterior = len(df_valido)

df_valido = df_valido.drop_duplicates(
    subset=["hash"]
).copy()

duplicados = cantidad_anterior - len(df_valido)

print("\nRESULTADOS DE LA LIMPIEZA:")

print(f"Imágenes dañadas: {imagenes_danadas}")
print(f"Imágenes duplicadas: {duplicados}")

print(
    f"Imágenes con etiquetas conflictivas: "
    f"{imagenes_conflictivas}"
)

print(
    f"Imágenes válidas: {len(df_valido)}"
)

# ==========================================
# 5. EQUILIBRIO DE CATEGORÍAS
# ==========================================

grupos = []

print("\nEQUILIBRIO DE CATEGORÍAS:")

for categoria, grupo in df_valido.groupby(
    "categoria"
):

    cantidad = min(
        len(grupo),
        MAXIMO_IMAGENES
    )

    seleccionado = grupo.sample(
        n=cantidad,
        random_state=SEMILLA
    )

    grupos.append(seleccionado)

    print(
        f"{categoria:20} | "
        f"Original: {len(grupo):5} | "
        f"Seleccionadas: {cantidad:5}"
    )

if not grupos:
    raise ValueError(
        "No existen categorías disponibles."
    )

df_equilibrado = pd.concat(
    grupos,
    ignore_index=True
)

print(
    f"\nTotal de imágenes seleccionadas: "
    f"{len(df_equilibrado)}"
)

# ==========================================
# 6. DIVISIÓN DEL DATASET
# ==========================================

registros_finales = []

for categoria, grupo in df_equilibrado.groupby(
    "categoria"
):

    grupo = grupo.sample(
        frac=1,
        random_state=SEMILLA
    ).reset_index(drop=True)

    total = len(grupo)

    if total < 3:
        raise ValueError(
            f"La categoría {categoria} "
            "no tiene suficientes imágenes."
        )

    cantidad_train = min(
        total - 2,
        max(1, int(total * 0.70))
    )

    cantidad_val = min(
        total - cantidad_train - 1,
        max(1, int(total * 0.15))
    )

    conjuntos = {
        "train": grupo.iloc[:cantidad_train],

        "validation": grupo.iloc[
            cantidad_train:
            cantidad_train + cantidad_val
        ],

        "test": grupo.iloc[
            cantidad_train + cantidad_val:
        ]
    }

    for conjunto, datos in conjuntos.items():

        for _, fila in datos.iterrows():

            registros_finales.append({
                "archivo": fila["archivo"],
                "categoria": categoria,
                "conjunto": conjunto,
                "hash": fila["hash"]
            })

df_final = pd.DataFrame(registros_finales)

# ==========================================
# 7. ORGANIZACIÓN DE IMÁGENES
# ==========================================

print("\nOrganizando las imágenes...")

for posicion, (_, fila) in enumerate(
    df_final.iterrows(), start=1
):

    carpeta_destino = (
        RUTA_DESTINO
        / fila["conjunto"]
        / fila["categoria"]
    )

    carpeta_destino.mkdir(
        parents=True,
        exist_ok=True
    )

    origen = RUTA_IMAGENES / fila["archivo"]
    destino = carpeta_destino / fila["archivo"]

    shutil.copy2(origen, destino)

    if posicion % 1000 == 0:
        print(
            f"Copiadas: {posicion}/{len(df_final)}"
        )

# ==========================================
# 8. RESUMEN DE LOS CONJUNTOS
# ==========================================

resumen = pd.crosstab(
    df_final["categoria"],
    df_final["conjunto"]
)

resumen = resumen.reindex(
    columns=["train", "validation", "test"],
    fill_value=0
)

resumen["total"] = resumen.sum(axis=1)

print("\n" + "=" * 65)
print("DISTRIBUCIÓN FINAL DEL DATASET")
print("=" * 65)

print(resumen.to_string())

print("\nTOTALES GENERALES:")
print(resumen.sum())

# ==========================================
# 9. EXPORTAR RESULTADOS
# ==========================================

resumen.to_csv(
    RUTA_RESULTADOS / "distribucion_final_v2.csv",
    encoding="utf-8-sig"
)

df_final.to_csv(
    RUTA_RESULTADOS / "dataset_final_v2.csv",
    index=False,
    encoding="utf-8-sig"
)

# ==========================================
# 10. GRÁFICA DE DISTRIBUCIÓN
# ==========================================

figura, eje = plt.subplots(
    figsize=(13, 9)
)

resumen_grafica = resumen[
    ["train", "validation", "test"]
].copy()

resumen_grafica.columns = [
    "Entrenamiento",
    "Validación",
    "Prueba"
]

resumen_grafica.plot(
    kind="barh",
    stacked=True,
    ax=eje,
    color=[
        "steelblue",
        "seagreen",
        "darkorange"
    ],
    edgecolor="black"
)

eje.set_title(
    "Distribución final del dataset - Modelo V2"
)

eje.set_xlabel("Cantidad de imágenes")
eje.set_ylabel("Categoría")

eje.grid(
    axis="x",
    alpha=0.2
)

figura.tight_layout()

figura.savefig(
    RUTA_RESULTADOS / "dataset_preparado_v2.png",
    dpi=200
)

print("\n" + "=" * 65)
print("PREPARACIÓN DEL DATASET FINALIZADA")
print("=" * 65)

print(f"\nDataset preparado: {RUTA_DESTINO}")
print(f"Resultados: {RUTA_RESULTADOS}")

plt.show()