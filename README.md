# Detector de ropa

Proyecto académico de clasificación de prendas. La operación 04 usa MobileNetV2 y clasifica una foto en una de 16 categorías. Las operaciones 01 a 03 incluyen los ejercicios de Fashion MNIST, regresión lineal y predicción con cámara.

## Instalación en Windows

Instala Git y Python 3.12 de 64 bits. El entorno original usa Python 3.12.2. Ejecuta los comandos desde PowerShell.

```powershell
git clone --branch mejora-modelo https://github.com/Natewb26/detector_de_ropa.git
cd detector_de_ropa
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe verificar_entorno.py
.\.venv\Scripts\python.exe -m pip check
```

En VS Code, usa **Python: Select Interpreter** y elige `.venv\Scripts\python.exe`. Los comandos llaman directamente a ese intérprete, así que funcionan aunque PowerShell bloquee la activación del entorno virtual.

En Linux, crea el entorno con `python3.12 -m venv .venv` y usa `./.venv/bin/python` en los comandos. Los ejemplos y la comprobación se hicieron en Windows.

## Clasificar una foto con el modelo V2

Guarda una foto de una prenda en `imagenes/prenda.jpg` o pasa la ruta de tu propia imagen. Procura usar un fondo liso y mostrar una sola prenda.

```powershell
.\.venv\Scripts\python.exe operacion_04/06_prediccion_imagen.py "imagenes/prenda.jpg"
```

La predicción usa estos tres archivos del repositorio y se puede ejecutar directamente tras instalar las dependencias.

- `modelos/fashion_mobilenet.keras`
- `resultados/modelo_v2/configuracion_v2.json`
- `resultados/modelo_v2/categorias_v2.json`

El script muestra las tres categorías con mayor puntuación y guarda la visualización en `resultados/modelo_v2/predicciones_imagenes/`. Cierra la ventana del gráfico para terminar. El [resultado de la evaluación guardada](resultados/modelo_v2/evaluacion_test_v2.json) registra un 86,10 % de aciertos en 2280 imágenes del conjunto de prueba.

## Preparar el dataset, entrenar y evaluar el modelo V2

Descarga [Fashion Product Images (Small) de Param Aggarwal](https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-small). Extrae el archivo y coloca `styles.csv` y la carpeta `images` bajo `datasets/fashion_product/`. Si el ZIP contiene una carpeta `myntradataset`, toma los archivos de dentro.

```text
datasets/
  fashion_product/
    styles.csv
    images/
      1163.jpg
      ...
```

Ejecuta los comandos en orden. Cierra cada ventana de Matplotlib antes de pasar al siguiente paso.

```powershell
.\.venv\Scripts\python.exe operacion_04/01_analizar_dataset.py
.\.venv\Scripts\python.exe operacion_04/02_seleccionar_categorias.py
.\.venv\Scripts\python.exe operacion_04/03_preparar_dataset.py
.\.venv\Scripts\python.exe operacion_04/04_entrenar_modelo_v2.py
.\.venv\Scripts\python.exe operacion_04/05_evaluar_modelo_v2.py
```

El paso 03 genera `datasets/dataset_procesado/` con `train`, `validation` y `test`. Si quieres regenerarlo y ya existe, renómbralo primero para conservar una copia. Si ya tienes ese dataset procesado, cópialo en esa ruta y empieza en el paso 04 para entrenar o en el 05 para evaluar el modelo incluido. La primera ejecución del entrenamiento puede necesitar Internet para descargar los pesos de ImageNet.

Puedes añadir `--prueba` al paso 04 para un entrenamiento corto que genera `modelos/fashion_mobilenet_prueba.keras` y escribe sus resultados en `resultados/modelo_v2/prueba_entrenamiento/`. El entrenamiento completo actualiza el modelo y los JSON usados para predecir. Guarda una copia de los tres si quieres conservar la versión anterior en esa computadora.

## Ejercicios anteriores

| Operación | Qué hace |
| --- | --- |
| `operacion_01` | Explora Fashion MNIST y entrena el modelo de 10 clases. Keras descarga los datos en la primera ejecución. |
| `operacion_02` | Ajusta una regresión lineal de temperatura y ventas. |
| `operacion_03` | Clasifica fotos o capturas de cámara usando el modelo Fashion MNIST incluido. |

Consulta [COMANDOS.txt](COMANDOS.txt) para los comandos de estos ejercicios. En la cámara, pulsa **Espacio** para clasificar y **Esc** o **Q** para salir.

## Usar el proyecto en otra computadora

Clona el repositorio y crea un entorno virtual nuevo con los pasos de instalación. Si ya lo clonaste en la rama `mejora-modelo`, actualízalo con `git pull --ff-only origin mejora-modelo`. El dataset original y procesado, las fotos locales, el entorno virtual y el modelo de prueba quedan fuera de Git. Para conservar tus fotos o una copia exacta del dataset procesado, transfiere esas carpetas aparte.
