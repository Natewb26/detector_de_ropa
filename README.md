# RedNeuronal_PY_TF

Proyecto académico para entrenar y evaluar una red neuronal, ajustar una regresión lineal y reutilizar un modelo guardado para clasificar imágenes de prendas. Usa Python 3.12.2, TensorFlow y Keras para la red neuronal, NumPy para los datos, scikit-learn para la regresión, Matplotlib para las gráficas y OpenCV para procesar imágenes y manejar la cámara.

## Estructura

```text
RedNeuronal_PY_TF/
├── .venv/
├── .vscode/settings.json
├── operacion_01/
│   ├── 01_explorar_dataset.py
│   └── 02_red_neuronal.py
├── operacion_02/
│   └── 01_regresion_lineal.py
├── operacion_03/
│   ├── 01_preprocesamiento.py
│   ├── 02_prediccion_imagen.py
│   ├── 03_prediccion_camara.py
│   ├── clasificacion.py
│   └── preprocesamiento.py
├── imagenes/
├── modelos/
├── resultados/
├── verificar_entorno.py
├── requirements.txt
├── COMANDOS.txt
├── README.md
└── .gitignore
```

## Instalación en Windows

Abre la carpeta raíz en VS Code. Si ya tienes `.venv`, usa ese entorno. Si falta, créalo con `py -3.12 -m venv .venv`. La configuración del proyecto apunta al intérprete de `.venv`. Si VS Code ya guardó otra selección, usa **Python: Select Interpreter** en la paleta de comandos y elige `.venv\Scripts\python.exe`. Confirma la ruta en el resultado de `verificar_entorno.py`.

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -r .\requirements.txt
python .\verificar_entorno.py
```

[COMANDOS.txt](COMANDOS.txt) reúne las instrucciones de PowerShell y soluciones a problemas frecuentes.

## Operación 01 · Fashion MNIST

```powershell
python .\operacion_01\01_explorar_dataset.py
python .\operacion_01\02_red_neuronal.py
python .\operacion_01\02_red_neuronal.py --ver-graficas
```

Keras descarga Fashion MNIST automáticamente la primera vez. El explorador informa del tamaño de los conjuntos y muestra las primeras 20 imágenes de entrenamiento. La red recibe imágenes de 28 × 28 en escala de grises, con píxeles normalizados de 0 a 1. `Flatten` convierte cada imagen en 784 valores, una capa densa de 128 neuronas aplica ReLU y la capa densa final aplica Softmax a las 10 categorías. El entrenamiento dura 10 épocas con Adam, pérdida `sparse_categorical_crossentropy` y métrica `accuracy`.

El ejercicio original usa el conjunto de prueba para observar la validación tras cada época y para evaluar al final. Si se consultan las curvas para decidir cambios del modelo, esa evaluación puede resultar optimista. Con `--validacion-independiente` el programa reserva el 10 % del entrenamiento de forma estratificada para validación y utiliza el conjunto de prueba solo en la evaluación final. Ambos modos escriben en las mismas rutas.

La exactitud (`accuracy`) es la proporción de etiquetas acertadas. La pérdida mide la discrepancia entre las puntuaciones del modelo y las etiquetas, y penaliza especialmente los errores con puntuaciones altas. Una brecha creciente entre las curvas de entrenamiento y validación puede indicar sobreajuste.

| Archivo generado | Contenido |
| --- | --- |
| `modelos/fashion_mnist.keras` | Modelo entrenado |
| `resultados/fashion_mnist_historial.json` | Métricas por época, modo de validación y evaluación final |
| `resultados/fashion_mnist_entrenamiento.png` | Curvas de exactitud y pérdida a 220 dpi |

El entrenamiento muestra las gráficas mediante Matplotlib. Puedes volver a abrir el PNG con `--ver-graficas`. Añade `--sin-ventana` al comando de entrenamiento si solo necesitas los archivos.

## Operación 02 · Regresión lineal

```powershell
python .\operacion_02\01_regresion_lineal.py
```

Usa los diez pares originales de temperatura y ventas, ajusta `LinearRegression` con el 80 % de los datos y calcula R² sobre el 20 % restante. Muestra la dispersión y la recta y guarda la gráfica en `resultados/regresion_lineal.png`. La pendiente estima el cambio de ventas por cada grado adicional. El intercepto representa el valor de la recta a 0 °C, fuera del rango observado. R² compara el error del modelo con el de predecir la media del conjunto evaluado. Puede ser negativo y, en este ejercicio, se calcula con solo dos observaciones de prueba.

## Operación 03 · Predicción

Guarda una foto de una sola prenda en `imagenes/prenda.jpg` o indica su ruta como argumento. Deja un margen de fondo liso alrededor de la prenda y procura que haya contraste.

```powershell
python .\operacion_03\01_preprocesamiento.py ".\imagenes\prenda.jpg"
python .\operacion_03\02_prediccion_imagen.py ".\imagenes\prenda.jpg"
python .\operacion_03\03_prediccion_camara.py
```

El primer comando muestra la foto y su versión preprocesada. El módulo convierte la imagen a gris, estima el fondo usando los bordes y, si encuentra una región suficientemente grande, aísla y recorta el componente principal. Conserva la proporción y centra la prenda clara sobre un fondo oscuro de 28 × 28. Luego normaliza y agrega la dimensión de lote para obtener `(1, 28, 28)`. El segundo comando carga el modelo entrenado y muestra las tres categorías con mayor puntuación, con sus nombres en inglés y español.

| Etiqueta | Fashion MNIST | Español |
| --- | --- | --- |
| 0 | T-shirt/top | Camiseta o top |
| 1 | Trouser | Pantalón |
| 2 | Pullover | Suéter |
| 3 | Dress | Vestido |
| 4 | Coat | Abrigo |
| 5 | Sandal | Sandalia |
| 6 | Shirt | Camisa |
| 7 | Sneaker | Zapatilla deportiva |
| 8 | Bag | Bolso |
| 9 | Ankle boot | Botín |

Para la cámara, coloca la prenda dentro del recuadro y pulsa **Espacio** para clasificar esa región. Aparecerán la categoría, su puntuación y una vista ampliada de la entrada de 28 × 28. El aviso de puntuación baja aparece por debajo de 60 %. Pulsa **Esc** o **Q** para salir y liberar la cámara. La vista en directo se muestra en memoria. La clasificación solo se ejecuta cuando pulsas Espacio y las capturas no se guardan.

Fashion MNIST contiene imágenes pequeñas en escala de grises con fondos simples. Sombras, fondos con textura, varias prendas y encuadres cerrados pueden dificultar el recorte y la clasificación. La demostración con la cámara es experimental y puede requerir entrenamiento con un conjunto de datos más representativo. Una puntuación Softmax expresa la preferencia del modelo entre sus diez categorías y puede ser alta incluso en una predicción equivocada.
