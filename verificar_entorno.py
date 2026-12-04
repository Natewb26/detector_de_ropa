import importlib
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path


BIBLIOTECAS = {
    "tensorflow": "tensorflow",
    "keras": "keras",
    "numpy": "numpy",
    "matplotlib": "matplotlib",
    "scikit-learn": "sklearn",
    "opencv-python": "cv2",
    "pandas": "pandas",
    "pillow": "PIL",
}
ENTORNO_ESPERADO = Path(__file__).resolve().parent / ".venv"


def main():
    print(f"Python {sys.version.split()[0]}")
    print(f"Intérprete: {sys.executable}")
    usa_venv = Path(sys.prefix).resolve() == ENTORNO_ESPERADO.resolve()
    if not usa_venv:
        print("Aviso: este intérprete no pertenece a la carpeta .venv del proyecto.")

    correcto = usa_venv
    for distribucion, modulo in BIBLIOTECAS.items():
        try:
            instalada = version(distribucion)
            biblioteca = importlib.import_module(modulo)
            print(f"{distribucion} {instalada} | import {modulo}: OK")
            if modulo == "keras":
                backend = biblioteca.backend.backend()
                print(f"Backend de Keras: {backend}")
                if backend != "tensorflow":
                    print("Configura KERAS_BACKEND=tensorflow antes de ejecutar el proyecto.")
                    correcto = False
        except PackageNotFoundError:
            print(f"Falta instalar {distribucion}.")
            correcto = False
        except Exception as error:
            print(f"Falló la importación de {modulo}: {error}")
            correcto = False

    if correcto:
        print("Las dependencias y el entorno son compatibles con el proyecto.")
    return 0 if correcto else 1


if __name__ == "__main__":
    raise SystemExit(main())
