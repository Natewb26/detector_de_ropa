import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split


RUTA_GRAFICA = Path(__file__).resolve().parents[1] / "resultados" / "regresion_lineal.png"


def main():
    parser = argparse.ArgumentParser(description="Ajusta una regresión entre temperatura y ventas.")
    parser.add_argument("--sin-ventana", action="store_true", help="Guarda la gráfica sin abrirla.")
    argumentos = parser.parse_args()

    temperatura = np.array([15, 16, 18, 20, 21, 23, 25, 27, 30, 32])
    ventas = np.array([500, 520, 560, 580, 600, 640, 680, 700, 760, 800])
    temperaturas = temperatura.reshape(-1, 1)
    temperatura_entrenamiento, temperatura_prueba, ventas_entrenamiento, ventas_prueba = (
        train_test_split(temperaturas, ventas, test_size=0.2, random_state=42)
    )

    modelo = LinearRegression()
    modelo.fit(temperatura_entrenamiento, ventas_entrenamiento)
    predicciones = modelo.predict(temperaturas)

    print(f"Coeficiente de determinación (R²): {modelo.score(temperatura_prueba, ventas_prueba):.6f}")
    print(f"Pendiente: {modelo.coef_[0]:.6f}")
    print(f"Intercepto: {modelo.intercept_:.6f}")

    figura, eje = plt.subplots(figsize=(10, 6), layout="constrained")
    eje.scatter(temperatura, ventas, color="blue", label="Datos reales")
    eje.plot(temperatura, predicciones, color="red", label="Línea de regresión")
    eje.set(title="Regresión lineal: temperatura y ventas", xlabel="Temperatura (°C)", ylabel="Ventas")
    eje.legend()
    eje.grid(alpha=0.3)

    RUTA_GRAFICA.parent.mkdir(exist_ok=True)
    figura.savefig(RUTA_GRAFICA, dpi=220)
    print(f"Gráfica guardada en {RUTA_GRAFICA}")
    if not argumentos.sin_ventana:
        plt.show()
    plt.close(figura)


if __name__ == "__main__":
    main()
