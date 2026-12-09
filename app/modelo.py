"""Carga del pipeline completo, advertencias y predicción."""

import math
import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.pipeline import Pipeline

RAIZ = Path(__file__).resolve().parents[1]
RUTA_MODELO = RAIZ / "models" / "pipeline_completo.pkl"

# El .pkl necesita la clase Mapper de src/features/preprocesadores.py
sys.path.append(str(RAIZ))

COLUMNAS = [
    "lag_1", "lag_2", "lag_3", "ciudad", "tienda_online",
    "venta_tienda_lag_1", "grupo_categoria", "venta_producto_lag_1",
    "meses_desde_primera_venta", "mes",
]

# En el entrenamiento las ventas mensuales se recortaron a [0, 20]
VENTA_MINIMA = 0.0
VENTA_MAXIMA = 20.0


def cargar_modelo() -> Pipeline:
    """Carga el pipeline completo (preprocesamiento + modelo ganador).

    Returns:
        El pipeline de scikit-learn listo para predecir.
    """
    from src.features.preprocesadores import Mapper  # noqa: F401

    return joblib.load(RUTA_MODELO)


def valores_conocidos(modelo: Pipeline) -> dict[str, set[str]]:
    """Obtiene las ciudades y grupos que el modelo vio al entrenar.

    Args:
        modelo: Pipeline completo cargado.

    Returns:
        Diccionario {columna: conjunto de valores conocidos}.
    """
    mapper = modelo.named_steps["fe"].named_steps["traducir_nombres"]
    return {
        columna: set(diccionario)
        for columna, diccionario in mapper.mappings.items()
    }


def buscar_advertencias(
    fila: dict, conocidos: dict[str, set[str]]
) -> list[str]:
    """Revisa una fila y lista los valores raros, sin rechazarla.

    Args:
        fila: Variables de un par tienda-producto.
        conocidos: Ciudades y grupos vistos en el entrenamiento.

    Returns:
        Lista de mensajes de advertencia (vacía si todo está bien).
    """
    advertencias = []

    # Valores nulos que rellenará el pipeline
    for columna in COLUMNAS:
        if fila[columna] is None:
            advertencias.append(f"{columna} es null y se imputará")

    # Categorías no vistas en el entrenamiento
    for columna, valores in conocidos.items():
        valor = fila[columna]
        if valor is not None and valor not in valores:
            advertencias.append(
                f"{columna}='{valor}' no se vio en el entrenamiento"
            )

    # Valores fuera de los rangos del entrenamiento
    for columna in ["lag_1", "lag_2", "lag_3"]:
        if not VENTA_MINIMA <= fila[columna] <= VENTA_MAXIMA:
            advertencias.append(f"{columna}={fila[columna]} fuera de [0, 20]")
    if not 1 <= fila["mes"] <= 12:
        advertencias.append(f"mes={fila['mes']} fuera de [1, 12]")
    if fila["tienda_online"] not in (0, 1):
        advertencias.append(
            f"tienda_online={fila['tienda_online']} no es 0 ni 1"
        )
    for columna in [
        "venta_tienda_lag_1", "venta_producto_lag_1",
        "meses_desde_primera_venta",
    ]:
        if fila[columna] is not None and fila[columna] < 0:
            advertencias.append(f"{columna}={fila[columna]} es negativo")

    return advertencias


def predecir(modelo: Pipeline, filas: list[dict]) -> list[float]:
    """Calcula la predicción cruda de varias filas.

    Args:
        modelo: Pipeline completo cargado.
        filas: Lista de filas ya validadas.

    Returns:
        Lista de predicciones, en el mismo orden de las filas.
    """
    datos = pd.DataFrame(filas, columns=COLUMNAS)
    return [float(valor) for valor in modelo.predict(datos)]


def es_numero_valido(valor: float) -> bool:
    """Indica si la predicción es un número finito.

    Args:
        valor: Predicción del modelo.

    Returns:
        True si no es NaN ni infinito.
    """
    return not (math.isnan(valor) or math.isinf(valor))


def recortar(valor: float) -> float:
    """Recorta la predicción al rango del entrenamiento [0, 20].

    Args:
        valor: Predicción cruda del modelo.

    Returns:
        Predicción dentro de [0, 20], con 4 decimales.
    """
    return round(min(max(valor, VENTA_MINIMA), VENTA_MAXIMA), 4)
