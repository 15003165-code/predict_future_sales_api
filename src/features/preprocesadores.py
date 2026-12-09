"""Transformadores propios del pipeline de Predict Future Sales.

Es una copia de src/features/preprocesadores.py del repositorio de los
proyectos 1 y 2. El archivo pipeline_completo.pkl la necesita para
cargarse, por eso debe estar en esta misma ruta (src/features/).
"""

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class Mapper(BaseEstimator, TransformerMixin):
    """Reemplaza los valores de una o más columnas usando un diccionario.

    Args:
        mappings: Diccionario {columna: {valor_original: valor_nuevo}}.
        unknown_value: Valor que se pone si aparece algo que no está en
            el diccionario. Los vacíos (NaN) se dejan vacíos para que
            los impute el siguiente paso del pipeline.
    """

    def __init__(self, mappings: dict, unknown_value: str = "Otro"):
        self.mappings = mappings
        self.unknown_value = unknown_value

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> "Mapper":
        """No aprende nada: el diccionario ya viene definido.

        Args:
            X: Datos de entrada.
            y: No se usa.

        Returns:
            El mismo objeto.
        """
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Traduce los valores de cada columna con su diccionario.

        Args:
            X: Datos de entrada.

        Returns:
            Copia de los datos con los valores traducidos.
        """
        X = X.copy()
        for columna, diccionario in self.mappings.items():
            # Guardar dónde hay vacíos
            vacios = X[columna].isnull()
            # Traducir con el diccionario
            X[columna] = X[columna].map(diccionario)
            # Valores que no están en el diccionario
            X[columna] = X[columna].fillna(self.unknown_value)
            # Devolver los vacíos originales para que los impute el pipeline
            X.loc[vacios, columna] = None
        return X
