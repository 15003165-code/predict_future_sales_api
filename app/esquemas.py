"""Formatos de entrada y salida del API (modelos de Pydantic)."""

from pydantic import BaseModel, ConfigDict, Field

# Ejemplo que aparece en la documentación (/docs): tienda 25 (Moscú),
# producto 2252 (juego de PC), noviembre de 2015. Valores reales
# calculados con el historial, igual que en el notebook 02.
EJEMPLO_FILA = {
    "lag_1": 4.0,
    "lag_2": 3.0,
    "lag_3": 3.0,
    "ciudad": "Москва",
    "tienda_online": 0,
    "venta_tienda_lag_1": 0.9723,
    "grupo_categoria": "Игры PC",
    "venta_producto_lag_1": 2.1591,
    "meses_desde_primera_venta": 34,
    "mes": 11,
}


class FilaEntrada(BaseModel):
    """Variables de un par tienda-producto para un mes.

    Son las mismas 10 columnas que espera el pipeline del proyecto 2.
    Todas son obligatorias. Solo las que el pipeline sabe rellenar
    (venta_tienda_lag_1, ciudad y grupo_categoria) aceptan null.
    Las columnas adicionales se ignoran.
    """

    # strict=True: si una columna numérica trae texto, se responde 422
    model_config = ConfigDict(extra="ignore", strict=True)

    lag_1: float = Field(description="Ventas del par hace 1 mes")
    lag_2: float = Field(description="Ventas del par hace 2 meses")
    lag_3: float = Field(description="Ventas del par hace 3 meses")
    ciudad: str | None = Field(
        description="Ciudad de la tienda (en ruso, como en shops.csv)"
    )
    tienda_online: int = Field(
        description="1 si es la tienda en línea (12) o la digital (55)"
    )
    venta_tienda_lag_1: float | None = Field(
        description="Venta promedio por producto de la tienda el mes "
        "anterior"
    )
    grupo_categoria: str | None = Field(
        description="Grupo de la categoría del producto (en ruso)"
    )
    venta_producto_lag_1: float = Field(
        description="Venta promedio del producto por tienda el mes "
        "anterior"
    )
    meses_desde_primera_venta: int = Field(
        description="Meses desde la primera venta del producto"
    )
    mes: int = Field(description="Mes del año que se predice (1 a 12)")


class Prediccion(BaseModel):
    """Respuesta de /predict_one_row."""

    uuid: str
    item_cnt_month: float
    timestamp: str


class PrediccionLote(BaseModel):
    """Un resultado de /predict_multiple_rows."""

    uuid: str
    item_cnt_month: float | None
    timestamp: str
    error: str | None


class EstadoApi(BaseModel):
    """Respuesta de /health."""

    estado: str
    modelo_cargado: bool
