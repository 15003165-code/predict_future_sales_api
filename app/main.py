"""API de predicción de ventas mensuales (Predict Future Sales).

Levantar con:
    uvicorn app.main:app --reload
"""

import uuid
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Annotated, Any

from fastapi import Body, FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import ValidationError

from app import modelo as servicio_modelo
from app.esquemas import (
    EJEMPLO_FILA,
    EstadoApi,
    FilaEntrada,
    Prediccion,
    PrediccionLote,
)
from app.registro import crear_registro

registro = crear_registro()

# Aquí se guarda el pipeline. Se carga una sola vez al iniciar el API.
estado: dict[str, Any] = {"modelo": None, "conocidos": {}}

MAXIMO_FILAS = 1000

# Traducción al español de los errores más comunes de Pydantic
MENSAJES = {
    "missing": "falta la columna obligatoria",
    "float_type": "debe ser un número",
    "int_type": "debe ser un número entero",
    "string_type": "debe ser texto",
    "model_type": "la fila debe ser un objeto JSON",
    "model_attributes_type": "la fila debe ser un objeto JSON",
    "list_type": "el cuerpo debe ser un arreglo JSON",
    "too_short": "el arreglo no puede estar vacío",
    "too_long": f"el arreglo no puede tener más de {MAXIMO_FILAS} pares",
    "json_invalid": "el cuerpo no es un JSON válido",
}


@asynccontextmanager
async def ciclo_de_vida(app: FastAPI):
    """Carga el modelo al iniciar el API.

    Args:
        app: Aplicación de FastAPI.
    """
    try:
        modelo = servicio_modelo.cargar_modelo()
        estado["modelo"] = modelo
        estado["conocidos"] = servicio_modelo.valores_conocidos(modelo)
        registro.info("Modelo cargado: %s", servicio_modelo.RUTA_MODELO)
    except Exception as error:
        registro.error("No se pudo cargar el modelo: %s", error)
    yield


app = FastAPI(
    title="API de predicción de ventas - Predict Future Sales",
    description="Predice las unidades vendidas en un mes "
    "(item_cnt_month) para pares tienda-producto.",
    version="1.0.0",
    lifespan=ciclo_de_vida,
)


def traducir_errores(errores: list[dict]) -> list[str]:
    """Convierte los errores de Pydantic en mensajes en español.

    Args:
        errores: Lista de errores que entrega Pydantic.

    Returns:
        Lista de mensajes del tipo "columna: motivo".
    """
    mensajes = []
    for error in errores:
        # La ubicación puede traer "body" o el número de fila: se quitan
        partes = [
            str(parte) for parte in error["loc"]
            if parte != "body" and not isinstance(parte, int)
        ]
        motivo = MENSAJES.get(error["type"], error["msg"])
        if partes:
            mensajes.append(f"{'.'.join(partes)}: {motivo}")
        else:
            mensajes.append(motivo)
    return mensajes


@app.exception_handler(RequestValidationError)
async def error_de_validacion(
    request: Request, error: RequestValidationError
) -> JSONResponse:
    """Responde 422 con la causa del error en español.

    Args:
        request: Solicitud recibida.
        error: Error de validación de FastAPI.

    Returns:
        Respuesta 422 con la llave detail.
    """
    detalle = traducir_errores(error.errors())
    registro.warning("Solicitud rechazada (422): %s", detalle)
    return JSONResponse(status_code=422, content={"detail": detalle})


def hora_actual() -> str:
    """Devuelve la fecha y hora actual en formato YYYY-MM-DD HH:MM:SS.

    Returns:
        Fecha y hora como texto.
    """
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def revisar_modelo() -> None:
    """Responde 503 si el modelo no se cargó al iniciar.

    Raises:
        HTTPException: Si el modelo no está disponible.
    """
    if estado["modelo"] is None:
        raise HTTPException(
            status_code=503, detail="El modelo no está cargado"
        )


def registrar_advertencias(id_solicitud: str, fila: dict) -> None:
    """Escribe en el log las advertencias de una fila.

    Args:
        id_solicitud: UUID de la solicitud.
        fila: Variables de la fila.
    """
    advertencias = servicio_modelo.buscar_advertencias(
        fila, estado["conocidos"]
    )
    for advertencia in advertencias:
        registro.warning("%s | %s", id_solicitud, advertencia)


def revisar_rango(id_solicitud: str, valor: float) -> None:
    """Advierte en el log si la predicción salió de [0, 20].

    Args:
        id_solicitud: UUID de la solicitud.
        valor: Predicción cruda del modelo.
    """
    minimo = servicio_modelo.VENTA_MINIMA
    maximo = servicio_modelo.VENTA_MAXIMA
    if not minimo <= valor <= maximo:
        registro.warning(
            "%s | predicción %.4f fuera de [0, 20], se recorta",
            id_solicitud, valor,
        )


@app.get("/health", response_model=EstadoApi)
def salud() -> EstadoApi | JSONResponse:
    """Indica si el API está activo y si el modelo se cargó."""
    cargado = estado["modelo"] is not None
    if not cargado:
        return JSONResponse(
            status_code=503,
            content={"estado": "activo", "modelo_cargado": False},
        )
    return EstadoApi(estado="activo", modelo_cargado=True)


@app.post("/predict_one_row", response_model=Prediccion)
def predecir_una_fila(
    fila: Annotated[FilaEntrada, Body(examples=[EJEMPLO_FILA])],
) -> Prediccion:
    """Predice las ventas del mes para un par tienda-producto."""
    revisar_modelo()
    id_solicitud = str(uuid.uuid4())
    momento = hora_actual()
    datos = fila.model_dump()
    registro.info("%s | /predict_one_row | %s", id_solicitud, datos)
    registrar_advertencias(id_solicitud, datos)

    valor = servicio_modelo.predecir(estado["modelo"], [datos])[0]
    if not servicio_modelo.es_numero_valido(valor):
        registro.error("%s | predicción no numérica: %s",
                       id_solicitud, valor)
        raise HTTPException(
            status_code=500,
            detail="El modelo generó un valor no numérico o infinito",
        )
    revisar_rango(id_solicitud, valor)
    prediccion = servicio_modelo.recortar(valor)
    registro.info("%s | predicción %.4f", id_solicitud, prediccion)

    return Prediccion(
        uuid=id_solicitud, item_cnt_month=prediccion, timestamp=momento
    )


@app.post("/predict_multiple_rows", response_model=list[PrediccionLote])
def predecir_varias_filas(
    filas: Annotated[
        list[Any],
        Body(
            min_length=1,
            max_length=MAXIMO_FILAS,
            examples=[[EJEMPLO_FILA, EJEMPLO_FILA]],
        ),
    ],
) -> list[PrediccionLote]:
    """Predice las ventas del mes para 1 a 1,000 pares.

    Una fila inválida no detiene el lote: trae item_cnt_month en null
    y el motivo en error.
    """
    revisar_modelo()
    momento = hora_actual()
    registro.info("/predict_multiple_rows | %s filas", len(filas))

    resultados = []
    filas_validas = []
    for fila in filas:
        id_solicitud = str(uuid.uuid4())
        try:
            datos = FilaEntrada.model_validate(fila).model_dump()
        except ValidationError as error:
            motivo = "; ".join(traducir_errores(error.errors()))
            registro.warning("%s | fila inválida: %s", id_solicitud, motivo)
            resultados.append(PrediccionLote(
                uuid=id_solicitud, item_cnt_month=None,
                timestamp=momento, error=motivo,
            ))
            continue
        registro.info("%s | %s", id_solicitud, datos)
        registrar_advertencias(id_solicitud, datos)
        resultados.append(PrediccionLote(
            uuid=id_solicitud, item_cnt_month=None,
            timestamp=momento, error=None,
        ))
        filas_validas.append((len(resultados) - 1, datos))

    # Se predicen juntas todas las filas válidas (es más rápido)
    if filas_validas:
        valores = servicio_modelo.predecir(
            estado["modelo"], [datos for _, datos in filas_validas]
        )
        for (posicion, _), valor in zip(filas_validas, valores):
            resultado = resultados[posicion]
            if not servicio_modelo.es_numero_valido(valor):
                resultado.error = "El modelo generó un valor no numérico"
                registro.error("%s | predicción no numérica",
                               resultado.uuid)
                continue
            revisar_rango(resultado.uuid, valor)
            resultado.item_cnt_month = servicio_modelo.recortar(valor)
            registro.info("%s | predicción %.4f",
                          resultado.uuid, resultado.item_cnt_month)

    return resultados
