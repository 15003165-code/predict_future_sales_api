"""Configuración del registro (log) del API en logs/api.log."""

import logging
from pathlib import Path

CARPETA_LOGS = Path(__file__).resolve().parents[1] / "logs"


def crear_registro() -> logging.Logger:
    """Crea el registro que escribe en logs/api.log y en la consola.

    Returns:
        El objeto logging.Logger del API.
    """
    CARPETA_LOGS.mkdir(exist_ok=True)
    registro = logging.getLogger("api_ventas")
    registro.setLevel(logging.INFO)

    # Evitar agregar los manejadores dos veces (por ejemplo, con --reload)
    if not registro.handlers:
        formato = logging.Formatter(
            "%(asctime)s | %(levelname)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        archivo = logging.FileHandler(
            CARPETA_LOGS / "api.log", encoding="utf-8"
        )
        archivo.setFormatter(formato)
        consola = logging.StreamHandler()
        consola.setFormatter(formato)
        registro.addHandler(archivo)
        registro.addHandler(consola)

    return registro
