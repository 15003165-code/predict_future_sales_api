# API de predicción de ventas - Predict Future Sales

API hecho con **FastAPI** que expone el pipeline completo del proyecto 2
(preprocesamiento + modelo ganador, Gradient Boosting). Predice las unidades
que venderá un producto en una tienda en un mes (`item_cnt_month`).

Forma parte del producto final del curso Product Development (Universidad
Galileo):

| Pieza | Repositorio |
|---|---|
| Investigación (proyectos 1 y 2) | [Proyecto-1](https://github.com/15003165-code/Proyecto-1) |
| API de predicción | este repositorio |
| Web app (Streamlit) | [predict_future_sales_webapp](https://github.com/15003165-code/predict_future_sales_webapp) |

## Cómo levantar el API

Requiere **Python 3.12**.

```bash
cd predict_future_sales_api
python -m venv .venv
# Windows: .venv\Scripts\activate    |    Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload        # http://127.0.0.1:8000
```

La documentación interactiva (Swagger) queda en
[http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs).

## Archivo del modelo

El modelo **sí está incluido** en el repositorio: `models/pipeline_completo.pkl`
(0.5 MB). Se generó en el notebook `04_model_training_n_tunning.ipynb` del
repositorio [Proyecto-1](https://github.com/15003165-code/Proyecto-1). Si se
vuelve a entrenar, basta con copiar el nuevo `.pkl` a la carpeta `models/`.

Dos detalles importantes para que el `.pkl` cargue:

- El pipeline usa una clase propia, `Mapper`, que está en
  `src/features/preprocesadores.py` (misma ruta que en el repositorio de los
  proyectos 1 y 2).
- Las versiones de `requirements.txt` son las mismas del entrenamiento
  (scikit-learn 1.9.0, feature-engine 1.9.4, pandas 3.0.5, numpy 2.5.2,
  scipy 1.18.0 y joblib 1.5.3).

El modelo se carga **una sola vez** al iniciar el API.

## Endpoints

| Método | Ruta | Descripción |
|---|---|---|
| POST | `/predict_one_row` | Predice las ventas mensuales de **un** par tienda-producto |
| POST | `/predict_multiple_rows` | Predice las ventas mensuales de **1 a 1,000** pares tienda-producto |
| GET | `/health` | Indica que el API está activo y que el modelo se cargó |

## Columnas de entrada

El cuerpo es un objeto JSON plano con las **10 columnas que espera el
pipeline** (las definidas en el proyecto 2). Todas son obligatorias; las
columnas adicionales se ignoran.

| Columna | Descripción | Tipo | Valores válidos | ¿Acepta null? |
|---|---|---|---|---|
| `lag_1` | Unidades vendidas del par hace 1 mes | número | 0 a 20 (en el entrenamiento se recortó a ese rango) | No |
| `lag_2` | Unidades vendidas del par hace 2 meses | número | 0 a 20 | No |
| `lag_3` | Unidades vendidas del par hace 3 meses | número | 0 a 20 | No |
| `ciudad` | Ciudad de la tienda: primera palabra del nombre en `shops.csv`, en ruso | texto | Una de las 31 de la lista de abajo | Sí (se imputa con la moda) |
| `tienda_online` | 1 si es la tienda en línea (12) o el almacén digital (55) | entero | 0 o 1 | No |
| `venta_tienda_lag_1` | Venta promedio por producto de la tienda el mes anterior | número | 0 o más (máximo observado: 1.80) | Sí (se imputa con la mediana) |
| `grupo_categoria` | Grupo de la categoría: texto antes de ` - ` en `item_categories.csv`, en ruso | texto | Uno de los 20 de la lista de abajo | Sí (se imputa con la moda) |
| `venta_producto_lag_1` | Venta promedio del producto por tienda el mes anterior (0 si no se vendió) | número | 0 a 20 (máximo observado: 19.56) | No |
| `meses_desde_primera_venta` | Meses desde la primera venta del producto (0 si es nuevo) | entero | 0 a 34 | No |
| `mes` | Mes del año que se predice | entero | 1 a 12 | No |

Las columnas que no aceptan null son las que el pipeline no sabe rellenar:
si llegan en null, el API responde 422.

**Ciudades válidas** (valor en ruso → significado): `Москва` (Moscú),
`Якутск` (Yakutsk), `Воронеж` (Voronezh), `РостовНаДону` (Rostov del Don),
`Тюмень` (Tiumén), `Жуковский` (Zhukovski), `Казань` (Kazán), `Красноярск`
(Krasnoyarsk), `Н.Новгород` (Nizhni Nóvgorod), `Новосибирск` (Novosibirsk),
`СПб` (San Petersburgo), `Самара` (Samara), `Уфа` (Ufá), `Адыгея`
(Adigueya), `Балашиха` (Balashija), `Волжский` (Volzhski), `Вологда`
(Vólogda), `Калуга` (Kaluga), `Коломна` (Kolomna), `Курск` (Kursk), `Мытищи`
(Mytishchi), `Омск` (Omsk), `Сергиев` (Sérguiev Posad), `Сургут` (Surgut),
`Томск` (Tomsk), `Химки` (Jimki), `Чехов` (Chéjov), `Ярославль` (Yaroslavl),
`Выездная` (ventas fuera de tienda), `Интернет-магазин` (tienda en línea) y
`Цифровой` (almacén digital).

**Grupos de categoría válidos**: `Книги` (Libros), `Подарки` (Regalos),
`Игровые консоли` (Consolas), `Игры` (Juegos de consola), `Аксессуары`
(Accesorios), `Музыка` (Música), `Программы` (Programas), `Кино` (Cine),
`Игры PC` (Juegos de PC), `Карты оплаты` (Tarjetas de pago), `Служебные`
(Servicio interno), `PC` (Audífonos de PC), `Билеты (Цифра)` (Boletos
digitales), `Доставка товара` (Envíos), `Игры Android` (Juegos Android),
`Игры MAC` (Juegos MAC), `Карты оплаты (Кино, Музыка, Игры)` (Tarjetas de
pago de cine, música y juegos), `Чистые носители (шпиль)` (Discos vírgenes
en paquete), `Чистые носители (штучные)` (Discos vírgenes por unidad) y
`Элементы питания` (Baterías).

## Ejemplos con curl

Ejemplo real: tienda 25 (Moscú), producto 2252 (juego de PC), noviembre de
2015.

```bash
curl -X POST http://127.0.0.1:8000/predict_one_row \
  -H "Content-Type: application/json" \
  -d '{"lag_1": 4, "lag_2": 3, "lag_3": 3, "ciudad": "Москва",
       "tienda_online": 0, "venta_tienda_lag_1": 0.9723,
       "grupo_categoria": "Игры PC", "venta_producto_lag_1": 2.1591,
       "meses_desde_primera_venta": 34, "mes": 11}'
```

Respuesta (200), obtenida al probar el API:

```json
{
  "uuid": "2842ce60-7e55-4b00-90ad-0f3fd99a2d3a",
  "item_cnt_month": 4.3649,
  "timestamp": "2026-12-08 21:36:30"
}
```

**En Windows**, la consola puede dañar las letras rusas al escribirlas
dentro del comando (llegan como `??????` y el API advierte en el log que la
ciudad no se conoce). Para evitarlo, el repositorio trae los ejemplos en
archivos UTF-8 y se envían con `--data-binary`:

```bash
curl -X POST http://127.0.0.1:8000/predict_one_row \
  -H "Content-Type: application/json; charset=utf-8" \
  --data-binary @ejemplo_fila.json
```

Varias filas: el cuerpo es un **arreglo JSON** (sin llave contenedora).

```bash
curl -X POST http://127.0.0.1:8000/predict_multiple_rows \
  -H "Content-Type: application/json" \
  -d '[{"lag_1": 4, "lag_2": 3, "lag_3": 3, "ciudad": "Москва",
        "tienda_online": 0, "venta_tienda_lag_1": null,
        "grupo_categoria": "Игры PC", "venta_producto_lag_1": 2.1591,
        "meses_desde_primera_venta": 34, "mes": 11},
       {"lag_1": "abc"}]'

# Mismo ejemplo desde archivo (recomendado en Windows)
curl -X POST http://127.0.0.1:8000/predict_multiple_rows \
  -H "Content-Type: application/json; charset=utf-8" \
  --data-binary @ejemplo_lote.json
```

Devuelve un resultado por fila, en el mismo orden. Una fila inválida no
detiene el lote: trae `item_cnt_month: null` y el motivo en `error`. El
`timestamp` es el mismo para todo el lote.

```bash
curl http://127.0.0.1:8000/health
# {"estado": "activo", "modelo_cargado": true}
```

## Errores

| Código | Cuándo |
|---|---|
| 422 | Falta una columna obligatoria, una columna numérica trae texto o una columna que no acepta null viene en null. En `/predict_multiple_rows`, para todo el lote si el cuerpo no es un arreglo, está vacío o tiene más de 1,000 pares |
| 500 | El modelo genera un valor no numérico o infinito |
| 503 | El modelo no se pudo cargar al iniciar el API |

El cuerpo de la respuesta trae la llave `detail` con la causa, en español.

## Registro (logs)

Cada solicitud se guarda en `logs/api.log` con su `uuid`, junto con estas
advertencias:

- Ciudades o grupos de categoría que no se vieron en el entrenamiento.
- Valores null que el pipeline va a imputar.
- Valores fuera de los rangos del entrenamiento (por ejemplo, `mes` fuera de
  1 a 12 o lags fuera de 0 a 20).
- Predicciones fuera del rango esperado [0, 20]. En ese caso la predicción se
  recorta a [0, 20], igual que en el notebook 05 del proyecto 2.

El API **no rechaza** los valores raros: advierte en el log y responde igual.
Tampoco revisa la coherencia entre columnas; de eso se encarga la web app.

## Estructura

```
app/
  main.py        # Endpoints, carga del modelo y manejo de errores
  esquemas.py    # Formatos de entrada y salida (Pydantic)
  modelo.py      # Carga del .pkl, advertencias y predicción
  registro.py    # Configuración de logs/api.log
src/features/
  preprocesadores.py   # Clase Mapper (la necesita el .pkl)
models/
  pipeline_completo.pkl
logs/            # api.log (no se sube a GitHub)
```
