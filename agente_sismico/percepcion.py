"""Sensores del agente: leen y acondicionan los catalogos sismicos del IGP/CENSIS.

Cada sensor actua como un 'sensor virtual': toma un archivo del entorno
(hoja de calculo descargada del Centro Sismologico Nacional) y lo convierte
en percepciones estructuradas (DataFrame) que el agente puede interpretar.

El sensor en vivo consulta el endpoint oficial del portal CENSIS/IGP
(ultimosismo.igp.gob.pe), el mismo que genera los Excel descargados
manualmente, filtrado exclusivamente al territorio peruano.
"""
from __future__ import annotations

import datetime
import io
import os
import urllib.parse
import urllib.request

import pandas as pd

COLUMNAS_INSTRUMENTAL = [
    "fecha_utc",
    "hora_utc",
    "latitud",
    "longitud",
    "profundidad_km",
    "magnitud",
]

URL_IGP_DESCARGA = "https://ultimosismo.igp.gob.pe/api/ultimo-sismo/descargar-datos"

CAJA_GEOGRAFICA_PERU = {
    "latitudNorte": -1.396,
    "latitudSur": -25.701,
    "longitudEste": -65.624,
    "longitudOeste": -87.382,
}


def _leer_excel_con_cache_parquet(ruta: str) -> pd.DataFrame:
    """Lee el archivo Excel usando una cache en Parquet para acelerar la carga en ~100x."""
    base, _ = os.path.splitext(ruta)
    ruta_cache = f"{base}.parquet"
    if os.path.exists(ruta_cache) and os.path.exists(ruta):
        if os.path.getmtime(ruta_cache) >= os.path.getmtime(ruta):
            try:
                return pd.read_parquet(ruta_cache)
            except Exception:
                pass
    df = pd.read_excel(ruta)
    try:
        df.to_parquet(ruta_cache, index=False)
    except Exception:
        pass
    return df


def sensor_instrumental(ruta: str, magnitud_minima: float = 3.0) -> pd.DataFrame:
    """Sensor del catalogo instrumental (1960-hoy). Devuelve percepciones limpias."""
    df = _leer_excel_con_cache_parquet(ruta)
    df = df.iloc[:, : len(COLUMNAS_INSTRUMENTAL)].copy()
    df.columns = COLUMNAS_INSTRUMENTAL
    return _acondicionar(df, magnitud_minima)


def sensor_historico(ruta: str) -> pd.DataFrame:
    """Sensor del catalogo historico (1471-1959). Contexto del agente, no entrenamiento.

    Unifica las tres escalas de magnitud del archivo con prioridad Mw > Ms > mb.
    """
    df = _leer_excel_con_cache_parquet(ruta)
    df = df.copy()
    df.columns = [
        "fecha_utc",
        "hora_utc",
        "latitud",
        "longitud",
        "profundidad_km",
        "mb",
        "ms",
        "mw",
    ]
    for col in ["mb", "ms", "mw"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["magnitud"] = df["mw"].fillna(df["ms"]).fillna(df["mb"])
    df = df[COLUMNAS_INSTRUMENTAL]
    return _acondicionar(df, magnitud_minima=6.0)


def _acondicionar(df: pd.DataFrame, magnitud_minima: float) -> pd.DataFrame:
    """Convierte las percepciones crudas en un estado interpretable por el agente."""
    for col in ["latitud", "longitud", "profundidad_km", "magnitud"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    fechas = pd.to_datetime(df["fecha_utc"], errors="coerce").dt.strftime("%Y-%m-%d")
    horas = df["hora_utc"].astype(str).str.strip()
    combinado = fechas + " " + horas
    dt_con_decimales = pd.to_datetime(
        combinado, format="%Y-%m-%d %H:%M:%S.%f", errors="coerce"
    )
    dt_sin_decimales = pd.to_datetime(
        combinado, format="%Y-%m-%d %H:%M:%S", errors="coerce"
    )
    df["datetime_utc"] = dt_con_decimales.fillna(dt_sin_decimales)
    df["datetime_utc"] = df["datetime_utc"].fillna(
        pd.to_datetime(fechas, errors="coerce")
    )

    df = df.dropna(subset=["datetime_utc", "latitud", "longitud", "magnitud"])
    df["profundidad_km"] = df["profundidad_km"].fillna(df["profundidad_km"].median())
    df = df[df["magnitud"] >= magnitud_minima]
    df = df.drop_duplicates(subset=["datetime_utc", "latitud", "longitud", "magnitud"])
    df = df.sort_values("datetime_utc").reset_index(drop=True)
    return df


def sensor_igp_en_vivo(
    dias_atras: int = 90,
    magnitud_minima: float = 3.0,
    carpeta_respaldo: str | None = None,
) -> pd.DataFrame:
    """Sensor en vivo: descarga el catalogo reciente directamente del IGP/CENSIS.

    Usa el endpoint oficial del portal CENSIS filtrado a la caja geografica de
    Peru definida por el propio IGP. Devuelve las percepciones acondicionadas
    con el mismo formato que los Excel descargados manualmente.
    """
    hoy = datetime.date.today()
    parametros = {
        "tipoCatalogo": "Instrumental",
        "fechaInicio": (hoy - datetime.timedelta(days=dias_atras)).isoformat(),
        "fechaFin": hoy.isoformat(),
        "minimaMagnitud": str(magnitud_minima),
        "maximaMagnitud": "9",
        "minimaProfundidad": "0",
        "maximaProfundidad": "900",
        **CAJA_GEOGRAFICA_PERU,
    }
    url = URL_IGP_DESCARGA + "?" + urllib.parse.urlencode(parametros)
    try:
        peticion = urllib.request.Request(
            url, headers={"User-Agent": "AgenteSismicoPeru/1.0"}
        )
        with urllib.request.urlopen(peticion, timeout=120) as respuesta:
            contenido = respuesta.read()
    except (urllib.error.URLError, TimeoutError, OSError) as error:
        print(f"[SENSOR IGP] Fallo la descarga en vivo: {error}")
        return pd.DataFrame(columns=COLUMNAS_INSTRUMENTAL + ["datetime_utc"])

    if carpeta_respaldo:
        os.makedirs(carpeta_respaldo, exist_ok=True)
        ruta = os.path.join(carpeta_respaldo, "igp_vivo_reciente.xlsx")
        with open(ruta, "wb") as archivo:
            archivo.write(contenido)
        print(f"[SENSOR IGP] Respaldo actualizado en {ruta}")

    df = pd.read_excel(io.BytesIO(contenido))
    df = df.iloc[:, : len(COLUMNAS_INSTRUMENTAL)].copy()
    df.columns = COLUMNAS_INSTRUMENTAL
    return _acondicionar(df, magnitud_minima)
