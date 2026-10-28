"""Sensores del agente: leen, validan y acondicionan los catalogos sismicos del IGP/CENSIS.

Cada sensor actua como un 'sensor virtual': toma un archivo del entorno
(hoja de calculo descargada del Centro Sismologico Nacional) y lo convierte
en percepciones estructuradas (DataFrame) que el agente puede interpretar.

Incluye:
- Cache columnar en Parquet con medicion real de tiempos (Excel vs Parquet).
- Validacion estricta de esquema y rangos geofisicos.
- Cliente HTTP resiliente con reintentos automaticos y exponential backoff.
"""
from __future__ import annotations

import datetime
import io
import os
from pathlib import Path
import time
import urllib.error
import urllib.parse
import urllib.request

import pandas as pd

from . import config

COLUMNAS_INSTRUMENTAL = [
    "fecha_utc",
    "hora_utc",
    "latitud",
    "longitud",
    "profundidad_km",
    "magnitud",
]

COLUMNAS_HISTORICO = [
    "fecha_utc",
    "hora_utc",
    "latitud",
    "longitud",
    "profundidad_km",
    "mb",
    "ms",
    "mw",
]

URL_IGP_DESCARGA = config.URL_IGP_DESCARGA
CAJA_GEOGRAFICA_PERU = config.CAJA_GEOGRAFICA_PERU

ULTIMO_BENCHMARK_INGESTA: dict[str, float] = {}


def _df_vacio_acondicionado() -> pd.DataFrame:
    """Devuelve un DataFrame vacio con el esquema estandar acondicionado."""
    return pd.DataFrame(columns=COLUMNAS_INSTRUMENTAL + ["datetime_utc"])


def _leer_excel_con_cache_parquet(ruta: str | os.PathLike) -> pd.DataFrame:
    """Lee el archivo Excel usando una cache en Parquet y registra el tiempo de lectura."""
    ruta_path = Path(ruta)
    ruta_cache = ruta_path.with_suffix(".parquet")
    if ruta_cache.exists() and ruta_path.exists():
        if ruta_cache.stat().st_mtime >= ruta_path.stat().st_mtime:
            try:
                t0 = time.perf_counter()
                df = pd.read_parquet(ruta_cache)
                ULTIMO_BENCHMARK_INGESTA["ultimo_parquet_s"] = time.perf_counter() - t0
                return df
            except Exception:
                pass
    t0 = time.perf_counter()
    df = pd.read_excel(ruta_path)
    ULTIMO_BENCHMARK_INGESTA["ultimo_excel_s"] = time.perf_counter() - t0
    try:
        df.to_parquet(ruta_cache, index=False)
    except Exception:
        pass
    return df


def medir_benchmark_ingesta(
    ruta: str | os.PathLike | None = None,
) -> dict[str, float]:
    """Ejecuta un benchmark cronometrado real comparando lectura Excel vs Parquet."""
    ruta_path = Path(ruta) if ruta is not None else config.RUTA_INSTRUMENTAL
    ruta_cache = ruta_path.with_suffix(".parquet")

    t0_excel = time.perf_counter()
    df = pd.read_excel(ruta_path)
    tiempo_excel = max(time.perf_counter() - t0_excel, 1e-6)

    if not ruta_cache.exists():
        df.to_parquet(ruta_cache, index=False)

    t0_parquet = time.perf_counter()
    _ = pd.read_parquet(ruta_cache)
    tiempo_parquet = max(time.perf_counter() - t0_parquet, 1e-6)

    speedup = tiempo_excel / tiempo_parquet
    resultado = {
        "tiempo_excel_s": round(float(tiempo_excel), 4),
        "tiempo_parquet_s": round(float(tiempo_parquet), 4),
        "speedup_x": round(float(speedup), 1),
        "n_filas": int(len(df)),
    }
    ULTIMO_BENCHMARK_INGESTA.update(resultado)
    return resultado


def validar_esquema_instrumental(
    df: pd.DataFrame | None, magnitud_minima: float = config.MAGNITUD_MINIMA_CATALOGO
) -> pd.DataFrame:
    """Valida que un DataFrame crudo tenga las 6 columnas instrumentales y valores fisicos validos."""
    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        return _df_vacio_acondicionado()
    if df.shape[1] < len(COLUMNAS_INSTRUMENTAL):
        return _df_vacio_acondicionado()

    sub = df.iloc[:, : len(COLUMNAS_INSTRUMENTAL)].copy()
    sub.columns = COLUMNAS_INSTRUMENTAL
    return _acondicionar(sub, magnitud_minima)


def sensor_instrumental(
    ruta: str | os.PathLike | None = None,
    magnitud_minima: float = config.MAGNITUD_MINIMA_CATALOGO,
) -> pd.DataFrame:
    """Sensor del catalogo instrumental (1960-hoy). Devuelve percepciones limpias."""
    ruta_final = Path(ruta) if ruta is not None else config.RUTA_INSTRUMENTAL
    df = _leer_excel_con_cache_parquet(ruta_final)
    return validar_esquema_instrumental(df, magnitud_minima)


def sensor_historico(
    ruta: str | os.PathLike | None = None,
) -> pd.DataFrame:
    """Sensor del catalogo historico (1471-1959). Contexto del agente, no entrenamiento.

    Unifica las tres escalas de magnitud del archivo con prioridad Mw > Ms > mb.
    """
    ruta_final = Path(ruta) if ruta is not None else config.RUTA_HISTORICO
    df = _leer_excel_con_cache_parquet(ruta_final).copy()
    if df.shape[1] < len(COLUMNAS_HISTORICO):
        return _df_vacio_acondicionado()
    df = df.iloc[:, : len(COLUMNAS_HISTORICO)].copy()
    df.columns = COLUMNAS_HISTORICO
    for col in ["mb", "ms", "mw"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["magnitud"] = df["mw"].fillna(df["ms"]).fillna(df["mb"])
    df = df[COLUMNAS_INSTRUMENTAL]
    return _acondicionar(df, magnitud_minima=config.MAGNITUD_MINIMA_HISTORICO)


def _acondicionar(df: pd.DataFrame, magnitud_minima: float) -> pd.DataFrame:
    """Convierte las percepciones crudas en un estado interpretable y validado geofisicamente."""
    df = df.copy()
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
    if df.empty:
        return _df_vacio_acondicionado()

    mediana_prof = df["profundidad_km"].median()
    df["profundidad_km"] = df["profundidad_km"].fillna(
        mediana_prof if pd.notna(mediana_prof) else 35.0
    )

    # Filtro de rangos geofisicos validos
    mascara_valida = (
        (df["latitud"] >= config.LATITUD_MIN_VALIDA)
        & (df["latitud"] <= config.LATITUD_MAX_VALIDA)
        & (df["longitud"] >= config.LONGITUD_MIN_VALIDA)
        & (df["longitud"] <= config.LONGITUD_MAX_VALIDA)
        & (df["profundidad_km"] >= 0.0)
        & (df["profundidad_km"] <= config.PROFUNDIDAD_MAX_VALIDA_KM)
        & (df["magnitud"] >= magnitud_minima)
        & (df["magnitud"] <= config.MAGNITUD_MAX_VALIDA)
    )
    df = df[mascara_valida]
    df = df.drop_duplicates(subset=["datetime_utc", "latitud", "longitud", "magnitud"])
    df = df.sort_values("datetime_utc").reset_index(drop=True)
    return df


def _descargar_bytes_url(url: str, timeout: float = config.TIMEOUT_IGP_SEG) -> bytes:
    """Ejecuta una peticion HTTP GET devolviendo los bytes de la respuesta."""
    peticion = urllib.request.Request(
        url, headers={"User-Agent": "AgenteSismicoPeru/2.0"}
    )
    with urllib.request.urlopen(peticion, timeout=timeout) as respuesta:
        status = getattr(respuesta, "status", 200)
        if status and status >= 400:
            raise urllib.error.HTTPError(
                url, status, f"HTTP {status}", respuesta.headers, None
            )
        return respuesta.read()


def sensor_igp_en_vivo(
    dias_atras: int = 90,
    magnitud_minima: float = config.MAGNITUD_MINIMA_CATALOGO,
    carpeta_respaldo: str | os.PathLike | None = None,
    max_reintentos: int = config.MAX_REINTENTOS_IGP,
    timeout: float = config.TIMEOUT_IGP_SEG,
) -> pd.DataFrame:
    """Sensor en vivo con reintentos automaticos, exponential backoff y validacion de esquema."""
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

    contenido: bytes | None = None
    ultimo_error: Exception | None = None
    total_intentos = max(1, int(max_reintentos))

    for intento in range(1, total_intentos + 1):
        try:
            contenido = _descargar_bytes_url(url, timeout=timeout)
            if contenido:
                break
        except (urllib.error.URLError, TimeoutError, OSError) as error:
            ultimo_error = error
            print(
                f"[SENSOR IGP] Intento {intento}/{total_intentos} fallido: {error}"
            )
            if intento < total_intentos:
                espera = config.BACKOFF_BASE_SEG * (2 ** (intento - 1))
                time.sleep(espera)

    if not contenido:
        print(f"[SENSOR IGP] Fallo definitivo en descarga en vivo: {ultimo_error}")
        return _df_vacio_acondicionado()

    try:
        df_crudo = pd.read_excel(io.BytesIO(contenido))
    except Exception as error:
        print(f"[SENSOR IGP] Archivo descargado invalido o corrupto: {error}")
        return _df_vacio_acondicionado()

    df_validado = validar_esquema_instrumental(df_crudo, magnitud_minima)
    if df_validado.empty and not df_crudo.empty:
        print("[SENSOR IGP] Esquema descargado no supero la validacion geofisica.")
        return _df_vacio_acondicionado()

    if carpeta_respaldo:
        ruta_dir = Path(carpeta_respaldo)
        ruta_dir.mkdir(parents=True, exist_ok=True)
        ruta = ruta_dir / "igp_vivo_reciente.xlsx"
        ruta.write_bytes(contenido)
        print(f"[SENSOR IGP] Respaldo actualizado en {ruta}")

    return df_validado
