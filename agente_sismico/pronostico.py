"""Pronostico probabilistico de sismicidad futura del Peru.

Metodo clasico de la sismologia estadistica:
1. Ley de Gutenberg-Richter: log10(N) = a - b*M describe cuantos sismos de
   magnitud M o mayor ocurren por ano en una region.
2. Proceso de Poisson: si los sismos M>=m ocurren en promedio 'lambda' veces
   por ano, la probabilidad de al menos uno en los proximos T dias es
   1 - exp(-lambda * T / 365.25).

Tres decisiones cientificas clave:
- Solo se cuentan SISMOS PRINCIPALES (independientes, sin replicas): el
  declustering del agente los separa, y es la practica estandar para tasas
  de recurrencia (un M8 genera decenas de M5+ que inflarian la tasa).
- Cada umbral se mide en la VENTANA MAS LARGA donde el catalogo es completo:
  M >= 5.0 se detecta sin fallas desde 1960 (se usa todo el catalogo
  instrumental), mientras que M >= 4.5 solo es confiable en los ultimos
  10 anos (antes la red sismica no cubria todo el pais).
- El registro historico (1471-1959) solo documenta sismos destructivos, asi
  que no sirve para contar M5: se usa para la recurrencia de MEGASISMOS.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

MAGNITUD_COMPLETIDAD = 4.5
MC_AJUSTE = 5.0
MAGNITUD_MAXIMA_AJUSTE = 7.0
UMBRALES = (4.5, 5.0, 5.5, 6.0, 7.0)
VENTANAS_DIAS = (7, 30, 90)
DIAS_VENTANA_CORTA = 3650


def _independientes(catalogo: pd.DataFrame) -> pd.DataFrame:
    """Deja solo sismos principales si el catalogo trae la etiqueta del declustering."""
    if "rol" in catalogo.columns:
        return catalogo[catalogo["rol"] == "principal"]
    return catalogo


def _ajustar_gr(
    eventos: pd.DataFrame, anos: float, mc: float, m_max: float
) -> tuple[float, float] | None:
    """Ajusta log10(tasa anual) = a - b*M por minimos cuadrados sobre umbrales mc-m_max."""
    bordes = np.arange(mc, m_max + 0.01, 0.5)
    tasas = np.array(
        [(eventos["magnitud"] >= m).sum() for m in bordes], dtype=float
    ) / anos
    valido = tasas > 0
    if valido.sum() < 3:
        return None
    disenio = np.vstack([bordes[valido], np.ones(valido.sum())]).T
    coeficientes, *_ = np.linalg.lstsq(
        disenio, np.log10(tasas[valido]), rcond=None
    )
    return float(coeficientes[1]), float(-coeficientes[0])


def calcular_pronostico(catalogo: pd.DataFrame) -> dict:
    """Ajusta Gutenberg-Richter con todo el catalogo instrumental y deriva probabilidades.

    Trabaja solo con sismos principales (independientes). El ajuste usa los
    umbrales M >= 5.0 sobre TODO el periodo registrado (1960-hoy); la tasa
    de M >= 4.5 se mide aparte sobre los ultimos 10 anos, la unica ventana
    donde ese umbral es completo.
    """
    catalogo = _independientes(catalogo)
    catalogo = catalogo[catalogo["magnitud"] >= MC_AJUSTE]
    fecha_min = catalogo["datetime_utc"].min()
    fecha_max = catalogo["datetime_utc"].max()
    anos_base = max((fecha_max - fecha_min).days / 365.25, 1.0)
    n_eventos = len(catalogo)
    if n_eventos < 30:
        return {}

    ajuste = _ajustar_gr(catalogo, anos_base, MC_AJUSTE, MAGNITUD_MAXIMA_AJUSTE)
    if ajuste is None:
        return {}
    a, b = ajuste

    limite_corto = fecha_max - pd.Timedelta(days=DIAS_VENTANA_CORTA)
    cortos = catalogo[catalogo["datetime_utc"] >= limite_corto]
    anos_cortos = DIAS_VENTANA_CORTA / 365.25
    tasa_m45_corta = float((cortos["magnitud"] >= MAGNITUD_COMPLETIDAD).sum()) / anos_cortos

    tasas = {}
    dias_esperados = {}
    probabilidades = {}
    for umbral in UMBRALES:
        if umbral >= MC_AJUSTE:
            tasa_umbral = float(10 ** (a - b * umbral))
        else:
            tasa_umbral = tasa_m45_corta
        tasas[umbral] = tasa_umbral
        dias_esperados[umbral] = float(365.25 / tasa_umbral) if tasa_umbral > 0 else float("inf")
        probabilidades[umbral] = {
            dias: float(1 - np.exp(-tasa_umbral * dias / 365.25)) for dias in VENTANAS_DIAS
        }

    grandes = catalogo[catalogo["magnitud"] >= 5.5]
    return {
        "a": a,
        "b": b,
        "mc": MC_AJUSTE,
        "anos_base": anos_base,
        "fecha_inicio": pd.Timestamp(fecha_min),
        "fecha_ref": pd.Timestamp(fecha_max),
        "tasa_completitud_anual": float(10 ** (a - b * MC_AJUSTE)),
        "n_eventos_ventana": int(n_eventos),
        "tasas_anuales": tasas,
        "probabilidades": probabilidades,
        "dias_esperados_proximo": dias_esperados,
        "ultimo_m55": (
            pd.Timestamp(grandes["datetime_utc"].max())
            if not grandes.empty
            else None
        ),
    }


def estadistica_historica(historico: pd.DataFrame | None) -> dict | None:
    """Recurrencia de megasismos usando el registro historico (1471-1959).

    El catalogo historico del IGP solo documenta sismos destructivos, por lo
    que se usa para estimar cada cuantos anos ocurre un gran sismo, algo que
    el registro instrumental (66 anos) todavia no puede medir con precision.
    """
    if historico is None or historico.empty:
        return None
    fecha_min = historico["datetime_utc"].min()
    fecha_max = historico["datetime_utc"].max()
    anos = (fecha_max - fecha_min).days / 365.25
    for umbral in (7.5, 7.0, 6.5):
        grandes = historico[historico["magnitud"] >= umbral]
        if len(grandes) >= 3:
            return {
                "umbral": float(umbral),
                "n": int(len(grandes)),
                "anos": anos,
                "cada_anos": anos / len(grandes),
                "desde": int(fecha_min.year),
            }
    return None


def verificar_pronostico(catalogo: pd.DataFrame, fecha_corte: str) -> dict | None:
    """Backtest del pronostico: entrena con el pasado y compara con lo ocurrido.

    Ajusta Gutenberg-Richter solo con los sismos ANTERIORES a 'fecha_corte',
    predice cuantos sismos de cada umbral deberian ocurrir despues, y lo
    compara con lo que realmente ocurrio segun el catalogo. Es la prueba de
    validacion de un pronostico probabilistico.
    """
    catalogo = _independientes(catalogo)
    corte = pd.Timestamp(fecha_corte)
    pasado = catalogo[catalogo["datetime_utc"] < corte]
    futuro = catalogo[catalogo["datetime_utc"] >= corte]
    pasado = pasado[pasado["magnitud"] >= MAGNITUD_COMPLETIDAD]
    if len(pasado) < 50 or futuro.empty:
        return None

    dias_pasado = (pasado["datetime_utc"].max() - pasado["datetime_utc"].min()).days
    anos_pasado = dias_pasado / 365.25
    ajuste = _ajustar_gr(pasado, anos_pasado, MAGNITUD_COMPLETIDAD, MAGNITUD_MAXIMA_AJUSTE)
    if ajuste is None:
        return None
    a, b = ajuste

    dias_futuro = (futuro["datetime_utc"].max() - futuro["datetime_utc"].min()).days
    anos_futuro = dias_futuro / 365.25

    resultados = []
    for umbral in UMBRALES:
        esperado = float(10 ** (a - b * umbral) * anos_futuro)
        real = int((futuro["magnitud"] >= umbral).sum())
        prob = float(1 - np.exp(-esperado)) if esperado > 0 else 0.0
        resultados.append(
            {
                "umbral": float(umbral),
                "esperado": esperado,
                "real": real,
                "prob_al_menos_uno": prob,
                "ocurrio": real > 0,
            }
        )

    return {
        "fecha_corte": corte,
        "anos_pasado": anos_pasado,
        "n_pasado": int(len(pasado)),
        "anos_futuro": anos_futuro,
        "a": a,
        "b": b,
        "resultados": resultados,
    }
