"""Pronostico regional: probabilidad de sismos por regiones del Peru.

Cada region ES una ciudad: todo sismo cuyo epicentro cae mas cerca de una
ciudad que de cualquier otra pertenece a esa region (particion de Voronoi).
Ningun evento queda fuera: los sismos marinos y los historicos que solo
traen coordenadas, sin nombre de lugar, se asignan a su ciudad mas cercana.

Cada region combina los DOS catalogos con las ventanas donde cada uno es
confiable:

- Catalogo instrumental (1960-hoy, completo para M >= 5.0): ajusta la ley
  de Gutenberg-Richter de la region y da las probabilidades de M >= 5.0 y
  M >= 6.0 en ventanas de 7, 30 y 90 dias (proceso de Poisson).
- Catalogo historico (1471-1959, solo documenta sismos destructivos): los
  megasismos M >= 7.5 de la region estiman la recurrencia de grandes
  terremotos y el ano del ultimo, para ver si la zona lleva una brecha.

Ojo: Poisson es 'sin memoria' (la probabilidad no crece con los anos
transcurridos); la columna del ultimo megasismo es la que deja ver brechas.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .pronostico import VENTANAS_DIAS, _ajustar_gr
from .razonamiento import distancia_haversine
from .zonas import CIUDADES_PERU

MC_ZONA = 5.0
M_MAX_ZONA = 7.0
UMBRAL_MEGASISMO = 7.5
UMBRAL_MEGASISMO_SECUNDARIO = 7.0
MIN_EVENTOS_ZONA = 20
RADIO_ZONA_KM = 250.0


def _matriz_distancias(latitudes, longitudes) -> np.ndarray:
    """Distancia (km) de cada evento a cada ciudad. Forma (n_eventos, n_ciudades)."""
    phi = np.radians(np.asarray(latitudes, dtype=float))[:, None]
    lam = np.radians(np.asarray(longitudes, dtype=float))[:, None]
    phi_ciudad = np.radians(np.array([c[1] for c in CIUDADES_PERU], dtype=float))[None, :]
    lam_ciudad = np.radians(np.array([c[2] for c in CIUDADES_PERU], dtype=float))[None, :]
    dphi = phi_ciudad - phi
    dlam = lam_ciudad - lam
    a = np.sin(dphi / 2) ** 2 + np.cos(phi) * np.cos(phi_ciudad) * np.sin(dlam / 2) ** 2
    return 2 * 6371.0 * np.arcsin(np.sqrt(a))


def calcular_pronostico_regionales(
    catalogo_etiquetado: pd.DataFrame,
    historico: pd.DataFrame | None = None,
    radio_km: float = RADIO_ZONA_KM,
) -> list[dict]:
    """Calcula el pronostico de cada region (ciudad mas cercana) ordenado por riesgo a 30 dias."""
    sub = catalogo_etiquetado
    if "rol" in sub.columns:
        sub = sub[sub["rol"] == "principal"]
    sub = sub[sub["magnitud"] >= MC_ZONA].reset_index(drop=True)
    if len(sub) < MIN_EVENTOS_ZONA:
        return []

    fecha_min = sub["datetime_utc"].min()
    fecha_max = sub["datetime_utc"].max()
    anos_base = max((fecha_max - fecha_min).days / 365.25, 1.0)

    distancias = _matriz_distancias(sub["latitud"].to_numpy(), sub["longitud"].to_numpy())
    ciudad_mas_cercana = distancias.argmin(axis=1)

    pronosticos = []
    for indice, (nombre, lat_ciudad, lon_ciudad, _costera) in enumerate(CIUDADES_PERU):
        eventos = sub[ciudad_mas_cercana == indice]
        pronosticos.append(
            _pronostico_zona(
                nombre, lat_ciudad, lon_ciudad, eventos, anos_base, historico, radio_km
            )
        )

    def _probabilidad_30d(zona: dict) -> float:
        prob = zona["probabilidades"].get(5.0, {}).get(30)
        return -1.0 if prob is None else prob

    pronosticos.sort(key=_probabilidad_30d, reverse=True)
    return pronosticos


def _pronostico_zona(
    nombre: str,
    latitud: float,
    longitud: float,
    eventos: pd.DataFrame,
    anos_base: float,
    historico: pd.DataFrame | None,
    radio_km: float,
) -> dict:
    resultado = {
        "zona": nombre,
        "latitud": latitud,
        "longitud": longitud,
        "radio_km": radio_km,
        "n_principales": int(len(eventos)),
        "anos_base": anos_base,
        "a": None,
        "b": None,
        "probabilidades": {},
        "megasismo": None,
    }
    if len(eventos) >= MIN_EVENTOS_ZONA:
        ajuste = _ajustar_gr(eventos, anos_base, MC_ZONA, M_MAX_ZONA)
        if ajuste is not None:
            a, b = ajuste
            resultado["a"] = a
            resultado["b"] = b
            for umbral in (5.0, 6.0):
                tasa = 10 ** (a - b * umbral)
                resultado["probabilidades"][umbral] = {
                    dias: float(1 - np.exp(-tasa * dias / 365.25)) for dias in VENTANAS_DIAS
                }
    resultado["megasismo"] = _recurrencia_megasismos(eventos, historico, latitud, longitud, radio_km)
    return resultado


def verificar_pronostico_regionales(
    catalogo_etiquetado: pd.DataFrame, fecha_corte: str
) -> list[dict]:
    """Backtest regional: entrena GR de cada region con el pasado y compara con lo ocurrido.

    Ajusta Gutenberg-Richter por region SOLO con los principales M>=5.0
    anteriores a 'fecha_corte', predice cuantos M>=5.0 y M>=6.0 deberian
    ocurrir despues y compara con lo real. Criterio de consistencia por
    celda: |real - esperado| <= 2*raiz(esperado + 1), la banda de ~95% de
    un proceso Poisson (el ratio real/esperado se dispara cuando los
    conteos son chicos; la banda de Poisson es la comparacion justa).
    """
    sub = catalogo_etiquetado
    if "rol" in sub.columns:
        sub = sub[sub["rol"] == "principal"]
    sub = sub[sub["magnitud"] >= MC_ZONA].reset_index(drop=True)
    corte = pd.Timestamp(fecha_corte)
    pasado = sub[sub["datetime_utc"] < corte]
    futuro = sub[sub["datetime_utc"] >= corte]
    if len(pasado) < MIN_EVENTOS_ZONA or futuro.empty:
        return []

    anos_pasado = max(
        (pasado["datetime_utc"].max() - pasado["datetime_utc"].min()).days / 365.25, 1.0
    )
    anos_futuro = max(
        (futuro["datetime_utc"].max() - futuro["datetime_utc"].min()).days / 365.25, 1.0
    )

    indice_pasado = _matriz_distancias(
        pasado["latitud"].to_numpy(), pasado["longitud"].to_numpy()
    ).argmin(axis=1)
    indice_futuro = _matriz_distancias(
        futuro["latitud"].to_numpy(), futuro["longitud"].to_numpy()
    ).argmin(axis=1)

    resultados = []
    for indice, (nombre, _lat, _lon, _costera) in enumerate(CIUDADES_PERU):
        zona_pasado = pasado[indice_pasado == indice]
        if len(zona_pasado) < MIN_EVENTOS_ZONA:
            continue
        ajuste = _ajustar_gr(zona_pasado, anos_pasado, MC_ZONA, M_MAX_ZONA)
        if ajuste is None:
            continue
        a, b = ajuste
        zona_futuro = futuro[indice_futuro == indice]
        por_umbral = []
        for umbral in (5.0, 6.0):
            esperado = float(10 ** (a - b * umbral) * anos_futuro)
            real = int((zona_futuro["magnitud"] >= umbral).sum())
            banda = 2 * math.sqrt(esperado + 1.0)
            por_umbral.append(
                {
                    "umbral": umbral,
                    "esperado": esperado,
                    "real": real,
                    "consistente": bool(abs(real - esperado) <= banda),
                }
            )
        resultados.append(
            {
                "zona": nombre,
                "n_pasado": int(len(zona_pasado)),
                "b": float(b),
                "anos_pasado": anos_pasado,
                "anos_futuro": anos_futuro,
                "resultados": por_umbral,
            }
        )
    resultados.sort(key=lambda r: r["resultados"][0]["real"], reverse=True)
    return resultados


def _recurrencia_megasismos(
    eventos_zona: pd.DataFrame,
    historico: pd.DataFrame | None,
    latitud: float | None,
    longitud: float | None,
    radio_km: float,
) -> dict | None:
    """Recurrencia de megasismos en la region usando historico (1471-1959) + instrumental."""
    if latitud is None or historico is None or historico.empty:
        return None
    distancias = np.array(
        [
            distancia_haversine(latitud, longitud, float(lat), float(lon))
            for lat, lon in zip(historico["latitud"], historico["longitud"])
        ]
    )
    hist_zona = historico[distancias <= radio_km]
    for umbral in (UMBRAL_MEGASISMO, UMBRAL_MEGASISMO_SECUNDARIO):
        hist_grandes = hist_zona[hist_zona["magnitud"] >= umbral]
        inst_grandes = eventos_zona[eventos_zona["magnitud"] >= umbral]
        if len(hist_grandes) + len(inst_grandes) >= 2:
            break
    else:
        return None

    fechas = list(hist_grandes["datetime_utc"]) + list(inst_grandes["datetime_utc"])
    inicio = pd.Timestamp(min(fechas))
    fin = pd.Timestamp(max(fechas))
    hoy = fin
    if len(eventos_zona):
        hoy = max(hoy, pd.Timestamp(eventos_zona["datetime_utc"].max()))
    anos = max((fin - inicio).days / 365.25, 1.0)
    if anos < 25:
        return None
    tasa_anual = len(fechas) / anos
    return {
        "umbral": float(umbral),
        "n": int(len(fechas)),
        "n_historico": int(len(hist_grandes)),
        "n_instrumental": int(len(inst_grandes)),
        "anos": anos,
        "cada_anos": float(anos / len(fechas)),
        "prob_1_anio": float(1 - np.exp(-tasa_anual)),
        "prob_90_dias": float(1 - np.exp(-tasa_anual * 90 / 365.25)),
        "ultimo": fin,
        "ultimo_anio": int(fin.year),
        "anos_desde_ultimo": float((hoy - fin).days / 365.25),
    }
