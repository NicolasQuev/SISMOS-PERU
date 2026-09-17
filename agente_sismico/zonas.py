"""Nombres de zona para los epicentros: traduce coordenadas a lugares conocidos.

El agente percibe latitud y longitud, pero los humanos entienden nombres.
Con una lista fija de ciudades peruanas se asigna a cada sismo la ciudad
cercana mas probable: 'Arequipa', 'frente a Marcona', etc.

Las ciudades costeras se usan para sismos marinos ('frente a X'); las de
sierra y selva para eventos continentales lejanos ('zona de Huancayo').
"""
from __future__ import annotations

import json
import os

import numpy as np

from .razonamiento import distancia_haversine

# (nombre, latitud, longitud, es_costera)
CIUDADES_PERU = [
    ("Lima", -12.05, -77.04, True),
    ("Arequipa", -16.41, -71.54, False),
    ("Marcona", -15.35, -75.15, True),
    ("Camaná", -16.62, -72.71, True),
    ("Piura", -5.19, -80.63, True),
    ("Trujillo", -8.11, -79.03, True),
    ("Chiclayo", -6.77, -79.84, True),
    ("Chimbote", -9.08, -78.59, True),
    ("Ica", -14.07, -75.73, False),
    ("Ayacucho", -13.16, -74.22, False),
    ("Cusco", -13.53, -71.97, False),
    ("Puno", -15.84, -70.02, False),
    ("Tacna", -18.01, -70.25, True),
    ("Huancayo", -12.07, -75.21, False),
    ("Pucallpa", -8.38, -74.55, False),
    ("Iquitos", -3.75, -73.25, False),
    ("Moyobamba", -6.03, -76.97, False),
]

LIMITE_CIUDAD_KM = 110.0
LIMITE_COSTA_KM = 450.0

RUTA_CONTORNO = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "salida",
    "datos_vivo",
    "peru_contorno.json",
)
_ANILLOS: list | None = None
_ANILLOS_CARGADOS = False


def _anillos_peru() -> list | None:
    """Anillos del contorno del Peru (cache local). None si no esta disponible."""
    global _ANILLOS, _ANILLOS_CARGADOS
    if _ANILLOS_CARGADOS:
        return _ANILLOS
    _ANILLOS_CARGADOS = True
    try:
        with open(RUTA_CONTORNO, "r", encoding="utf-8") as archivo:
            datos = json.load(archivo)
    except (OSError, ValueError):
        return None
    anillos = []
    for feature in datos.get("features", []):
        geometria = feature.get("geometry", {})
        if geometria.get("type") == "Polygon":
            anillos.append(np.asarray(geometria["coordinates"][0], dtype=float))
        elif geometria.get("type") == "MultiPolygon":
            for poligono in geometria["coordinates"]:
                anillos.append(np.asarray(poligono[0], dtype=float))
    _ANILLOS = anillos or None
    return _ANILLOS


def _sobre_tierra(latitud: float, longitud: float) -> bool | None:
    """True si el punto cae dentro del contorno del Peru (tierra firme).

    Devuelve None cuando el contorno no esta disponible: en ese caso el
    llamador decide con una regla geografica simple.
    """
    anillos = _anillos_peru()
    if not anillos:
        return None
    for anillo in anillos:
        xs = anillo[:, 0]
        ys = anillo[:, 1]
        dentro = False
        j = len(xs) - 1
        for i in range(len(xs)):
            if (ys[i] > latitud) != (ys[j] > latitud):
                cruce = (xs[j] - xs[i]) * (latitud - ys[i]) / (ys[j] - ys[i]) + xs[i]
                if longitud < cruce:
                    dentro = not dentro
            j = i
        if dentro:
            return True
    return False


def nombre_zona(latitud: float, longitud: float) -> str:
    """Devuelve el lugar peruano mas reconocible cerca del epicentro.

    Reglas:
    - Muy cerca de una ciudad (<= 110 km): el nombre directo.
    - En el mar y alineado con una ciudad costera: 'frente a X'.
    - En el interior: 'zona de {ciudad mas cercana}'.
    """
    mas_cercana, dist_cercana = None, None
    mas_costera, dist_costera, lon_costera = None, None, None
    for nombre, lat_ciudad, lon_ciudad, es_costera in CIUDADES_PERU:
        distancia = distancia_haversine(latitud, longitud, lat_ciudad, lon_ciudad)
        if dist_cercana is None or distancia < dist_cercana:
            mas_cercana, dist_cercana = nombre, distancia
        if es_costera and (dist_costera is None or distancia < dist_costera):
            mas_costera, dist_costera, lon_costera = nombre, distancia, lon_ciudad

    if dist_cercana <= LIMITE_CIUDAD_KM:
        return mas_cercana
    if dist_costera <= LIMITE_COSTA_KM and dist_costera <= dist_cercana * 1.5:
        en_tierra = _sobre_tierra(latitud, longitud)
        if en_tierra is False or (en_tierra is None and longitud < lon_costera):
            return f"frente a {mas_costera}"
    return f"zona de {mas_cercana}"
