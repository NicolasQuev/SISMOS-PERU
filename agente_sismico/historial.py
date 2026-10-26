"""Historial de metricas del agente: que cambio desde la ultima vez que se uso.

Cada vez que el agente cierra su ciclo guarda una foto de su desempeno en
``salida/historial_metricas.json``. Con ese archivo el agente puede responder
"que cambio desde la ultima vez" sin depender de la memoria de nadie: cuanto
subio o bajo cada metrica respecto a la corrida anterior.

El historial es del MODELO (metricas de entrenamiento y evaluacion), no de los
sismos en vivo; los eventos nuevos desde la ultima consulta ya los reporta
``estado_vivo.json``.
"""
from __future__ import annotations

import datetime
import json
import os

MAXIMO_CORRIDAS = 100

# En estas metricas un valor MENOR es mejor; el resto (R2) es mayor-mejor.
MENOR_MEJOR = {
    "conteo": {"mae", "rmse", "mae_log", "baseline_mae"},
    "magnitud": {"mae", "rmse", "baseline_mae"},
}

DATOS_ORDEN = [
    ("n_eventos", "Eventos catalogo"),
    ("n_principales", "Principales"),
    ("n_replicas", "Replicas"),
    ("n_entrenamiento", "Secuencias entren."),
    ("n_prueba", "Secuencias prueba"),
]

METRICAS_ORDEN = [
    ("conteo", "Conteo", ["mae", "mae_log", "rmse", "r2", "baseline_mae"]),
    ("magnitud", "Magnitud", ["mae", "rmse", "r2", "baseline_mae"]),
]

ETIQUETAS_METRICA = {
    "mae": "MAE",
    "mae_log": "MAE (log)",
    "rmse": "RMSE",
    "r2": "R2",
    "baseline_mae": "Baseline MAE",
}


def construir_entrada(
    metricas: dict,
    catalogo_etiquetado,
    delta_bath_medio,
    reentrenado: bool,
    pronostico: dict | None = None,
    regional: list | None = None,
) -> dict:
    """Arma la foto de esta corrida a partir del estado interno del agente."""
    roles = {}
    if catalogo_etiquetado is not None and "rol" in catalogo_etiquetado.columns:
        roles = catalogo_etiquetado["rol"].value_counts()
    return {
        "fecha": datetime.datetime.now().isoformat(timespec="seconds"),
        "reentrenado": bool(reentrenado),
        "n_eventos": int(len(catalogo_etiquetado)) if catalogo_etiquetado is not None else 0,
        "n_principales": int(roles.get("principal", 0)),
        "n_replicas": int(roles.get("replica", 0)),
        "n_entrenamiento": metricas.get("n_entrenamiento"),
        "n_prueba": (metricas.get("conteo") or {}).get("n_prueba"),
        "conteo": metricas.get("conteo", {}),
        "magnitud": metricas.get("magnitud", {}),
        "delta_bath_medio": delta_bath_medio,
        "pronostico": _foto_pronostico(pronostico, regional),
    }


def _foto_pronostico(pronostico: dict | None, regional: list | None) -> dict:
    """Version compacta y serializable del pronostico para guardar en el historial."""
    nacional = {}
    for umbral, por_dias in (pronostico or {}).get("probabilidades", {}).items():
        nacional[str(umbral)] = {str(d): float(v) for d, v in por_dias.items()}
    zonas = {}
    for zona in regional or []:
        probabilidades = zona.get("probabilidades", {})
        if probabilidades.get(5.0):
            zonas[zona["zona"]] = {
                str(umbral): {str(d): float(v) for d, v in probabilidades[umbral].items()}
                for umbral in (5.0, 6.0)
                if umbral in probabilidades
            }
    return {"nacional": nacional, "regional": zonas}


def _prob_de(entrada: dict | None, umbral: float, dias: int, zona: str | None = None):
    """Probabilidad (0-1) guardada en una corrida; None si no hay dato."""
    if not entrada:
        return None
    pron = entrada.get("pronostico") or {}
    try:
        if zona is None:
            return pron["nacional"][str(umbral)][str(dias)]
        return pron["regional"][zona][str(umbral)][str(dias)]
    except (KeyError, TypeError):
        return None


def delta_probabilidad(
    anterior: dict | None,
    actual: dict | None,
    umbral: float,
    dias: int,
    zona: str | None = None,
):
    """Cambio de probabilidad entre dos corridas, en fraccion (0-1). None si falta."""
    antes = _prob_de(anterior, umbral, dias, zona)
    ahora = _prob_de(actual, umbral, dias, zona)
    if antes is None or ahora is None:
        return None
    return ahora - antes


def lineas_diff_pronostico(
    anterior: dict | None, actual: dict | None, dias: int = 30
) -> list[str]:
    """Lineas con el cambio de cada probabilidad respecto a la corrida anterior."""
    if anterior is None or actual is None:
        return []
    lineas = [
        f"CAMBIOS EN EL PRONOSTICO ({dias} dias; los pp son puntos porcentuales)",
        "-" * 46,
    ]
    for umbral in (4.5, 5.0, 5.5, 6.0, 7.0):
        ahora = _prob_de(actual, umbral, dias)
        delta = delta_probabilidad(anterior, actual, umbral, dias)
        if ahora is None:
            continue
        cambio = f"{delta * 100:+.3f} pp" if delta is not None else "sin comparacion"
        lineas.append(f"  Nacional M>={umbral:<4}: {ahora * 100:6.2f}% ({cambio})")

    regional_actual = (actual.get("pronostico") or {}).get("regional") or {}
    if regional_actual:
        top = sorted(
            regional_actual,
            key=lambda z: (_prob_de(actual, 5.0, dias, z) or 0),
            reverse=True,
        )[:5]
        lineas.append("")
        for zona in top:
            ahora = _prob_de(actual, 5.0, dias, zona)
            delta = delta_probabilidad(anterior, actual, 5.0, dias, zona)
            cambio = f"{delta * 100:+.3f} pp" if delta is not None else "sin comparacion"
            lineas.append(f"  {zona:<12} M>=5.0: {ahora * 100:6.2f}% ({cambio})")
    return lineas


def cargar(ruta: str) -> list:
    """Lee el historial; devuelve lista vacia si no existe o esta corrupto."""
    if not os.path.exists(ruta):
        return []
    try:
        with open(ruta, "r", encoding="utf-8") as archivo:
            datos = json.load(archivo)
    except (OSError, ValueError):
        return []
    return datos if isinstance(datos, list) else []


def registrar(ruta: str, entrada: dict, maximo: int = MAXIMO_CORRIDAS) -> dict | None:
    """Guarda la corrida y devuelve la anterior (None si es la primera).

    Se conservan solo las ultimas ``maximo`` corridas para que el archivo no
    crezca sin limite.
    """
    historial = cargar(ruta)
    anterior = historial[-1] if historial else None
    historial.append(entrada)
    historial = historial[-maximo:]
    os.makedirs(os.path.dirname(ruta) or ".", exist_ok=True)
    with open(ruta, "w", encoding="utf-8") as archivo:
        json.dump(historial, archivo, ensure_ascii=False, indent=2)
    return anterior


def lineas_diff(anterior: dict | None, actual: dict | None = None) -> list[str]:
    """Lineas legibles con lo que cambio entre la corrida anterior y la actual."""
    if actual is None:
        anterior, actual = None, anterior
    if anterior is None or actual is None:
        return [
            "CAMBIOS RESPECTO A LA CORRIDA ANTERIOR",
            "-" * 42,
            "  (primer registro: todavia no hay corrida anterior)",
        ]

    filas = []
    for clave, etiqueta in DATOS_ORDEN:
        fila = _comparar_entero(etiqueta, anterior.get(clave), actual.get(clave))
        if fila:
            filas.append(fila)
    for bloque, etiqueta, metricas in METRICAS_ORDEN:
        for metrica in metricas:
            fila = _comparar_flotante(
                f"{etiqueta} {ETIQUETAS_METRICA.get(metrica, metrica)}",
                (anterior.get(bloque) or {}).get(metrica),
                (actual.get(bloque) or {}).get(metrica),
                menor_mejor=metrica in MENOR_MEJOR.get(bloque, set()),
            )
            if fila:
                filas.append(fila)

    if filas and all("sin cambios" in fila for fila in filas):
        filas.append("  (nada cambio respecto a la corrida anterior)")

    return [
        f"CAMBIOS RESPECTO A LA CORRIDA ANTERIOR ({_fecha_corta(anterior)})",
        "-" * 46,
        f"  {'Reentrenado':<24}: "
        f"{'si' if actual.get('reentrenado') else 'no (cerebro reutilizado)'}",
        *filas,
    ]


def _fecha_corta(entrada: dict) -> str:
    return str(entrada.get("fecha", "?")).replace("T", " ")[:16]


def _comparar_entero(etiqueta: str, anterior, actual) -> str | None:
    if actual is None:
        return None
    if anterior is None:
        return f"  {etiqueta:<24}: - -> {actual}"
    if actual == anterior:
        return f"  {etiqueta:<24}: {anterior} (sin cambios)"
    return f"  {etiqueta:<24}: {anterior} -> {actual} ({actual - anterior:+d})"


def _comparar_flotante(
    etiqueta: str, anterior, actual, menor_mejor: bool
) -> str | None:
    if actual is None:
        return None
    if anterior is None:
        return f"  {etiqueta:<24}: - -> {actual:.3f}"
    delta = actual - anterior
    if abs(delta) < 1e-9:
        return f"  {etiqueta:<24}: {actual:.3f} (sin cambios)"
    mejora = (delta < 0) if menor_mejor else (delta > 0)
    return (
        f"  {etiqueta:<24}: {anterior:.3f} -> {actual:.3f} "
        f"({delta:+.3f}, {'mejora' if mejora else 'empeora'})"
    )
