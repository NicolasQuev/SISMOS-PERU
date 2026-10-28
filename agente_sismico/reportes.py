"""Generacion de reportes textuales, archivos CSV y alertas operativas del Agente Sismico."""
from __future__ import annotations

import os
import pandas as pd

from .pronostico import VENTANAS_DIAS

ZONA_PERU = "America/Lima"


def a_hora_peru(fechas):
    """Convierte fechas UTC a la hora oficial de Peru (America/Lima, UTC-5).

    Acepta una Serie de pandas o un valor unico (Timestamp o texto). Devuelve
    el mismo tipo sin zona horaria, ya en hora peruana, listo para mostrar.
    """
    if isinstance(fechas, pd.Series):
        return (
            pd.to_datetime(fechas)
            .dt.tz_localize("UTC")
            .dt.tz_convert(ZONA_PERU)
            .dt.tz_localize(None)
        )
    convertido = (
        pd.Timestamp(fechas)
        .tz_localize("UTC")
        .tz_convert(ZONA_PERU)
        .tz_localize(None)
    )
    return convertido


def generar_reporte_catalogo(catalogo_etiquetado: pd.DataFrame, ruta: str) -> str:
    """Exporta a CSV el catalogo completo con su clasificacion principal/replica."""
    columnas = [
        "datetime_utc",
        "latitud",
        "longitud",
        "profundidad_km",
        "magnitud",
        "rol",
        "principal_idx",
    ]
    salida = catalogo_etiquetado[columnas].copy()
    mapa_principal = pd.Series(
        catalogo_etiquetado["datetime_utc"].to_numpy(),
        index=catalogo_etiquetado.index,
    )
    secuencia = salida["principal_idx"].map(mapa_principal)
    secuencia = (
        a_hora_peru(secuencia)
        .dt.strftime("%Y-%m-%d %H:%M:%S")
        .fillna("")
    )
    salida["secuencia_principal_peru"] = secuencia
    salida["datetime_utc"] = a_hora_peru(salida["datetime_utc"])
    salida.columns = [
        "fecha_hora_peru",
        "latitud",
        "longitud",
        "profundidad_km",
        "magnitud",
        "rol",
        "idx_sismo_principal",
        "secuencia_principal_peru",
    ]
    os.makedirs(os.path.dirname(ruta) or ".", exist_ok=True)
    salida.to_csv(ruta, index=False, encoding="utf-8-sig")
    return ruta


def generar_reporte_secuencias(secuencias: pd.DataFrame, ruta: str) -> str:
    """Exporta a CSV la tabla resumen de secuencias principales."""
    columnas = [
        "datetime_utc",
        "latitud",
        "longitud",
        "profundidad_km",
        "magnitud",
        "n_replicas",
        "magnitud_max_replica",
        "delta_bath",
        "duracion_dias",
    ]
    salida = secuencias[columnas].copy()
    salida["datetime_utc"] = a_hora_peru(salida["datetime_utc"])
    salida.columns = [
        "fecha_principal_peru",
        "latitud",
        "longitud",
        "profundidad_km",
        "magnitud_principal",
        "numero_replicas",
        "magnitud_max_replica",
        "delta_bath",
        "duracion_secuencia_dias",
    ]
    os.makedirs(os.path.dirname(ruta) or ".", exist_ok=True)
    salida.to_csv(ruta, index=False, encoding="utf-8-sig")
    return ruta


def tiempo_relativo(fecha) -> str:
    """Formato humano: 'hoy 10:16', 'ayer 21:29' o '31/08 21:29' (hora Peru)."""
    fecha_peru = a_hora_peru(fecha)
    hoy = (
        pd.Timestamp.now(tz="UTC").tz_convert(ZONA_PERU).tz_localize(None).normalize()
    )
    dias = (hoy - fecha_peru.normalize()).days
    hora = fecha_peru.strftime("%H:%M")
    if dias == 0:
        return f"hoy {hora}"
    if dias == 1:
        return f"ayer {hora}"
    return fecha_peru.strftime("%d/%m") + f" {hora}"


def linea_evento(
    fecha, magnitud: float, latitud: float, longitud: float, detalle: str
) -> str:
    """Una linea compacta y legible para tablas de eventos."""
    from .zonas import nombre_zona

    zona = nombre_zona(latitud, longitud)
    return (
        f"{tiempo_relativo(fecha):>12} | M{magnitud:.1f} | {zona:<20} | {detalle}"
    )


def tabla_pronostico(pronostico: dict) -> list[str]:
    """Tabla de probabilidades nacional legible para humanos."""
    if not pronostico:
        return ["(datos insuficientes para el pronostico)"]
    lineas = [
        f"En el Peru ocurre un sismo de magnitud 5 o mas, en promedio, "
        f"cada ~{pronostico['dias_esperados_proximo'][5.0]:.0f} dias.",
        "Probabilidad de que ocurra al menos uno en los proximos dias:",
        "",
        f"{'':24}{'7 dias':>9}{'30 dias':>10}{'90 dias':>9}",
    ]
    etiquetas = {
        4.5: "Al menos un M>=4.5",
        5.0: "Al menos un M>=5.0",
        5.5: "Al menos un M>=5.5",
        6.0: "Al menos un M>=6.0",
        7.0: "Al menos un M>=7.0",
    }
    for umbral in sorted(pronostico["probabilidades"]):
        fila = f"{etiquetas.get(umbral, f'M>={umbral}'):24}"
        for dias in VENTANAS_DIAS:
            fila += f"{pronostico['probabilidades'][umbral][dias] * 100:8.0f}%"
        lineas.append(fila)
    lineas.append("")
    lineas.append(
        "Nota: es un pronostico de probabilidades a largo plazo; no predice fechas exactas."
    )
    return lineas


def emitir_alerta(
    evento: dict,
    diagnostico: dict,
    nivel: str,
    modo: str = "EVALUACION INDIVIDUAL",
) -> str:
    """Actuador de alerta: texto que el agente envia al COE."""
    prob = diagnostico.get("prob_al_menos_una_replica")
    prob_txt = f"{prob * 100:.0f}%" if prob is not None else "sin dato comparable"
    m_max = diagnostico.get("magnitud_max_esperada")
    m_max_txt = (
        f"~{m_max:.1f} M"
        if m_max is not None
        else "sin replica significativa esperada"
    )
    if (
        diagnostico.get("magnitud_max_p10") is not None
        and diagnostico.get("magnitud_max_p90") is not None
    ):
        m_max_txt += (
            f" (rango P10-P90: {diagnostico['magnitud_max_p10']:.1f}"
            f" - {diagnostico['magnitud_max_p90']:.1f} M)"
        )

    n_txt = f"~{diagnostico['n_replicas_esperadas']:.1f}"
    if (
        diagnostico.get("n_replicas_p10") is not None
        and diagnostico.get("n_replicas_p90") is not None
    ):
        n_txt += (
            f" (rango P10-P90: {diagnostico['n_replicas_p10']:.1f}"
            f" - {diagnostico['n_replicas_p90']:.1f})"
        )

    hora_peru = a_hora_peru(evento["datetime_utc"])
    lineas = [
        "==========================================================",
        "  ALERTA SISMICA - AGENTE DE PREDICCION DE REPLICA PERU",
        "==========================================================",
        f"MODO           : {modo}",
        "EVENTO PERCIBIDO (sensor CENSIS/IGP):",
        f"  Fecha/hora Peru: {hora_peru}",
        f"  Magnitud       : {evento['magnitud']:.1f} M",
        f"  Epicentro      : lat {evento['latitud']:.2f}, lon {evento['longitud']:.2f}",
        f"  Profundidad    : {evento['profundidad_km']:.0f} km",
        "DECISION DEL AGENTE:",
        "  Clasificacion : SISMO PRINCIPAL (evento independiente, abre secuencia propia)",
        f"  Nivel de riesgo de replicas : {nivel}",
        f"  Probabilidad de al menos una replica (modelo calibrado): {prob_txt}",
        f"  Replicas esperadas en la ventana : {n_txt}",
        f"  Magnitud maxima esperada de replica : {m_max_txt}",
        f"  Radio de vigilancia : ~{diagnostico['radio_vigilancia_km']:.0f} km alrededor del epicentro",
        f"  Ventana de vigilancia : {diagnostico['ventana_vigilancia_dias']:.0f} dias "
        "(mayor actividad en las primeras 72 horas, ley de Omori)",
        "ACCION: notificar al COE y priorizar distritos dentro del radio indicado.",
        "==========================================================",
    ]
    return "\n".join(lineas)


def emitir_aviso_replica(
    evento: dict,
    secuencia: dict,
    modo: str = "EN VIVO (fuente oficial IGP/CENSIS)",
) -> str:
    """Actuador de aviso: reporta una replica detectada y la secuencia a la que pertenece."""
    hora_peru = a_hora_peru(evento["datetime_utc"])
    principal_hora = a_hora_peru(secuencia["principal_datetime"])
    lineas = [
        "==========================================================",
        "  AVISO DE REPLICA DETECTADA - AGENTE SISMICO PERU",
        "==========================================================",
        f"MODO            : {modo}",
        "EVENTO PERCIBIDO (sensor CENSIS/IGP):",
        f"  Fecha/hora Peru: {hora_peru}",
        f"  Magnitud       : {evento['magnitud']:.1f} M",
        f"  Epicentro      : lat {evento['latitud']:.2f}, lon {evento['longitud']:.2f}",
        f"  Profundidad    : {evento['profundidad_km']:.0f} km",
        "DETECCION:",
        "  Clasificacion : REPLICA (pertenece a una secuencia activa, no es sismo independiente)",
        f"  Secuencia del : M{secuencia['principal_magnitud']:.1f} del {principal_hora} (hora Peru)",
        f"  Epicentro del principal : lat {secuencia['principal_latitud']:.2f}, "
        f"lon {secuencia['principal_longitud']:.2f}",
        f"  Distancia     : ~{secuencia['distancia_km']:.0f} km "
        f"(dentro del radio de vigilancia de {secuencia['radio_km']:.0f} km)",
        f"  Secuencia     : {secuencia['n_replicas']} replicas registradas hasta ahora",
        "ACCION: registrar en la secuencia y seguir monitoreando; sin alerta de riesgo.",
        "==========================================================",
    ]
    return "\n".join(lineas)


def guardar_texto(texto: str, ruta: str) -> str:
    os.makedirs(os.path.dirname(ruta) or ".", exist_ok=True)
    with open(ruta, "w", encoding="utf-8") as archivo:
        archivo.write(texto + "\n")
    return ruta


def tabla_pronostico_regional(
    pron_reg: list, ventanas: tuple = (7, 30, 90)
) -> list[str]:
    """Tabla legible del pronostico por regiones (una fila por ciudad)."""
    if not pron_reg:
        return ["(sin datos suficientes para el pronostico regional)"]
    dias_txt = "/".join(str(d) for d in ventanas)
    lineas = [
        "Cada region es una ciudad: cada sismo se asigna a la ciudad mas cercana.",
        "Probabilidad de un sismo de magnitud 5 o mas (y 6 o mas) en los proximos dias,",
        "y cada cuanto suele ocurrir un terremoto muy grande (megasismo) en cada zona.",
        "",
        f"{'Region':<16}{'M>=5.0 (' + dias_txt + 'd)':>20}{'M>=6.0 (' + dias_txt + 'd)':>20}"
        f"  {'Megasismo (desde 1471)':<31}Ultimo megasismo",
    ]
    for zona in pron_reg:
        celdas = []
        for umbral in (5.0, 6.0):
            probs = zona["probabilidades"].get(umbral)
            if probs:
                celdas.append("/".join(f"{probs[d] * 100:.0f}%" for d in ventanas))
            else:
                celdas.append("pocos datos")
        mega = zona["megasismo"]
        if mega:
            mega_txt = f"cada ~{mega['cada_anos']:.0f} anos (n={mega['n']}, M>={mega['umbral']:.1f})"
            ultimo_txt = f"hace {mega['anos_desde_ultimo']:.0f} anos ({mega['ultimo_anio']})"
        else:
            mega_txt = "sin registro"
            ultimo_txt = "-"
        lineas.append(
            f"{zona['zona']:<16}{celdas[0]:>20}{celdas[1]:>20}"
            f"  {mega_txt:<31}{ultimo_txt}"
        )
    lineas.append("")
    lineas.append(
        "Nota: 'pocos datos' = hay pocos sismos registrados en esa zona;"
        " 'sin registro' = no se puede estimar la frecuencia de megasismos."
    )
    lineas.append(
        "La columna 'Ultimo megasismo' ayuda a ver zonas 'atrasadas': si una zona"
        " lleva mas anos que su periodo tipico sin un gran sismo, podria estar"
        " acumulando tension."
    )
    return lineas
