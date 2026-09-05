"""Actuadores del agente: acciones virtuales que modifican el entorno.

Tres actuadores principales:
1. Reportes en CSV (catalogo etiquetado y secuencias) para los operadores.
2. Graficos del reporte visual (linea de tiempo, mapa, Omori, Bath, ML).
3. Alertas: el texto que el agente enviaria al Centro de Operaciones de
   Emergencia (COE) cuando decide que el riesgo de replicas es relevante.
"""
from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

COLOR_PRINCIPAL = "#b30000"
COLOR_REPLICA = "#e08214"
COLOR_CONTEXTO = "#7f7f7f"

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
        "secuencia_principal_peru",
        "idx_sismo_principal",
    ]
    salida.to_csv(ruta, index=False, encoding="utf-8-sig")
    return ruta


def generar_reporte_secuencias(secuencias: pd.DataFrame, ruta: str) -> str:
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
    salida.to_csv(ruta, index=False, encoding="utf-8-sig")
    return ruta


from .pronostico import VENTANAS_DIAS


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


def linea_evento(fecha, magnitud: float, latitud: float, longitud: float, detalle: str) -> str:
    """Una linea compacta y legible para tablas de eventos."""
    from .zonas import nombre_zona

    zona = nombre_zona(latitud, longitud)
    return (
        f"{tiempo_relativo(fecha):>12} | M{magnitud:.1f} | {zona:<20} | {detalle}"
    )


def tabla_pronostico(pronostico: dict) -> list:
    """Tabla de probabilidades legible para humanos."""
    if not pronostico:
        return ["(datos insuficientes para el pronostico)"]
    lineas = [
        f"En promedio, un M >= 5.0 ocurre cada ~{pronostico['dias_esperados_proximo'][5.0]:.0f} dias "
        f"en el Peru (catalogo instrumental desde "
        f"{pronostico['fecha_inicio'].year}, solo sismos principales, sin replicas; "
        "M >= 4.5 medido en los ultimos 10 anos).",
        "",
        f"{'':24}{'7 dias':>9}{'30 dias':>10}{'90 dias':>9}",
    ]
    etiquetas = {4.5: "Al menos un M>=4.5", 5.0: "Al menos un M>=5.0", 5.5: "Al menos un M>=5.5", 6.0: "Al menos un M>=6.0", 7.0: "Al menos un M>=7.0"}
    for umbral in sorted(pronostico["probabilidades"]):
        fila = f"{etiquetas.get(umbral, f'M>={umbral}'):24}"
        for dias in VENTANAS_DIAS:
            fila += f"{pronostico['probabilidades'][umbral][dias] * 100:8.0f}%"
        lineas.append(fila)
    lineas.append("")
    lineas.append(
        "Nota: pronostico estadistico de largo plazo (Gutenberg-Richter + Poisson); "
        "no predice fechas exactas."
    )
    return lineas


def grafico_gutenberg_richter(catalogo: pd.DataFrame, pronostico: dict, ruta: str) -> str:
    """Curva de recurrencia observada frente a la recta de Gutenberg-Richter ajustada."""
    eventos = catalogo
    if "rol" in eventos.columns:
        eventos = eventos[eventos["rol"] == "principal"]
    eventos = eventos[eventos["magnitud"] >= pronostico["mc"]]
    anos = pronostico["anos_base"]
    bordes = np.arange(pronostico["mc"], 8.55, 0.5)
    observado = np.array([(eventos["magnitud"] >= m).sum() for m in bordes]) / anos
    mascara = observado > 0
    ajustado = 10 ** (pronostico["a"] - pronostico["b"] * bordes)

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.scatter(
        bordes[mascara], observado[mascara], s=25, c=COLOR_PRINCIPAL,
        label="Observado (catalogo IGP)", zorder=3,
    )
    ax.plot(bordes, ajustado, c="k", lw=2, label="Ajuste Gutenberg-Richter")
    ax.axvline(pronostico["mc"], c=COLOR_REPLICA, ls=":", lw=1.5,
               label=f"Completitud M >= {pronostico['mc']}")
    ax.set_yscale("log")
    ax.set_xlabel("Magnitud (M)")
    ax.set_ylabel("Sismos principales por ano (M >= magnitud)")
    ax.set_title(
        f"Ley de Gutenberg-Richter del Peru: b = {pronostico['b']:.2f} "
        f"(catalogo desde {pronostico['fecha_inicio'].year})"
    )
    ax.legend()
    ax.grid(alpha=0.25, which="both")
    fig.tight_layout()
    fig.savefig(ruta, dpi=150)
    plt.close(fig)
    return ruta


def grafico_probabilidades(pronostico: dict, ruta: str) -> str:
    """Barras de probabilidad de al menos un sismo M>=umbral en 7/30/90 dias."""
    umbrales = sorted(pronostico["probabilidades"])
    fig, ax = plt.subplots(figsize=(9, 6))
    x = np.arange(len(umbrales))
    ancho = 0.25
    for i, dias in enumerate(VENTANAS_DIAS):
        valores = [pronostico["probabilidades"][u][dias] * 100 for u in umbrales]
        barras = ax.bar(x + i * ancho, valores, ancho, label=f"Proximos {dias} dias")
        ax.bar_label(barras, fmt="%.1f%%", fontsize=8)
    ax.set_xticks(x + ancho)
    ax.set_xticklabels([f"M >= {u}" for u in umbrales])
    ax.set_ylabel("Probabilidad (%)")
    ax.set_title(
        "Pronostico estadistico: probabilidad de sismo por ventana de tiempo (Poisson)"
    )
    ax.legend()
    ax.grid(alpha=0.25, axis="y")
    fig.tight_layout()
    fig.savefig(ruta, dpi=150)
    plt.close(fig)
    return ruta


def grafico_linea_tiempo(
    catalogo_etiquetado: pd.DataFrame, ruta: str
) -> str:
    fig, ax = plt.subplots(figsize=(14, 6))
    principales = catalogo_etiquetado[catalogo_etiquetado["rol"] == "principal"]
    replicas = catalogo_etiquetado[catalogo_etiquetado["rol"] == "replica"]
    ax.scatter(
        principales["datetime_utc"],
        principales["magnitud"],
        s=8,
        c=COLOR_PRINCIPAL,
        alpha=0.5,
        label="Sismo principal",
        linewidths=0,
    )
    ax.scatter(
        replicas["datetime_utc"],
        replicas["magnitud"],
        s=6,
        c=COLOR_REPLICA,
        alpha=0.4,
        label="Replica detectada",
        linewidths=0,
    )
    ax.set_xlabel("Fecha (UTC)")
    ax.set_ylabel("Magnitud (M)")
    ax.set_title("Catalogo sismico del Peru 1960-2026: principales y replicas detectadas")
    ax.legend(loc="upper right", markerscale=3)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(ruta, dpi=150)
    plt.close(fig)
    return ruta


def grafico_mapa(
    catalogo_etiquetado: pd.DataFrame,
    ruta: str,
    historico: pd.DataFrame | None = None,
) -> str:
    fig, ax = plt.subplots(figsize=(9, 12))
    principales = catalogo_etiquetado[catalogo_etiquetado["rol"] == "principal"]
    replicas = catalogo_etiquetado[catalogo_etiquetado["rol"] == "replica"]
    if historico is not None and len(historico) > 0:
        ax.scatter(
            historico["longitud"],
            historico["latitud"],
            marker="^",
            s=40,
            c=COLOR_CONTEXTO,
            alpha=0.6,
            label="Sismo historico (1471-1959)",
            linewidths=0,
        )
    ax.scatter(
        replicas["longitud"],
        replicas["latitud"],
        s=np.maximum((replicas["magnitud"] - 2.5) ** 3, 1),
        c=COLOR_REPLICA,
        alpha=0.35,
        label="Replica",
        linewidths=0,
    )
    ax.scatter(
        principales["longitud"],
        principales["latitud"],
        s=np.maximum((principales["magnitud"] - 2.5) ** 3, 1),
        c=COLOR_PRINCIPAL,
        alpha=0.5,
        label="Sismo principal",
        linewidths=0,
    )
    ax.set_xlim(-85, -65)
    ax.set_ylim(-21, 0)
    ax.set_xlabel("Longitud (grados)")
    ax.set_ylabel("Latitud (grados)")
    ax.set_title("Distribucion espacial de la sismicidad del Peru (todo el territorio)")
    ax.legend(loc="lower left", markerscale=0.5)
    ax.grid(alpha=0.25)
    ax.set_aspect("equal")
    fig.tight_layout()
    fig.savefig(ruta, dpi=150)
    plt.close(fig)
    return ruta


def grafico_omori(ajustes: list[dict], ruta: str) -> str | None:
    if not ajustes:
        return None
    mejor = max(ajustes, key=lambda a: a["n_replicas"])
    tiempos = mejor.pop("_tiempos_replicas", None)
    if tiempos is None:
        return None
    dias = (tiempos - np.datetime64(mejor.pop("_tiempo_principal"))) / np.timedelta64(
        1, "D"
    )
    dias = dias[dias > 0]
    bordes = np.geomspace(0.05, 365.0, 30)
    conteos, _ = np.histogram(dias, bins=bordes)
    tasas = conteos / np.diff(bordes)
    centros = np.sqrt(bordes[:-1] * bordes[1:])
    mascara = tasas > 0

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(centros[mascara], tasas[mascara], c=COLOR_PRINCIPAL, s=30, label="Tasa observada")
    t_curva = np.geomspace(0.05, 365, 200)
    curva = mejor["K"] / (t_curva + mejor["c"]) ** mejor["p"]
    ax.plot(t_curva, curva, c="k", lw=2, label="Ajuste de Omori")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Tiempo desde el sismo principal (dias)")
    ax.set_ylabel("Replicas por dia")
    ax.set_title(
        f"Ley de Omori: secuencia M{mejor['magnitud_principal']:.1f} "
        f"({mejor['n_replicas']} replicas) - p={mejor['p']:.2f}, R2={mejor['r2']:.2f}"
    )
    ax.legend()
    ax.grid(alpha=0.25, which="both")
    fig.tight_layout()
    fig.savefig(ruta, dpi=150)
    plt.close(fig)
    return ruta


def grafico_bath(secuencias: pd.DataFrame, ruta: str) -> str:
    deltas = secuencias["delta_bath"].dropna()
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.hist(deltas, bins=40, color=COLOR_PRINCIPAL, alpha=0.75, edgecolor="white")
    media = deltas.mean()
    ax.axvline(media, c="k", ls="--", lw=2, label=f"Media = {media:.2f}")
    ax.axvline(1.2, c=COLOR_REPLICA, ls=":", lw=2, label="Ley de Bath clasica = 1.2")
    ax.set_xlabel("Magnitud principal - magnitud maxima de replica (delta M)")
    ax.set_ylabel("Numero de secuencias")
    ax.set_title("Verificacion de la ley de Bath en las secuencias del Peru")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(ruta, dpi=150)
    plt.close(fig)
    return ruta


def grafico_importancias(metricas: dict, ruta: str) -> str:
    fig, ejes = plt.subplots(1, 2, figsize=(13, 5))
    for eje, clave, titulo in [
        (ejes[0], "importancia_conteo", "Modelo: numero de replicas"),
        (ejes[1], "importancia_magnitud", "Modelo: magnitud maxima de replica"),
    ]:
        importancias = pd.Series(metricas[clave]).sort_values()
        eje.barh(importancias.index, importancias.values, color=COLOR_PRINCIPAL, alpha=0.8)
        eje.set_title(titulo)
        eje.set_xlabel("Importancia")
        eje.grid(alpha=0.25, axis="x")
    fig.suptitle("Importancia de variables en los modelos de Random Forest")
    fig.tight_layout()
    fig.savefig(ruta, dpi=150)
    plt.close(fig)
    return ruta


def grafico_prediccion_vs_real(evaluacion: dict, ruta: str) -> str:
    fig, ejes = plt.subplots(1, 2, figsize=(13, 6))
    real, pred = evaluacion["conteo"]
    ejes[0].scatter(real, pred, s=10, c=COLOR_PRINCIPAL, alpha=0.4, linewidths=0)
    limite = max(np.max(real), np.max(pred)) * 1.05
    ejes[0].plot([0, limite], [0, limite], c="k", ls="--", lw=1)
    ejes[0].set_xlabel("Replicas reales")
    ejes[0].set_ylabel("Replicas predichas")
    ejes[0].set_title("Numero de replicas (set de prueba 2016-2026)")
    ejes[0].grid(alpha=0.25)

    real_m, pred_m = evaluacion["magnitud"]
    ejes[1].scatter(real_m, pred_m, s=10, c=COLOR_REPLICA, alpha=0.4, linewidths=0)
    limite_m = max(np.max(real_m), np.max(pred_m)) + 0.5
    ejes[1].plot(
        [min(real_m), limite_m], [min(real_m), limite_m], c="k", ls="--", lw=1
    )
    ejes[1].set_xlabel("Magnitud maxima real")
    ejes[1].set_ylabel("Magnitud maxima predicha")
    ejes[1].set_title("Magnitud maxima de replica (set de prueba)")
    ejes[1].grid(alpha=0.25)
    fig.suptitle("Prediccion del agente frente a la realidad (datos no vistos)")
    fig.tight_layout()
    fig.savefig(ruta, dpi=150)
    plt.close(fig)
    return ruta


def emitir_alerta(evento: dict, diagnostico: dict, nivel: str, modo: str = "EVALUACION INDIVIDUAL") -> str:
    """Actuador de alerta: texto que el agente envia al COE."""
    prob = diagnostico.get("prob_al_menos_una_replica")
    prob_txt = f"{prob * 100:.0f}%" if prob is not None else "sin dato comparable"
    m_max = diagnostico.get("magnitud_max_esperada")
    m_max_txt = f"~{m_max:.1f} M" if m_max is not None else "sin replica significativa esperada"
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
        f"  Probabilidad de al menos una replica (sismos pasados similares): {prob_txt}",
        f"  Replicas esperadas en la ventana : ~{diagnostico['n_replicas_esperadas']:.1f}",
        f"  Magnitud maxima esperada de replica : {m_max_txt}",
        f"  Radio de vigilancia : ~{diagnostico['radio_vigilancia_km']:.0f} km alrededor del epicentro",
        f"  Ventana de vigilancia : {diagnostico['ventana_vigilancia_dias']:.0f} dias "
        "(mayor actividad en las primeras 72 horas, ley de Omori)",
        "ACCION: notificar al COE y priorizar distritos dentro del radio indicado.",
        "==========================================================",
    ]
    return "\n".join(lineas)


def emitir_aviso_replica(
    evento: dict, secuencia: dict, modo: str = "EN VIVO (fuente oficial IGP/CENSIS)"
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
    os.makedirs(os.path.dirname(ruta), exist_ok=True)
    with open(ruta, "w", encoding="utf-8") as archivo:
        archivo.write(texto + "\n")
    return ruta


def tabla_pronostico_regional(
    pron_reg: list, ventanas: tuple = (7, 30, 90)
) -> list:
    """Tabla legible del pronostico por regiones (una fila por ciudad)."""
    if not pron_reg:
        return ["(sin datos suficientes para el pronostico regional)"]
    dias_txt = "/".join(str(d) for d in ventanas)
    lineas = [
        f"Cada region es una ciudad: el sismo se asigna a la ciudad mas cercana"
        " (particion de Voronoi del Peru).",
        "Ley de Gutenberg-Richter por region (principales M>=5.0, 1960-hoy) + Poisson;",
        "los megasismos combinan el registro historico (1471-1959) con el instrumental.",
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
        "Nota: 'pocos datos' = menos de 20 principales M>=5.0 en la region desde 1960;"
        " 'sin registro' = sin recurrencia estimable desde 1471."
    )
    lineas.append(
        "Poisson es 'sin memoria': la probabilidad no crece con los anos transcurridos."
    )
    lineas.append(
        "La columna 'Ultimo' deja ver brechas: si lleva mas anos que la recurrencia"
    )
    lineas.append(
        "media (ej. 60 anos con 'cada ~30'), la zona esta 'atrasada' (brecha sismica)."
    )
    return lineas


def grafico_probabilidades_regionales(pron_reg: list, ruta: str) -> str | None:
    """Mapa de circulos por region coloreado por probabilidad + ranking de barras."""
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize
    from matplotlib.patches import Circle

    zonas_con_datos = [z for z in pron_reg if z["probabilidades"].get(5.0)]
    if not zonas_con_datos:
        return None
    fig, ejes = plt.subplots(
        1, 2, figsize=(14, 9), gridspec_kw={"width_ratios": [1.1, 1]}
    )
    ax_mapa, ax_barras = ejes
    valores = [z["probabilidades"][5.0][30] * 100 for z in zonas_con_datos]
    norm = Normalize(vmin=0, vmax=max(max(valores), 1.0))
    cmap = matplotlib.colormaps["YlOrRd"]

    for zona in zonas_con_datos:
        p30 = zona["probabilidades"][5.0][30] * 100
        color = cmap(norm(p30))
        radio_grados = zona["radio_km"] / 111.0
        ax_mapa.add_patch(
            Circle(
                (zona["longitud"], zona["latitud"]),
                radio_grados,
                facecolor=color,
                edgecolor="k",
                linewidth=0.6,
                alpha=0.45,
                zorder=2,
            )
        )
        ax_mapa.plot(
            zona["longitud"], zona["latitud"], "o",
            color="k", ms=3, zorder=3,
        )
        ax_mapa.text(
            zona["longitud"], zona["latitud"] - 0.35, zona["zona"],
            fontsize=6.5, ha="center", va="top", zorder=4,
        )
    ax_mapa.set_xlim(-85, -65)
    ax_mapa.set_ylim(-21, 0)
    ax_mapa.set_xlabel("Longitud (grados)")
    ax_mapa.set_ylabel("Latitud (grados)")
    ax_mapa.set_title("Region = ciudad mas cercana: probabilidad de al menos un M>=5.0 (30 dias)")
    ax_mapa.grid(alpha=0.25)
    ax_mapa.set_aspect("equal")
    barra = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), ax=ax_mapa, fraction=0.04, pad=0.02)
    barra.set_label("Probabilidad 30 dias (%)")

    ordenadas = sorted(zonas_con_datos, key=lambda z: z["probabilidades"][5.0][30])
    nombres = [z["zona"] for z in ordenadas]
    valores_ordenados = [z["probabilidades"][5.0][30] * 100 for z in ordenadas]
    barras = ax_barras.barh(
        nombres, valores_ordenados,
        color=[cmap(norm(v)) for v in valores_ordenados],
        edgecolor="k", linewidth=0.4,
    )
    ax_barras.bar_label(barras, fmt="%.1f%%", fontsize=8, padding=2)
    ax_barras.set_xlabel("Probabilidad (%)")
    ax_barras.set_title("Proximos 30 dias, por region")
    ax_barras.grid(alpha=0.25, axis="x")

    fig.suptitle("Pronostico regional del Peru: cada sismo pertenece a la ciudad mas cercana")
    fig.tight_layout()
    fig.savefig(ruta, dpi=150)
    plt.close(fig)
    return ruta
