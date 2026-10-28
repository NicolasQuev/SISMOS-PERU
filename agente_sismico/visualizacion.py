"""Generacion de graficos estaticos (Matplotlib) y geometria Voronoi recortada al contorno del Peru."""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config
from .pronostico import VENTANAS_DIAS

# Paleta accesible (Okabe-Ito / alto contraste apta para daltonismo)
COLOR_PRINCIPAL = "#d55e00"  # Bermellon de alta luminancia diferenciada
COLOR_REPLICA = "#0072b2"    # Azul profundo distinguible en deuteranopia/protanopia
COLOR_CONTEXTO = "#64748b"   # Gris pizarra

URL_CONTORNO_PERU = config.URL_CONTORNO_PERU


def _encabezado(ax, titulo: str, subtitulo: str, tamano: float = 14.0) -> None:
    """Titulo principal con subtitulo en lenguaje llano, sin jerga."""
    ax.set_title(titulo, fontsize=tamano, pad=30)
    ax.text(
        0.5,
        1.015,
        subtitulo,
        transform=ax.transAxes,
        ha="center",
        va="bottom",
        fontsize=10.0,
        color="#475569",
    )


def _caja(ax, texto: str, x: float, y: float, ha: str = "left") -> None:
    """Recuadro de texto explicativo dentro del grafico."""
    ax.text(
        x,
        y,
        texto,
        transform=ax.transAxes,
        ha=ha,
        va="top",
        fontsize=9.5,
        bbox=dict(boxstyle="round,pad=0.5", facecolor="#f8fafc", edgecolor="#94a3b8"),
        zorder=6,
    )


def _error_medio(real, pred) -> tuple[float, float]:
    """Error absoluto medio y R2 entre lo real y lo predicho."""
    real = np.asarray(real, dtype=float)
    pred = np.asarray(pred, dtype=float)
    mae = float(np.mean(np.abs(real - pred)))
    ss_res = float(np.sum((real - pred) ** 2))
    ss_tot = float(np.sum((real - real.mean()) ** 2))
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    return mae, r2


def _contorno_peru(
    ruta_cache: str | os.PathLike | None = None,
    url: str = URL_CONTORNO_PERU,
) -> list | None:
    """Anillos (lon, lat) del contorno del Peru. Lo descarga una vez y lo cachea."""
    if ruta_cache is None:
        ruta_cache = str(config.RUTA_CONTORNO_PERU)
    else:
        ruta_cache = str(ruta_cache)
    datos = None
    if os.path.exists(ruta_cache):
        try:
            with open(ruta_cache, "r", encoding="utf-8") as archivo:
                datos = json.load(archivo)
        except (OSError, json.JSONDecodeError):
            datos = None
    if datos is None:
        try:
            peticion = urllib.request.Request(
                url, headers={"User-Agent": "AgenteSismicoPeru/2.0"}
            )
            with urllib.request.urlopen(peticion, timeout=30) as respuesta:
                datos = json.loads(respuesta.read().decode("utf-8"))
            os.makedirs(os.path.dirname(ruta_cache), exist_ok=True)
            with open(ruta_cache, "w", encoding="utf-8") as archivo:
                json.dump(datos, archivo)
        except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as error:
            print(f"[GRAFICO] Contorno del Peru no disponible ({error}); sin mapa base")
            return None
    anillos = []
    for feature in datos.get("features", []):
        geometria = feature.get("geometry", {})
        if geometria.get("type") == "Polygon":
            anillos.append(geometria["coordinates"][0])
        elif geometria.get("type") == "MultiPolygon":
            for poligono in geometria["coordinates"]:
                anillos.append(poligono[0])
    return anillos or None


def _recortar_poligono(puntos: list, caja: tuple) -> list:
    """Recorta un poligono al rectangulo caja=(x0, y0, x1, y1) via Sutherland-Hodgman."""
    x0, y0, x1, y1 = caja

    def dentro(punto, borde):
        if borde == "oeste":
            return punto[0] >= x0
        if borde == "este":
            return punto[0] <= x1
        if borde == "sur":
            return punto[1] >= y0
        return punto[1] <= y1

    def interseccion(a, b, borde):
        if borde in ("oeste", "este"):
            x = x0 if borde == "oeste" else x1
            t = (x - a[0]) / (b[0] - a[0])
            return (x, a[1] + t * (b[1] - a[1]))
        y = y0 if borde == "sur" else y1
        t = (y - a[1]) / (b[1] - a[1])
        return (a[0] + t * (b[0] - a[0]), y)

    salida = list(puntos)
    for borde in ("oeste", "este", "sur", "norte"):
        if not salida:
            return []
        entrada = salida
        salida = []
        for i in range(len(entrada)):
            actual = entrada[i]
            previo = entrada[i - 1]
            if dentro(actual, borde):
                if not dentro(previo, borde):
                    salida.append(interseccion(previo, actual, borde))
                salida.append(actual)
            elif dentro(previo, borde):
                salida.append(interseccion(previo, actual, borde))
    return salida


def _recortar_semiplano(
    poligono: list[list[float] | tuple[float, float]],
    p_i: np.ndarray,
    p_j: np.ndarray,
) -> list[list[float]]:
    """Recorta un poligono contra el semiplano de puntos mas cercanos a p_i que a p_j."""
    if not poligono:
        return []
    medio = 0.5 * (p_i + p_j)
    normal = p_i - p_j

    def evaluar(pt) -> float:
        return float((pt[0] - medio[0]) * normal[0] + (pt[1] - medio[1]) * normal[1])

    salida: list[list[float]] = []
    n = len(poligono)
    for k in range(n):
        actual = poligono[k]
        previo = poligono[k - 1]
        v_act = evaluar(actual)
        v_prev = evaluar(previo)
        if v_act >= 0.0:
            if v_prev < 0.0:
                denom = v_prev - v_act
                t = v_prev / denom if abs(denom) > 1e-12 else 0.0
                salida.append(
                    [
                        float(previo[0] + t * (actual[0] - previo[0])),
                        float(previo[1] + t * (actual[1] - previo[1])),
                    ]
                )
            salida.append([float(actual[0]), float(actual[1])])
        elif v_prev >= 0.0:
            denom = v_prev - v_act
            t = v_prev / denom if abs(denom) > 1e-12 else 0.0
            salida.append(
                [
                    float(previo[0] + t * (actual[0] - previo[0])),
                    float(previo[1] + t * (actual[1] - previo[1])),
                ]
            )
    return salida


def celdas_voronoi_recortadas_peru(
    ciudades: list[tuple[str, float, float]],
    ruta_cache_contorno: str | os.PathLike | None = None,
) -> dict[str, list[list[float]]]:
    """Calcula para cada ciudad su poligono Voronoi recortado exactamente al contorno del Peru.

    ciudades: lista de tuplas (nombre, latitud, longitud).
    Devuelve diccionario {nombre_ciudad: [[lon, lat], ...]} listo para PyDeck PolygonLayer.
    """
    anillos = _contorno_peru(ruta_cache_contorno)
    if anillos:
        contorno_base = max(anillos, key=len)
    else:
        # Fallback rectangular si no hay archivo ni red
        contorno_base = [
            [-81.5, -18.5],
            [-68.5, -18.5],
            [-68.5, -0.0],
            [-81.5, -0.0],
        ]

    puntos = [np.array([float(lon), float(lat)]) for _nombre, lat, lon in ciudades]
    resultado: dict[str, list[list[float]]] = {}

    for idx, (nombre, _lat, _lon) in enumerate(ciudades):
        poligono: list[list[float]] = [[float(p[0]), float(p[1])] for p in contorno_base]
        for j in range(len(puntos)):
            if j != idx:
                poligono = _recortar_semiplano(poligono, puntos[idx], puntos[j])
                if not poligono:
                    break
        if len(poligono) >= 3:
            resultado[nombre] = poligono
    return resultado


def _celdas_voronoi(ciudades: list, caja: tuple) -> dict:
    """Poligono recortado de cada ciudad en la particion 'ciudad mas cercana'."""
    from scipy.spatial import Voronoi

    x0, y0, x1, y1 = caja
    dx = x1 - x0
    dy = y1 - y0
    fantasmas = [
        (x0 - 2 * dx, y0 - 2 * dy),
        (x0 - 2 * dx, y1 + 2 * dy),
        (x1 + 2 * dx, y0 - 2 * dy),
        (x1 + 2 * dx, y1 + 2 * dy),
    ]
    puntos = [(lon, lat) for _nombre, lat, lon in ciudades] + fantasmas
    voronoi = Voronoi(np.array(puntos))
    celdas = {}
    for indice in range(len(ciudades)):
        region = voronoi.regions[voronoi.point_region[indice]]
        if region and -1 not in region:
            poligono = [tuple(voronoi.vertices[v]) for v in region]
            celdas[indice] = _recortar_poligono(poligono, caja)
    return celdas


def grafico_gutenberg_richter(catalogo: pd.DataFrame, pronostico: dict, ruta: str) -> str:
    """Cuantos sismos de cada magnitud ocurren al ano, explicado en lenguaje llano."""
    eventos = catalogo
    if "rol" in eventos.columns:
        eventos = eventos[eventos["rol"] == "principal"]
    eventos = eventos[eventos["magnitud"] >= pronostico["mc"]]
    anos = pronostico["anos_base"]
    bordes = np.arange(pronostico["mc"], 8.55, 0.5)
    observado = np.array([(eventos["magnitud"] >= m).sum() for m in bordes]) / anos
    mascara = observado > 0
    ajustado = 10 ** (pronostico["a"] - pronostico["b"] * bordes)
    factor = 10 ** pronostico["b"]

    fig, ax = plt.subplots(figsize=(10.5, 7))
    ax.scatter(
        bordes[mascara],
        observado[mascara],
        s=85,
        c=COLOR_PRINCIPAL,
        edgecolor="white",
        linewidth=0.9,
        zorder=3,
        label="Datos reales del catalogo del IGP",
    )
    ax.plot(
        bordes,
        ajustado,
        c="#0f172a",
        lw=2.5,
        zorder=2,
        label="Patron que sigue la naturaleza (ajuste del agente)",
    )
    ax.axvline(
        pronostico["mc"],
        c=COLOR_REPLICA,
        ls="--",
        lw=2,
        zorder=1,
        label=f"Desde M {pronostico['mc']:.1f} el registro es confiable",
    )
    ax.set_yscale("log")
    ax.set_xlabel("Magnitud: a la izquierda los sismos moderados, a la derecha los grandes")
    ax.set_ylabel(
        "Sismos por ano de esa magnitud o mayor\n(escala logaritmica: cada linea horizontal es 10 veces mas)"
    )
    _encabezado(
        ax,
        "Cuantos sismos de cada tamano ocurren en el Peru",
        f"Solo sismos principales (sin replicas), catalogo del IGP desde "
        f"{pronostico['fecha_inicio'].year}.",
    )

    indice_cinco = int(np.where(bordes == pronostico["mc"])[0][0])
    if observado[indice_cinco] > 0:
        dias_entre = 365.25 / observado[indice_cinco]
        ax.annotate(
            f"Aqui: ~{observado[indice_cinco]:.0f} sismos M>={pronostico['mc']:.1f} por ano\n"
            f"(uno cada ~{dias_entre:.0f} dias)",
            xy=(bordes[indice_cinco], observado[indice_cinco]),
            xytext=(55, -78),
            textcoords="offset points",
            fontsize=10,
            arrowprops=dict(arrowstyle="-", color="#555555", lw=1),
            bbox=dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor="#bbbbbb"),
            zorder=5,
        )

    _caja(
        ax,
        f"Ley de Gutenberg-Richter: por cada grado que sube la\n"
        f"magnitud, hay ~{factor:.0f} veces menos sismos.\n"
        f"Ejemplo: un M>=6.0 es ~{factor:.0f} veces menos frecuente\n"
        f"que un M>=5.0. Ajuste del agente: b = {pronostico['b']:.2f}.",
        0.98,
        0.28,
        ha="right",
    )
    ax.legend(fontsize=9.5, loc="upper right")
    ax.grid(alpha=0.25, which="both")
    fig.tight_layout()
    os.makedirs(os.path.dirname(ruta) or ".", exist_ok=True)
    fig.savefig(ruta, dpi=150)
    plt.close(fig)
    return ruta


def grafico_probabilidades(pronostico: dict, ruta: str) -> str:
    """Barras de probabilidad de al menos un sismo M>=umbral en 7/30/90 dias."""
    umbrales = sorted(pronostico["probabilidades"])
    fig, ax = plt.subplots(figsize=(9, 6))
    x = np.arange(len(umbrales))
    ancho = 0.25
    colores_ventana = ["#0072b2", "#e69f00", "#d55e00"]
    for i, dias in enumerate(VENTANAS_DIAS):
        valores = [pronostico["probabilidades"][u][dias] * 100 for u in umbrales]
        barras = ax.bar(
            x + i * ancho,
            valores,
            ancho,
            color=colores_ventana[i % len(colores_ventana)],
            label=f"Proximos {dias} dias",
        )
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
    os.makedirs(os.path.dirname(ruta) or ".", exist_ok=True)
    fig.savefig(ruta, dpi=150)
    plt.close(fig)
    return ruta


def grafico_linea_tiempo(catalogo_etiquetado: pd.DataFrame, ruta: str) -> str:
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
    os.makedirs(os.path.dirname(ruta) or ".", exist_ok=True)
    fig.savefig(ruta, dpi=150)
    plt.close(fig)
    return ruta


def grafico_mapa(
    catalogo_etiquetado: pd.DataFrame,
    ruta: str,
    historico: pd.DataFrame | None = None,
    subtitulo: str | None = None,
    carpeta_cache: str | None = None,
) -> str:
    """Mapa del Peru: donde ocurren los sismos, de que tamano y que rol tienen."""
    from matplotlib.lines import Line2D

    from .zonas import CIUDADES_PERU

    fig, ax = plt.subplots(figsize=(10.5, 12))
    principales = catalogo_etiquetado[catalogo_etiquetado["rol"] == "principal"]
    replicas = catalogo_etiquetado[catalogo_etiquetado["rol"] == "replica"]

    if carpeta_cache is None:
        carpeta_cache = os.path.join(
            os.path.dirname(os.path.dirname(ruta)), "datos_vivo"
        )
    anillos = _contorno_peru(os.path.join(carpeta_cache, "peru_contorno.json"))
    if anillos:
        for anillo in anillos:
            ax.fill(
                [p[0] for p in anillo],
                [p[1] for p in anillo],
                color="#f4f1ea",
                zorder=0,
            )
            ax.plot(
                [p[0] for p in anillo],
                [p[1] for p in anillo],
                color="#9a9a9a",
                lw=0.9,
                zorder=1,
            )

    ax.scatter(
        replicas["longitud"],
        replicas["latitud"],
        s=np.maximum((replicas["magnitud"] - 2.5) ** 3, 1),
        c=COLOR_REPLICA,
        alpha=0.35,
        linewidths=0,
        zorder=2,
    )
    ax.scatter(
        principales["longitud"],
        principales["latitud"],
        s=np.maximum((principales["magnitud"] - 2.5) ** 3, 1),
        c=COLOR_PRINCIPAL,
        alpha=0.5,
        linewidths=0,
        zorder=3,
    )
    if historico is not None and len(historico) > 0:
        ax.scatter(
            historico["longitud"],
            historico["latitud"],
            marker="^",
            s=45,
            c=COLOR_CONTEXTO,
            alpha=0.65,
            linewidths=0,
            zorder=2,
        )

    for nombre, lat, lon, _costera in CIUDADES_PERU:
        ax.plot(lon, lat, marker="s", ms=3.5, color="#4d4d4d", zorder=4)
        ax.text(
            lon + 0.15,
            lat,
            nombre,
            fontsize=7.5,
            color="#333333",
            va="center",
            zorder=4,
        )

    def _punto(magnitud: float, etiqueta: str, color: str) -> Line2D:
        tamano = float(np.sqrt(max((magnitud - 2.5) ** 3, 1))) * 0.85
        return Line2D(
            [],
            [],
            marker="o",
            linestyle="none",
            color=color,
            markersize=tamano,
            alpha=0.75,
            label=etiqueta,
        )

    manejadores = [
        _punto(5.5, "Sismo principal (M5.5)", COLOR_PRINCIPAL),
        _punto(7.5, "Sismo principal (M7.5)", COLOR_PRINCIPAL),
        _punto(5.0, "Replica de una secuencia", COLOR_REPLICA),
        Line2D(
            [],
            [],
            marker="^",
            linestyle="none",
            color=COLOR_CONTEXTO,
            markersize=7,
            alpha=0.8,
            label="Registro historico (1471-1959)",
        ),
    ]
    if historico is None or len(historico) == 0:
        manejadores = manejadores[:3]

    ax.set_xlim(-84.5, -67.5)
    ax.set_ylim(-20.0, 2.0)
    ax.set_aspect(1.0 / np.cos(np.radians(-9.0)))
    ax.set_xlabel("Longitud (grados)")
    ax.set_ylabel("Latitud (grados)")
    if subtitulo is None:
        subtitulo = (
            f"{len(catalogo_etiquetado)} sismos clasificados por el agente: "
            f"el tamano del punto es la magnitud."
        )
    _encabezado(
        ax,
        "Mapa sismico del Peru: donde ocurren y que tan grandes son",
        subtitulo,
    )
    ax.legend(handles=manejadores, loc="lower left", fontsize=9.5)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    os.makedirs(os.path.dirname(ruta) or ".", exist_ok=True)
    fig.savefig(ruta, dpi=150)
    plt.close(fig)
    return ruta


def grafico_omori(ajustes: list[dict], ruta: str) -> str | None:
    """Como decaen las replicas dia a dia, con el acumulado en lenguaje llano."""
    if not ajustes:
        return None
    candidatas = [a for a in ajustes if 50 <= a.get("n_replicas", 0) <= 300]
    if not candidatas:
        candidatas = list(ajustes)

    def _clave(ajuste: dict) -> tuple[float, float]:
        r2 = ajuste.get("r2", 0.0)
        r2 = r2 if r2 == r2 else -1.0
        return (r2, -abs(ajuste.get("p", 0.0) - 1.0))

    mejor = max(candidatas, key=_clave)
    tiempos = mejor.get("_tiempos_replicas")
    tiempo_principal = mejor.get("_tiempo_principal")
    if tiempos is None or tiempo_principal is None:
        return None
    dias = (tiempos - np.datetime64(tiempo_principal)) / np.timedelta64(1, "D")
    dias = dias[dias > 0]
    if len(dias) < 10:
        return None

    bordes = np.geomspace(0.05, 365.0, 30)
    conteos, _ = np.histogram(dias, bins=bordes)
    tasas = conteos / np.diff(bordes)
    centros = np.sqrt(bordes[:-1] * bordes[1:])
    mascara = tasas > 0

    fig, ejes = plt.subplots(1, 2, figsize=(14.5, 6.2))
    ax_tasa, ax_acum = ejes

    ax_tasa.scatter(
        centros[mascara],
        tasas[mascara],
        s=55,
        c=COLOR_PRINCIPAL,
        edgecolor="white",
        linewidth=0.7,
        zorder=3,
        label="Replicas registradas por dia",
    )
    t_curva = np.geomspace(0.05, 365, 300)
    curva = mejor["K"] / (t_curva + mejor["c"]) ** mejor["p"]
    ax_tasa.plot(
        t_curva,
        curva,
        c="k",
        lw=2.2,
        zorder=2,
        label="Ajuste de la ley de Omori",
    )
    ax_tasa.set_xscale("log")
    ax_tasa.set_xlabel("Dias transcurridos desde el sismo principal (escala logaritmica)")
    ax_tasa.set_ylabel("Replicas por dia")
    _encabezado(
        ax_tasa,
        "Cada dia hay menos replicas",
        f"Ejemplo: sismo M{mejor['magnitud_principal']:.1f} de "
        f"{tiempo_principal.year}, con {mejor['n_replicas']} replicas.",
    )
    _caja(
        ax_tasa,
        f"p = {mejor['p']:.2f}, cerca del clasico (1.0)\n"
        f"R2 = {mejor['r2']:.2f}: calidad del ajuste",
        0.03,
        0.97,
    )

    dias_ordenados = np.sort(dias)
    acumulado = np.arange(1, len(dias_ordenados) + 1) / len(dias_ordenados) * 100
    ax_acum.plot(
        dias_ordenados,
        acumulado,
        c=COLOR_PRINCIPAL,
        lw=2.5,
        zorder=3,
        label="Replicas acumuladas",
    )
    mediana = float(np.percentile(dias_ordenados, 50))
    ax_acum.axvline(mediana, c="k", ls="--", lw=1.4, zorder=2)
    ax_acum.plot([mediana], [50], "o", color="k", ms=7, zorder=4)
    ax_acum.annotate(
        f"La mitad de las replicas\nocurre en los primeros {mediana:.0f} dias",
        xy=(mediana, 50),
        xytext=(28, -34),
        textcoords="offset points",
        fontsize=10,
        arrowprops=dict(arrowstyle="->", color="#555555", lw=1.2),
        bbox=dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor="#bbbbbb"),
        zorder=5,
    )
    ax_acum.set_xscale("log")
    ax_acum.set_ylim(0, 104)
    ax_acum.set_yticks([0, 25, 50, 75, 100])
    ax_acum.set_xlabel("Dias transcurridos desde el sismo principal (escala logaritmica)")
    ax_acum.set_ylabel("Porcentaje acumulado de replicas (%)")
    if mediana <= 30:
        titulo_acum = "La actividad se concentra en las primeras semanas"
    elif mediana <= 120:
        titulo_acum = "La actividad se reparte en los primeros meses"
    else:
        titulo_acum = "La actividad se extiende durante anos"
    _encabezado(
        ax_acum,
        titulo_acum,
        "Porcentaje de todas las replicas que ya habia ocurrido en cada momento.",
    )
    pct_24h = float((dias <= 1).mean() * 100)
    pct_7d = float((dias <= 7).mean() * 100)
    _caja(
        ax_acum,
        f"Primeras 24 horas: {pct_24h:.0f}% de las replicas\n"
        f"Primeros 7 dias: {pct_7d:.0f}% de las replicas",
        0.03,
        0.97,
    )
    ax_tasa.grid(alpha=0.25, which="both")
    ax_tasa.legend(fontsize=9.5, loc="upper right")
    ax_acum.grid(alpha=0.25, which="both")
    ax_acum.legend(fontsize=9.5, loc="lower right")
    fig.tight_layout()
    os.makedirs(os.path.dirname(ruta) or ".", exist_ok=True)
    fig.savefig(ruta, dpi=150)
    plt.close(fig)
    return ruta


def grafico_bath(secuencias: pd.DataFrame, ruta: str) -> str:
    """Histograma comparativo de la Ley de Bath: catalogo completo vs sismos M>=6.0/6.5 sin truncamiento."""
    con_rep = secuencias.dropna(subset=["delta_bath"])
    deltas_todos = con_rep["delta_bath"]
    deltas_fuertes = con_rep[con_rep["magnitud"] >= 6.0]["delta_bath"]
    deltas_clasicos = con_rep[con_rep["magnitud"] >= 6.5]["delta_bath"]

    fig, ax = plt.subplots(figsize=(9.5, 6))
    ax.hist(
        deltas_todos,
        bins=35,
        color="#94a3b8",
        alpha=0.45,
        edgecolor="white",
        density=True,
        label=f"Todas las secuencias M>=3.0 (media={deltas_todos.mean():.2f}, truncada por Mc)",
    )
    if len(deltas_fuertes) > 0:
        ax.hist(
            deltas_fuertes,
            bins=20,
            color=COLOR_PRINCIPAL,
            alpha=0.65,
            edgecolor="white",
            density=True,
            label=f"Sismos fuertes M>=6.0 (media={deltas_fuertes.mean():.2f})",
        )
    if len(deltas_clasicos) > 0:
        media_65 = float(deltas_clasicos.mean())
        ax.axvline(
            media_65,
            c=COLOR_PRINCIPAL,
            ls="--",
            lw=2.2,
            label=f"Media M>=6.5 (sin truncamiento Mc) = {media_65:.2f}",
        )
    ax.axvline(
        1.2,
        c=COLOR_REPLICA,
        ls=":",
        lw=2.5,
        label="Ley de Bath teorica clasica = 1.20",
    )
    ax.set_xlabel("Magnitud principal - magnitud maxima de replica (delta M)")
    ax.set_ylabel("Densidad de secuencias")
    ax.set_title(
        "Ley de Bath en el Peru: efecto del umbral de completitud Mc vs sismos mayores"
    )
    ax.legend(fontsize=9)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    os.makedirs(os.path.dirname(ruta) or ".", exist_ok=True)
    fig.savefig(ruta, dpi=150)
    plt.close(fig)
    return ruta


def grafico_importancias(metricas: dict, ruta: str) -> str:
    fig, ejes = plt.subplots(1, 2, figsize=(13, 5))
    for eje, clave, titulo, color in [
        (ejes[0], "importancia_conteo", "Modelo: numero de replicas (Mc>=4.0)", COLOR_PRINCIPAL),
        (ejes[1], "importancia_magnitud", "Modelo: magnitud maxima de replica", COLOR_REPLICA),
    ]:
        if clave in metricas and metricas[clave]:
            importancias = pd.Series(metricas[clave]).sort_values()
            eje.barh(importancias.index, importancias.values, color=color, alpha=0.85)
        eje.set_title(titulo)
        eje.set_xlabel("Importancia relativa")
        eje.grid(alpha=0.25, axis="x")
    fig.suptitle("Importancia de variables sismotectonicas en los modelos ML")
    fig.tight_layout()
    os.makedirs(os.path.dirname(ruta) or ".", exist_ok=True)
    fig.savefig(ruta, dpi=150)
    plt.close(fig)
    return ruta


def grafico_prediccion_vs_real(evaluacion: dict, ruta: str) -> str:
    """Prediccion contra realidad: sobre la linea punteada el agente acierta."""
    fig, ejes = plt.subplots(1, 2, figsize=(14.5, 6.5))

    real, pred = (np.asarray(x, dtype=float) for x in evaluacion["conteo"])
    mae, r2 = _error_medio(real, pred)
    limite = max(
        float(np.percentile(real, 99.5)), float(np.percentile(pred, 99.5)), 20.0
    ) * 1.12
    fuera = int(np.sum((real > limite) | (pred > limite)))
    eje = ejes[0]
    eje.scatter(
        real,
        pred,
        s=40,
        c=COLOR_PRINCIPAL,
        alpha=0.45,
        edgecolor="white",
        linewidth=0.3,
        zorder=3,
    )
    eje.plot([0, limite], [0, limite], c="k", ls="--", lw=1.7, zorder=2)
    eje.set_xlim(0, limite)
    eje.set_ylim(0, limite)
    eje.set_xlabel("Replicas que REALMENTE ocurrieron")
    eje.set_ylabel("Replicas que PREDIJO el agente")
    _encabezado(
        eje,
        "Numero de replicas por secuencia",
        "Cada punto es una secuencia real en validacion temporal walk-forward.",
    )
    texto_conteo = f"Error promedio: {mae:.2f} replicas\nAcierto global (R2): {r2:.2f}"
    if fuera:
        texto_conteo += f"\n{fuera} secuencias muy grandes quedan fuera del recuadro"
    _caja(eje, texto_conteo, 0.03, 0.97)
    eje.grid(alpha=0.25)

    real_m, pred_m = (np.asarray(x, dtype=float) for x in evaluacion["magnitud"])
    mae_m, r2_m = _error_medio(real_m, pred_m)
    minimo = min(float(np.min(real_m)), float(np.min(pred_m))) - 0.3
    maximo = max(float(np.max(real_m)), float(np.max(pred_m))) + 0.4
    eje_m = ejes[1]
    eje_m.scatter(
        real_m,
        pred_m,
        s=40,
        c=COLOR_REPLICA,
        alpha=0.45,
        edgecolor="white",
        linewidth=0.3,
        zorder=3,
    )
    eje_m.plot([minimo, maximo], [minimo, maximo], c="k", ls="--", lw=1.7, zorder=2)
    eje_m.set_xlim(minimo, maximo)
    eje_m.set_ylim(minimo, maximo)
    eje_m.set_xlabel("Magnitud de la mayor replica REAL")
    eje_m.set_ylabel("Magnitud de la mayor replica PREDICHA")
    _encabezado(
        eje_m,
        "Magnitud de la mayor replica",
        "Mas cerca de la linea, mejor la prediccion de que tan fuerte sera la mayor replica.",
    )
    _caja(
        eje_m,
        f"Error promedio: {mae_m:.2f} grados de magnitud\n"
        f"Acierto global (R2): {r2_m:.2f}",
        0.03,
        0.97,
    )
    eje_m.grid(alpha=0.25)

    fig.suptitle(
        "El agente frente a la realidad: que predijo y que paso de verdad",
        fontsize=15,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    os.makedirs(os.path.dirname(ruta) or ".", exist_ok=True)
    fig.savefig(ruta, dpi=150)
    plt.close(fig)
    return ruta


def grafico_probabilidades_regionales(
    pron_reg: list, ruta: str, carpeta_cache: str | None = None
) -> str | None:
    """Mapa regional: contorno del Peru + celdas Voronoi recortadas + ranking."""
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize

    zonas_con_datos = [z for z in pron_reg if z["probabilidades"].get(5.0)]
    if not zonas_con_datos:
        return None

    caja = (-85.0, -21.0, -65.0, 0.0)
    x0, y0, x1, y1 = caja
    ciudades = [(z["zona"], z["latitud"], z["longitud"]) for z in pron_reg]
    prob_por_zona = {
        z["zona"]: z["probabilidades"][5.0][30] * 100 for z in zonas_con_datos
    }
    if carpeta_cache is None:
        carpeta_cache = os.path.join(
            os.path.dirname(os.path.dirname(ruta)), "datos_vivo"
        )
    ruta_contorno = os.path.join(carpeta_cache, "peru_contorno.json")
    anillos = _contorno_peru(ruta_contorno)
    celdas_recortadas = celdas_voronoi_recortadas_peru(ciudades, ruta_contorno)

    fig, ejes = plt.subplots(
        1, 2, figsize=(14, 9), gridspec_kw={"width_ratios": [1.15, 1]}
    )
    ax_mapa, ax_barras = ejes
    valores = list(prob_por_zona.values())
    norm = Normalize(vmin=0, vmax=max(max(valores), 1.0))
    cmap = matplotlib.colormaps["cividis"]

    for nombre, _lat, _lon in ciudades:
        celda = celdas_recortadas.get(nombre) or []
        if len(celda) >= 3:
            xs = [p[0] for p in celda] + [celda[0][0]]
            ys = [p[1] for p in celda] + [celda[0][1]]
            valor = prob_por_zona.get(nombre)
            color = cmap(norm(valor)) if valor is not None else "#e2e8f0"
            ax_mapa.fill(xs, ys, color=color, alpha=0.88, zorder=2)
            ax_mapa.plot(xs, ys, color="white", lw=1.0, zorder=2.5)
    if anillos:
        for anillo in anillos:
            ax_mapa.plot(
                [p[0] for p in anillo],
                [p[1] for p in anillo],
                color="#0f172a",
                lw=1.3,
                zorder=3,
            )
    for _nombre, lat, lon in ciudades:
        ax_mapa.plot(lon, lat, "o", color="#0f172a", ms=4.0, zorder=4)
        ax_mapa.text(
            lon,
            lat - 0.3,
            _nombre,
            fontsize=7.0,
            ha="center",
            va="top",
            zorder=4,
            bbox=dict(boxstyle="round,pad=0.15", facecolor="white", alpha=0.75, edgecolor="none"),
        )
    ax_mapa.set_xlim(x0, x1)
    ax_mapa.set_ylim(y0, y1)
    lat_media = np.mean([c[1] for c in ciudades])
    ax_mapa.set_aspect(1.0 / np.cos(np.radians(lat_media)))
    ax_mapa.set_xlabel("Longitud (grados)")
    ax_mapa.set_ylabel("Latitud (grados)")
    ax_mapa.set_title(
        "Region = ciudad mas cercana (Voronoi recortado al Peru): P(M>=5.0 en 30 dias)"
    )
    ax_mapa.grid(alpha=0.25)
    barra = fig.colorbar(
        ScalarMappable(norm=norm, cmap=cmap), ax=ax_mapa, fraction=0.04, pad=0.02
    )
    barra.set_label("Probabilidad agregada 30 dias (%)")

    ordenadas = sorted(zonas_con_datos, key=lambda z: z["probabilidades"][5.0][30])
    nombres = [z["zona"] for z in ordenadas]
    valores_ordenados = [z["probabilidades"][5.0][30] * 100 for z in ordenadas]
    barras = ax_barras.barh(
        nombres,
        valores_ordenados,
        color=[cmap(norm(v)) for v in valores_ordenados],
        edgecolor="#0f172a",
        linewidth=0.4,
    )
    ax_barras.bar_label(barras, fmt="%.1f%%", fontsize=8, padding=2)
    ax_barras.set_xlabel("Probabilidad (%)")
    ax_barras.set_title("Proximos 30 dias, por region Voronoi")
    ax_barras.grid(alpha=0.25, axis="x")

    fig.suptitle(
        "Pronostico regional del Peru (escala Cividis apta para daltonismo)"
    )
    fig.tight_layout()
    os.makedirs(os.path.dirname(ruta) or ".", exist_ok=True)
    fig.savefig(ruta, dpi=150)
    plt.close(fig)
    return ruta
