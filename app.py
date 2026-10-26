"""Panel web del Agente Sismico del Peru (Streamlit).

Lee las salidas que ya genera el agente (salida/cerebro.joblib, salida/graficos
y salida/estado_vivo.json) y las presenta como panel de monitoreo:

- Resumen en vivo: ultima consulta, alertas y mapa.
- Pronostico nacional y regional (Gutenberg-Richter + Poisson).
- Secuencias principales y eventos recientes clasificados por el agente.
- Desempeno del modelo ML (Random Forest) y leyes empiricas (Omori, Bath).
- Backtest contra el pasado real.
- Simulador: evalua un sismo nuevo con el cerebro entrenado.

Uso:  streamlit run app.py
"""
from __future__ import annotations

import datetime as dt
import json
import os
import subprocess
import sys

import joblib
import numpy as np
import pandas as pd
import pydeck as pdk
import streamlit as st

RAIZ = os.path.dirname(os.path.abspath(__file__))
if RAIZ not in sys.path:
    sys.path.insert(0, RAIZ)

from agente_sismico.accion import a_hora_peru
from agente_sismico import historial as mod_historial
from agente_sismico.razonamiento import distancia_haversine, nivel_riesgo
from agente_sismico.zonas import CIUDADES_PERU, nombre_zona

SALIDA = os.path.join(RAIZ, "salida")
GRAFICOS = os.path.join(SALIDA, "graficos")
CEREBRO = os.path.join(SALIDA, "modelos", "cerebro.joblib")
ESTADO_VIVO = os.path.join(SALIDA, "estado_vivo.json")
REPORTE_VIVO = os.path.join(SALIDA, "reporte_en_vivo.txt")
BACKTEST = os.path.join(SALIDA, "backtest_pronostico.txt")
HISTORIAL = os.path.join(SALIDA, "historial_metricas.json")

VENTANAS = (7, 30, 90)


def pct(valor: float | None) -> str:
    """Formatea una probabilidad 0-1 como porcentaje legible."""
    if valor is None:
        return "-"
    return f"{valor * 100:.0f}%"


def pct_fino(valor: float | None, decimales: int = 2) -> str:
    """Porcentaje con decimales, para que se note el movimiento entre corridas."""
    if valor is None:
        return "-"
    return f"{valor * 100:.{decimales}f}%"


def _redondea(valor):
    """Redondea a 3 decimales para las tablas del panel; deja None igual."""
    return round(valor, 3) if isinstance(valor, float) else valor


def fecha_peru(valor, formato: str = "%d/%m/%Y %H:%M") -> str:
    """Fecha UTC del catalogo traducida a hora de Peru, lista para mostrar."""
    if valor is None or pd.isna(valor):
        return "-"
    return a_hora_peru(pd.Timestamp(valor)).strftime(formato)


def fechas_peru(serie: pd.Series, formato: str = "%d/%m/%Y %H:%M") -> pd.Series:
    """Igual que fecha_peru, para una columna completa de fechas UTC."""
    return a_hora_peru(pd.to_datetime(serie)).dt.strftime(formato).fillna("")


@st.cache_resource(show_spinner="Cargando cerebro del agente...")
def cargar_cerebro(ruta: str, mtime: float) -> dict | None:
    """Carga el cerebro persistido; la clave incluye mtime para refrescarlo."""
    if not os.path.exists(ruta):
        return None
    try:
        return joblib.load(ruta)
    except Exception as error:
        st.error(f"No se pudo leer el cerebro del agente: {error}")
        return None


@st.cache_data(show_spinner=False)
def leer_texto(ruta: str, mtime: float) -> str | None:
    """Lee un archivo de texto de salida, cacheado por fecha de modificacion."""
    if not os.path.exists(ruta):
        return None
    with open(ruta, "r", encoding="utf-8", errors="replace") as archivo:
        return archivo.read()


def mtime_de(ruta: str) -> float:
    """Fecha de modificacion (o 0.0) para invalidar la cache de Streamlit."""
    try:
        return os.path.getmtime(ruta)
    except OSError:
        return 0.0


def leer_estado_vivo() -> dict:
    """Estado persistente del modo en vivo (ultima consulta, contadores)."""
    try:
        with open(ESTADO_VIVO, "r", encoding="utf-8") as archivo:
            return json.load(archivo)
    except (OSError, ValueError):
        return {}


def tabla_nacional(pron: dict) -> pd.DataFrame:
    """Tabla de probabilidades nacionales por umbral y ventana."""
    filas = []
    for umbral, ventanas in sorted(pron.get("probabilidades", {}).items()):
        fila = {"Umbral": f"M >= {umbral:.1f}"}
        for dias in VENTANAS:
            fila[f"{dias} dias"] = pct(ventanas.get(dias))
        espera = pron.get("dias_esperados_proximo", {}).get(umbral)
        fila["Uno cada"] = (
            f"~{espera:.0f} dias" if espera and espera != float("inf") else "-"
        )
        filas.append(fila)
    return pd.DataFrame(filas)


def tabla_regional(regional: list) -> pd.DataFrame:
    """Tabla de probabilidades por region (Voronoi por ciudad)."""
    filas = []
    for zona in regional:
        probabilidades = zona.get("probabilidades", {})
        fila = {"Region": zona["zona"]}
        for umbral in (5.0, 6.0):
            for dias in VENTANAS:
                valor = probabilidades.get(umbral, {}).get(dias)
                fila[f"M>={umbral:.1f} {dias}d"] = pct(valor)
        mega = zona.get("megasismo")
        if mega:
            recurrencia = (
                f"uno cada ~{mega['cada_anos']:.0f} anos "
                f"(n={mega['n']}, M>={mega['umbral']:.1f})"
            )
            if mega["anos_desde_ultimo"] > mega["cada_anos"]:
                recurrencia += " - EN BRECHA"
            fila["Megasismos: uno cada"] = recurrencia
            fila["Ultimo megasismo"] = (
                f"{mega['ultimo_anio']} (hace {mega['anos_desde_ultimo']:.0f} anos)"
            )
        else:
            fila["Megasismos: uno cada"] = "sin registro suficiente"
            fila["Ultimo megasismo"] = "-"
        filas.append(fila)
    return pd.DataFrame(filas)


def tabla_secuencias(secuencias: pd.DataFrame, minimo_replicas: int, cantidad: int) -> pd.DataFrame:
    """Tabla legible de las secuencias principales mas activas (primero las mayores)."""
    sub = secuencias[secuencias["n_replicas"] >= minimo_replicas]
    sub = sub.sort_values("n_replicas", ascending=False).head(cantidad).copy()
    tabla = pd.DataFrame(
        {
            "Fecha (Peru)": fechas_peru(sub["datetime_utc"], "%d/%m/%Y"),
            "Zona del epicentro": [
                nombre_zona(lat, lon)
                for lat, lon in zip(sub["latitud"], sub["longitud"])
            ],
            "Magnitud principal": sub["magnitud"].map(lambda m: f"{m:.1f}"),
            "Replicas detectadas": sub["n_replicas"].astype(int),
            "Mayor replica (M)": sub["magnitud_max_replica"].map(
                lambda m: "-" if pd.isna(m) else f"{m:.1f}"
            ),
            "Delta Bath": sub["delta_bath"].map(
                lambda d: "-" if pd.isna(d) else f"{d:.2f}"
            ),
            "Duracion (dias)": sub["duracion_dias"].map(lambda d: f"{d:.0f}"),
            "Latitud": sub["latitud"].round(2),
            "Longitud": sub["longitud"].round(2),
            "Profundidad (km)": sub["profundidad_km"].round(0).astype(int),
        }
    )
    return tabla.reset_index(drop=True)


def tabla_eventos_recientes(etiquetado: pd.DataFrame, cantidad: int = 60) -> pd.DataFrame:
    """Ultimos eventos del catalogo con su clasificacion legible."""
    indices = etiquetado.reset_index(drop=True)
    recientes = indices.tail(cantidad).iloc[::-1].copy()
    replicas_por_principal = (
        indices[indices["rol"] == "replica"].groupby("principal_idx").size()
    )

    clasificaciones = []
    for fila in recientes.itertuples():
        if fila.rol == "principal":
            n = int(replicas_por_principal.get(fila.principal_idx, 0))
            clasificaciones.append(f"PRINCIPAL ({n} replicas)")
        else:
            principal = indices.iloc[fila.principal_idx]
            distancia = distancia_haversine(
                principal["latitud"],
                principal["longitud"],
                fila.latitud,
                fila.longitud,
            )
            clasificaciones.append(
                f"REPLICA de M{principal['magnitud']:.1f} "
                f"{nombre_zona(principal['latitud'], principal['longitud'])} "
                f"(~{distancia:.0f} km)"
            )

    tabla = pd.DataFrame(
        {
            "Fecha y hora (Peru)": fechas_peru(recientes["datetime_utc"]),
            "Zona": [
                nombre_zona(lat, lon)
                for lat, lon in zip(recientes["latitud"], recientes["longitud"])
            ],
            "Magnitud": recientes["magnitud"].map(lambda m: f"{m:.1f}"),
            "Profundidad (km)": recientes["profundidad_km"].round(0).astype(int),
            "Clasificacion": clasificaciones,
        }
    )
    return tabla.reset_index(drop=True)


def banner_censis() -> None:
    """Banner de conexion oficial al CENSIS / IGP con indicador visual en vivo."""
    st.markdown(
        """
        <div style="display: flex; justify-content: space-between; align-items: center; background: linear-gradient(135deg, #091224 0%, #172554 100%); border: 1px solid #1e3a8a; border-left: 5px solid #ef4444; padding: 14px 20px; border-radius: 10px; margin-bottom: 20px; box-shadow: 0 4px 20px rgba(0,0,0,0.35);">
            <div>
                <div style="display: flex; align-items: center; gap: 8px;">
                    <span style="display: inline-block; width: 10px; height: 10px; border-radius: 50%; background-color: #ef4444; box-shadow: 0 0 12px #ef4444;"></span>
                    <span style="color: #f87171; font-weight: 700; font-size: 11px; letter-spacing: 1.5px; text-transform: uppercase;">Estación Sismológica en Red • CENSIS - IGP</span>
                </div>
                <h3 style="margin: 4px 0 2px 0; color: #ffffff; font-size: 18px; font-weight: 700;">Centro Sismológico Nacional del Perú (IGP)</h3>
                <p style="margin: 0; font-size: 12px; color: #93c5fd;">Monitoreo en tiempo real de la subducción de la Placa de Nazca y sismicidad cortical.</p>
            </div>
            <div>
                <a href="https://ultimosismo.igp.gob.pe/" target="_blank" style="background: linear-gradient(180deg, #ef4444 0%, #dc2626 100%); color: white; padding: 9px 16px; text-decoration: none; border-radius: 6px; font-weight: 600; font-size: 13px; display: inline-flex; align-items: center; gap: 6px; box-shadow: 0 2px 10px rgba(239, 68, 68, 0.4);">
                    <span>📡 Abrir Portal CENSIS</span>
                    <span style="font-size: 11px;">↗</span>
                </a>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def mapa_interactivo_pydeck(
    etiquetado: pd.DataFrame,
    cerebro: dict | None = None,
    cantidad: int = 150,
    mag_minima: float = 3.5,
    mostrar_gps: bool = True,
    mostrar_predicciones: bool = True,
) -> None:
    """Renderiza un mapa 3D/2D interactivo con PyDeck de los sismos mas recientes,

    con marcador GPS tipo pin y burbuja flotante sobre el ultimo sismo, y burbujas
    translucidas de predicciones / vigilancia futura.
    """
    if etiquetado is None or etiquetado.empty:
        st.info("Sin datos de catalogo para mostrar el mapa.")
        return

    sub = etiquetado[etiquetado["magnitud"] >= mag_minima].tail(cantidad).copy()
    if sub.empty:
        st.warning(f"No hay sismos con magnitud >= {mag_minima} en la seleccion.")
        return

    # 1. Puntos del catalogo clasificados por profundidad focal
    colores = []
    for prof in sub["profundidad_km"]:
        if prof < 60:
            colores.append([255, 68, 68, 210])   # Superficial: rojo/coral
        elif prof <= 300:
            colores.append([0, 229, 255, 190])   # Intermedio: cyan
        else:
            colores.append([168, 85, 247, 190])  # Profundo: purpura
    sub["color"] = colores
    sub["radio_m"] = (sub["magnitud"] - 2.5).clip(lower=0.5) ** 3 * 1600 + 4000
    sub["fecha_txt"] = fechas_peru(sub["datetime_utc"])
    sub["mag_txt"] = sub["magnitud"].map(lambda m: f"M {m:.1f}")
    sub["prof_txt"] = sub["profundidad_km"].round(0).astype(int).map(lambda p: f"{p} km")
    sub["zona_txt"] = [nombre_zona(lat, lon) for lat, lon in zip(sub["latitud"], sub["longitud"])]
    sub["rol_txt"] = sub["rol"].map(lambda r: "Sismo Principal" if r == "principal" else "Réplica")
    sub["tipo_elemento"] = "Sismo Registrado"

    capa_puntos = pdk.Layer(
        "ScatterplotLayer",
        data=sub,
        get_position=["longitud", "latitud"],
        get_color="color",
        get_radius="radio_m",
        pickable=True,
        opacity=0.85,
        stroked=True,
        filled=True,
        line_width_min_pixels=1,
        get_line_color=[255, 255, 255, 160],
    )

    capas = [capa_puntos]

    # 2. Burbujas de Prediccion y Vigilancia Futura (Translúcidas / Transparentes)
    if mostrar_predicciones and cerebro:
        filas_pred = []
        # Secuencias principales recientes en vigilancia de réplicas
        sec = cerebro.get("secuencias")
        if sec is not None and not sec.empty:
            limite_dias = etiquetado["datetime_utc"].max() - pd.Timedelta(days=75)
            principales_activas = sec[sec["datetime_utc"] >= limite_dias].tail(5)
            for _, fila_s in principales_activas.iterrows():
                r_km = float(fila_s.get("radio_gk_km", 75.0))
                filas_pred.append(
                    {
                        "latitud": float(fila_s["latitud"]),
                        "longitud": float(fila_s["longitud"]),
                        "radio_m": r_km * 1000.0,
                        "tipo_elemento": "Área de Vigilancia de Réplicas (Gardner-Knopoff)",
                        "zona_txt": nombre_zona(fila_s["latitud"], fila_s["longitud"]),
                        "mag_txt": f"M {fila_s['magnitud']:.1f}",
                        "fecha_txt": fecha_peru(fila_s["datetime_utc"]),
                        "prof_txt": f"{int(fila_s['profundidad_km'])} km",
                        "rol_txt": f"{int(fila_s['n_replicas'])} réplicas registradas",
                        "etiqueta_pred": f"🔮 Vigilancia: {r_km:.0f} km\n{nombre_zona(fila_s['latitud'], fila_s['longitud'])}",
                        "color_relleno": [245, 158, 11, 40],   # Ambar muy transparente
                        "color_borde": [245, 158, 11, 180],
                    }
                )

        # Regiones con alta probabilidad de sismo futuro (Voronoi a 30 dias)
        regional = cerebro.get("pronostico_regional") or []
        ciudades_dict = {c[0]: (c[1], c[2]) for c in CIUDADES_PERU}
        for reg in regional[:4]:
            p_30 = reg.get("probabilidades", {}).get(5.0, {}).get(30)
            if p_30 and p_30 >= 0.18 and reg["zona"] in ciudades_dict:
                lat_c, lon_c = ciudades_dict[reg["zona"]]
                filas_pred.append(
                    {
                        "latitud": float(lat_c),
                        "longitud": float(lon_c),
                        "radio_m": 80000.0,
                        "tipo_elemento": "Pronóstico Probabilístico Regional (30 días)",
                        "zona_txt": reg["zona"],
                        "mag_txt": "M ≥ 5.0",
                        "fecha_txt": "Próximos 30 días",
                        "prof_txt": "Corteza / Subducción",
                        "rol_txt": f"Probabilidad: {p_30 * 100:.0f}%",
                        "etiqueta_pred": f"⚠️ Pronóstico {reg['zona']}\nP(M≥5.0): {p_30 * 100:.0f}% (30d)",
                        "color_relleno": [59, 130, 246, 32],   # Azul electrico muy transparente
                        "color_borde": [59, 130, 246, 170],
                    }
                )

        if filas_pred:
            df_pred = pd.DataFrame(filas_pred)
            capa_pred_burbujas = pdk.Layer(
                "ScatterplotLayer",
                data=df_pred,
                get_position=["longitud", "latitud"],
                get_radius="radio_m",
                get_fill_color="color_relleno",
                stroked=True,
                get_line_color="color_borde",
                line_width_min_pixels=1.5,
                pickable=True,
            )
            capa_pred_texto = pdk.Layer(
                "TextLayer",
                data=df_pred,
                get_position=["longitud", "latitud"],
                get_text="etiqueta_pred",
                get_size=11,
                get_color=[255, 255, 255, 230],
                get_background_color=[15, 23, 42, 195],
                get_border_color=[148, 163, 184, 180],
                get_border_width=1,
                get_alignment_baseline="'center'",
                background_padding=[4, 7, 4, 7],
                pickable=True,
            )
            capas.extend([capa_pred_burbujas, capa_pred_texto])

    # 3. Pin de GPS con Burbuja flotante roja sobre el ULTIMO SISMO
    ultimo_sismo = etiquetado.iloc[-1]
    if mostrar_gps and ultimo_sismo is not None:
        df_gps = pd.DataFrame(
            [
                {
                    "latitud": float(ultimo_sismo["latitud"]),
                    "longitud": float(ultimo_sismo["longitud"]),
                    "magnitud": float(ultimo_sismo["magnitud"]),
                    "zona": nombre_zona(ultimo_sismo["latitud"], ultimo_sismo["longitud"]),
                    "fecha": fecha_peru(ultimo_sismo["datetime_utc"], "%d/%m/%Y %H:%M"),
                    "etiqueta_gps": (
                        f"📍 ÚLTIMO SISMO REGISTRADO\n"
                        f"M {ultimo_sismo['magnitud']:.1f} • {nombre_zona(ultimo_sismo['latitud'], ultimo_sismo['longitud'])}\n"
                        f"{fecha_peru(ultimo_sismo['datetime_utc'], '%d/%m/%Y %H:%M')}"
                    ),
                    "tipo_elemento": "Último Sismo (GPS Pin)",
                    "mag_txt": f"M {ultimo_sismo['magnitud']:.1f}",
                    "prof_txt": f"{int(ultimo_sismo['profundidad_km'])} km",
                    "zona_txt": nombre_zona(ultimo_sismo["latitud"], ultimo_sismo["longitud"]),
                    "fecha_txt": fecha_peru(ultimo_sismo["datetime_utc"]),
                    "rol_txt": "Último evento detectado por la red sismológica",
                }
            ]
        )
        # Radar exterior rojo de atencion
        capa_gps_radar = pdk.Layer(
            "ScatterplotLayer",
            data=df_gps,
            get_position=["longitud", "latitud"],
            get_radius=38000,
            get_fill_color=[239, 68, 68, 55],
            stroked=True,
            get_line_color=[255, 30, 30, 255],
            line_width_min_pixels=2.5,
            pickable=True,
        )
        # Pin central solido del GPS
        capa_gps_pin = pdk.Layer(
            "ScatterplotLayer",
            data=df_gps,
            get_position=["longitud", "latitud"],
            get_radius=11000,
            get_fill_color=[239, 68, 68, 255],
            stroked=True,
            get_line_color=[255, 255, 255, 255],
            line_width_min_pixels=3,
            pickable=True,
        )
        # Burbuja roja flotante encima del pin (GPS Callout)
        capa_gps_burbuja = pdk.Layer(
            "TextLayer",
            data=df_gps,
            get_position=["longitud", "latitud"],
            get_text="etiqueta_gps",
            get_size=13,
            get_color=[255, 255, 255, 255],
            get_background_color=[220, 38, 38, 245],
            get_border_color=[255, 255, 255, 240],
            get_border_width=1.5,
            get_alignment_baseline="'bottom'",
            get_pixel_offset=[0, -28],
            background_padding=[6, 10, 6, 10],
            pickable=True,
        )
        capas.extend([capa_gps_radar, capa_gps_pin, capa_gps_burbuja])

    vista = pdk.ViewState(
        latitude=-9.19,
        longitude=-75.015,
        zoom=4.8,
        pitch=25,
    )

    tooltip = {
        "html": """
        <div style="background-color: #0f172a; color: #f8fafc; padding: 10px 14px; border-radius: 8px; border: 1px solid #334155; font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; box-shadow: 0 10px 25px rgba(0,0,0,0.5);">
            <div style="font-weight: 700; font-size: 14px; color: #f43f5e; margin-bottom: 4px;">{tipo_elemento}</div>
            <div style="font-size: 15px; font-weight: 600; color: #ffffff; margin-bottom: 4px;">{mag_txt} • {zona_txt}</div>
            <div style="font-size: 12px; color: #94a3b8; margin-bottom: 6px;">{fecha_txt}</div>
            <div style="font-size: 12px;"><b>Profundidad / Capa:</b> <span style="color: #38bdf8;">{prof_txt}</span></div>
            <div style="font-size: 12px;"><b>Detalle:</b> <span style="color: #fbbf24;">{rol_txt}</span></div>
        </div>
        """,
        "style": {"backgroundColor": "transparent", "color": "white"}
    }

    deck = pdk.Deck(
        layers=capas,
        initial_view_state=vista,
        map_style="dark",
        tooltip=tooltip,
    )
    st.pydeck_chart(deck, use_container_width=True)

    st.markdown(
        """
        <div style="display: flex; gap: 16px; flex-wrap: wrap; font-size: 12px; margin-top: -10px; margin-bottom: 15px; justify-content: center; background: #0f172a; padding: 10px 16px; border-radius: 6px; border: 1px solid #1e293b;">
            <span><span style="display:inline-block; width:12px; height:12px; border-radius:50%; background:#ef4444; border:2px solid #fff; margin-right:5px;"></span><b>📍 Pin GPS Rojo:</b> Último sismo</span>
            <span><span style="display:inline-block; width:12px; height:12px; border-radius:50%; background:rgba(245,158,11,0.4); border:1px solid #f59e0b; margin-right:5px;"></span><b>🟡 Burbuja Ámbar:</b> Vigilancia de Réplicas Futuras</span>
            <span><span style="display:inline-block; width:12px; height:12px; border-radius:50%; background:rgba(59,130,246,0.4); border:1px solid #3b82f6; margin-right:5px;"></span><b>🔵 Burbuja Azul:</b> Alta Probabilidad Regional (30d)</span>
            <span><span style="display:inline-block; width:10px; height:10px; border-radius:50%; background:#ff4444; margin-right:5px;"></span>&lt;60km</span>
            <span><span style="display:inline-block; width:10px; height:10px; border-radius:50%; background:#00e5ff; margin-right:5px;"></span>60-300km</span>
            <span><span style="display:inline-block; width:10px; height:10px; border-radius:50%; background:#a855f7; margin-right:5px;"></span>&gt;300km</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def cabecera() -> dict:
    """Dibuja la cabecera y devuelve el estado en vivo."""
    banner_censis()
    estado = leer_estado_vivo()
    st.title("Agente Sísmico del Perú")
    st.caption(
        "Monitoreo de sismicidad y pronóstico de réplicas • Fuente oficial: IGP / CENSIS • "
        "Pronóstico probabilístico científico de largo plazo."
    )
    ultima = estado.get("actualizado")
    ultima_corta = "sin datos"
    if ultima:
        try:
            ultima_corta = pd.Timestamp(ultima).strftime("%d/%m/%Y %H:%M")
        except Exception:
            ultima_corta = str(ultima)[:16].replace("T", " ")
    ultimo_evento = estado.get("ultimo_procesado")
    ultimo_evento_corto = "-"
    if ultimo_evento:
        try:
            ultimo_evento_corto = fecha_peru(ultimo_evento, "%d/%m/%Y %H:%M")
        except (ValueError, TypeError):
            ultimo_evento_corto = str(ultimo_evento)

    columnas = st.columns([1.1, 0.9, 1.2])
    columnas[0].metric(
        "Última consulta al sistema",
        ultima_corta,
        help="Última corrida del ciclo en vivo (hora local del equipo).",
    )
    columnas[1].metric(
        "Alertas / avisos de réplica",
        f"{estado.get('total_alertas', 0)} / {estado.get('total_avisos_replicas', 0)}",
        help=(
            "Acumulado histórico: alertas de sismo principal y réplicas avisadas "
            "como parte de una secuencia."
        ),
    )
    columnas[2].metric(
        "Último evento en Perú",
        ultimo_evento_corto,
        help="Sismo más reciente que el agente percibió y clasificó.",
    )
    return estado


def barra_lateral(cerebro: dict | None) -> None:
    """Panel lateral: estado del cerebro y boton de actualizacion en vivo."""
    with st.sidebar:
        st.header("Estado del agente")
        if cerebro is None:
            st.warning("No hay cerebro entrenado. Ejecuta main.py una vez.")
        else:
            creado = str(cerebro.get("creado", "-")).replace("T", " ")[:16]
            st.write(f"Cerebro entrenado: {creado}")
            metricas = cerebro.get("metricas", {})
            conteo = metricas.get("conteo", {})
            if conteo:
                cortes = metricas.get("cortes", [])
                ventana = f"{str(cortes[0]['corte'])[:4]}-2026" if cortes else "2006-2026"
                st.write(
                    f"Modelo de produccion reentrenado con "
                    f"{metricas.get('n_entrenamiento', '-')} secuencias y evaluado "
                    f"walk-forward con {conteo.get('n_prueba', '-')} de prueba "
                    f"({ventana})."
                )
            delta_bath = cerebro.get("delta_bath_medio")
            delta_bath_texto = (
                f"{delta_bath:.2f}" if isinstance(delta_bath, (int, float)) else "-"
            )
            st.write(
                "Leyes ajustadas: "
                f"{len(cerebro.get('ajustes_omori', []))} secuencias de Omori; "
                f"Bath delta M medio = {delta_bath_texto}."
            )

        st.divider()
        st.subheader("Actualizar datos")
        st.caption(
            "Consulta el portal del IGP y reentrena si hay sismos nuevos. "
            "Puede tardar varios minutos."
        )
        if st.button("Consultar IGP ahora", type="primary"):
            ejecutar_agente()

        st.divider()
        with st.expander("ℹ️ ¿Cómo funciona este Agente? (Arquitectura Completa)", expanded=False):
            st.markdown(
                r"""
                Este agente inteligente opera bajo un ciclo continuo de 6 fases sismológicas y computacionales:

                #### 1. 📡 Percepción y Sensores (Ingesta)
                * **Conexión en Vivo:** Consulta la API oficial de CENSIS-IGP (`ultimosismo.igp.gob.pe`) filtrado exclusivamente a la caja geográfica del Perú.
                * **Caché Parquet:** Convierte catálogos históricos de más de 25,000 registros (1960–2026 y 1471–1959) a formato columnar comprimido, acelerando la lectura en más de 180x.

                #### 2. ⚡ Declustering Gardner-Knopoff (Fase 2)
                * **Separación de Sismos:** Aplica ventanas espacio-temporales dinámicas en función de la magnitud $M$ para discernir eventos independientes (*sismos principales*) de eventos encadenados (*réplicas*).
                * **Algoritmo Acelerado:** Optimizado a $O(N \log N)$ mediante búsqueda binaria cronológica y prefiltros espaciales (*bounding boxes*).

                #### 3. 📐 Leyes Geofísicas Empíricas (Fase 3a)
                * **Gutenberg-Richter ($\log_{10} N = a - bM$):** Modela la tasa anual de recurrencia en el Perú ($b \approx 0.94$).
                * **Proceso de Poisson:** Deduce la probabilidad de al menos un sismo de magnitud $\ge M$ en ventanas de 7, 30 y 90 días.
                * **Ley de Omori Modificada ($n(t) = K/(t+c)^p$):** Modela el ritmo de decaimiento temporal de las réplicas ($p \approx 0.88$).
                * **Ley de Bath ($\Delta M \approx 1.2$):** Estima el salto de magnitud entre el sismo principal y su mayor réplica.

                #### 4. 🤖 Machine Learning con Control de Censura (Fase 3b)
                * **Modelos Predictivos:** Dos árboles Random Forest ajustados sobre más de 8,600 secuencias para predecir cantidad de réplicas esperadas y magnitud máxima.
                * **Control de Censura a la Derecha:** Excluye del entrenamiento aquellas secuencias cuya ventana de réplicas aún está abierta en el presente, impidiendo que el modelo aprenda conteos incompletos.
                * **Control de Censura a la Izquierda ($M_c$):** Homogeneización de umbrales instrumentales ante la escasez de estaciones previa a los años 2000.

                #### 5. 🎯 Doble Validación Rigurosa
                * **Estándar 80/20 Cronológico:** Entrenamiento con el primer 80% (1960–2020) y prueba con el último 20% (2020–2026, nunca visto).
                * **Walk-Forward Progresivo:** 3 cortes temporales históricos (2006, 2011, 2016) evaluados contra la realidad observada en catálogo.

                #### 6. 🚨 Acción y Telemetría en Vivo
                * Clasificación automatizada de riesgo: **ALTO** ($M \ge 6.5$ o $\ge 20$ réplicas), **MEDIO** ($M \ge 5.5$ o $\ge 5$ réplicas) o **BAJO**.
                * Proyección geoespacial interactiva del epicentro, radio de vigilancia en kilómetros y brechas sísmicas regionales.
                """
            )


def ejecutar_agente() -> None:
    """Ejecuta main.py en el mismo entorno y refresca el panel."""
    entorno = dict(os.environ)
    entorno["PYTHONIOENCODING"] = "utf-8"
    with st.status("Ejecutando el agente (main.py)...", expanded=True) as proceso:
        resultado = subprocess.run(
            [sys.executable, "main.py"],
            cwd=RAIZ,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=entorno,
        )
        if resultado.stdout:
            st.code(resultado.stdout, language=None)
        if resultado.returncode != 0:
            proceso.update(label="La ejecucion fallo", state="error")
            st.error("Salida de error:")
            st.code(resultado.stderr[-4000:], language=None)
        else:
            proceso.update(label="Agente actualizado", state="complete")
    if resultado.returncode == 0:
        st.cache_resource.clear()
        st.cache_data.clear()
        st.rerun()


def tarjeta_resumen_tecnico() -> None:
    """Cuadro / Card de Resumen Tecnico con todas las tecnologias utilizadas."""
    st.markdown(
        r"""
        <div style="background: linear-gradient(135deg, #091224 0%, #111e38 100%); border: 1px solid #1e3a8a; border-radius: 12px; padding: 20px 24px; margin-top: 25px; margin-bottom: 25px; box-shadow: 0 4px 22px rgba(0,0,0,0.4);">
            <div style="display: flex; align-items: center; justify-content: space-between; margin-bottom: 16px; border-bottom: 1px solid #1e293b; padding-bottom: 10px;">
                <div style="display: flex; align-items: center; gap: 10px;">
                    <span style="font-size: 20px;">🛠️</span>
                    <h3 style="margin: 0; color: #38bdf8; font-size: 17px; font-weight: 700; letter-spacing: 0.5px;">RESUMEN TÉCNICO & STACK TECNOLÓGICO COMPLETO</h3>
                </div>
                <span style="background: #1e293b; color: #94a3b8; font-size: 11px; padding: 4px 10px; border-radius: 4px; border: 1px solid #334155; font-weight: 600;">Arquitectura Agente v2.0</span>
            </div>
            <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(250px, 1fr)); gap: 16px; font-size: 12.5px; color: #cbd5e1;">
                <div style="background: #0b1120; padding: 14px 16px; border-radius: 8px; border: 1px solid #1e293b;">
                    <div style="color: #f87171; font-weight: 700; font-size: 13.5px; margin-bottom: 8px; display: flex; align-items: center; gap: 6px;">
                        <span>🧠</span> Machine Learning & Modelado
                    </div>
                    <ul style="margin: 0; padding-left: 18px; line-height: 1.6;">
                        <li><b>Scikit-Learn:</b> Random Forest Regressor (300 estimadores) para conteo y magnitud máxima.</li>
                        <li><b>KMeans:</b> Clustering espacial adaptativo para zonificación epicentral.</li>
                        <li><b>Control de Censura:</b> Filtro de censura a la derecha (secuencias abiertas) y censura a la izquierda ($M_c \ge 4.0$).</li>
                        <li><b>Validación Dual:</b> Split 80/20 Cronológico (Holdout) + Walk-Forward Progresivo (3 cortes).</li>
                    </ul>
                </div>
                <div style="background: #0b1120; padding: 14px 16px; border-radius: 8px; border: 1px solid #1e293b;">
                    <div style="color: #fbbf24; font-weight: 700; font-size: 13.5px; margin-bottom: 8px; display: flex; align-items: center; gap: 6px;">
                        <span>📐</span> Geofísica & Sismología Empírica
                    </div>
                    <ul style="margin: 0; padding-left: 18px; line-height: 1.6;">
                        <li><b>Declustering Gardner-Knopoff:</b> Separación de réplicas acelerada en $O(N \log N)$.</li>
                        <li><b>Gutenberg-Richter:</b> $\log_{10}(N) = a - bM$ ajustado por mínimos cuadrados.</li>
                        <li><b>Proceso de Poisson:</b> Probabilidades a 7, 30 y 90 días.</li>
                        <li><b>Leyes de Omori y Bath:</b> Decaimiento temporal ($p \approx 0.88$) y $\Delta M \approx 1.2$.</li>
                    </ul>
                </div>
                <div style="background: #0b1120; padding: 14px 16px; border-radius: 8px; border: 1px solid #1e293b;">
                    <div style="color: #38bdf8; font-weight: 700; font-size: 13.5px; margin-bottom: 8px; display: flex; align-items: center; gap: 6px;">
                        <span>⚡</span> Ingesta, Caché & Aceleración
                    </div>
                    <ul style="margin: 0; padding-left: 18px; line-height: 1.6;">
                        <li><b>PyArrow (Apache Arrow):</b> Deserialización columnar en Parquet (~180x más rápida).</li>
                        <li><b>SciPy:</b> <code>cKDTree</code> (búsqueda espacial en 200 km) y <code>curve_fit</code> (ajuste Omori).</li>
                        <li><b>NumPy & Pandas:</b> Vectorización de Haversine y cálculo de series cronológicas.</li>
                        <li><b>Joblib:</b> Serialización y persistencia atómica del cerebro (<code>cerebro.joblib</code>).</li>
                    </ul>
                </div>
                <div style="background: #0b1120; padding: 14px 16px; border-radius: 8px; border: 1px solid #1e293b;">
                    <div style="color: #c084fc; font-weight: 700; font-size: 13.5px; margin-bottom: 8px; display: flex; align-items: center; gap: 6px;">
                        <span>🌐</span> Visualización & Integración Web
                    </div>
                    <ul style="margin: 0; padding-left: 18px; line-height: 1.6;">
                        <li><b>Streamlit:</b> Framework interactivo para el centro de operaciones.</li>
                        <li><b>PyDeck (Deck.gl):</b> Mapas 3D/2D WebGL, Pin GPS, radar y burbujas translúcidas.</li>
                        <li><b>CENSIS - IGP API:</b> Consumo del endpoint oficial en vivo (<code>ultimosismo.igp.gob.pe</code>).</li>
                        <li><b>Matplotlib:</b> Renderizado de gráficos analíticos y curvas de recurrencia.</li>
                    </ul>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def tab_resumen(cerebro: dict | None, estado: dict) -> None:
    """Resumen en vivo: titulares del pronostico y mapa reciente."""
    if cerebro is None:
        st.info("Todavia no hay cerebro. Usa 'Consultar IGP ahora' o ejecuta main.py.")
        return

    pron = cerebro.get("pronostico") or {}
    regional = cerebro.get("pronostico_regional") or []
    historial_pronostico = mod_historial.cargar(HISTORIAL)
    corrida_anterior = (
        historial_pronostico[-2] if len(historial_pronostico) >= 2 else None
    )
    corrida_actual = historial_pronostico[-1] if historial_pronostico else None

    def delta_de(umbral, dias, zona=None):
        """Delta en puntos porcentuales respecto a la corrida anterior."""
        if corrida_anterior is None or corrida_actual is None:
            return None
        valor = mod_historial.delta_probabilidad(
            corrida_anterior, corrida_actual, umbral, dias, zona
        )
        return f"{valor * 100:+.3f} pp" if valor is not None else None

    columnas = st.columns(4)
    p5 = pron.get("probabilidades", {}).get(5.0, {}).get(30)
    p6 = pron.get("probabilidades", {}).get(6.0, {}).get(30)
    columnas[0].metric(
        "P(M>=5.0 en 30 dias, Peru)", pct_fino(p5),
        delta=delta_de(5.0, 30), delta_color="off",
        help="Probabilidad de que ocurra al menos un sismo M>=5.0 en todo el Peru.",
    )
    columnas[1].metric(
        "P(M>=6.0 en 30 dias, Peru)", pct_fino(p6),
        delta=delta_de(6.0, 30), delta_color="off",
        help="Probabilidad de que ocurra al menos un sismo M>=6.0 en todo el Peru.",
    )
    if regional:
        mejor = regional[0]
        probabilidad = mejor.get("probabilidades", {}).get(5.0, {}).get(30)
        columnas[2].metric("Region mas propensa (30 dias)", f"{mejor['zona']}")
        columnas[3].metric(
            f"P(M>=5.0 en 30 dias, {mejor['zona']})", pct_fino(probabilidad),
            delta=delta_de(5.0, 30, mejor["zona"]), delta_color="off",
            help=(
                "Probabilidad dentro de la celda de esa ciudad (Voronoi). "
                "Es menor que la nacional porque es solo una parte del territorio."
            ),
        )
    if corrida_anterior is not None:
        st.caption(
            "El cambio en 'pp' (puntos porcentuales) es respecto a la corrida "
            "anterior del agente. Es chico a proposito: es un promedio de largo plazo."
        )

    secuencias = cerebro.get("secuencias")
    etiquetado = cerebro.get("catalogo_etiquetado")

    st.subheader("Mapa Sísmico Interactivo 3D/2D (Perú)")
    controles_mapa = st.columns([2, 2, 2])
    cantidad_mapa = controles_mapa[0].slider(
        "Eventos recientes a visualizar", 30, 500, 150, 20
    )
    mag_minima_mapa = controles_mapa[1].slider(
        "Magnitud mínima en mapa", 3.0, 6.0, 3.5, 0.5
    )
    controles_mapa[2].markdown(
        "<div style='padding-top:28px;'><a href='https://ultimosismo.igp.gob.pe/' target='_blank' style='background:#1e293b; color:#38bdf8; border:1px solid #334155; padding:8px 14px; border-radius:6px; text-decoration:none; font-weight:600; font-size:13px;'>🌐 Ver en Portal CENSIS-IGP ↗</a></div>",
        unsafe_allow_html=True,
    )

    col_toggles = st.columns(2)
    mostrar_gps = col_toggles[0].checkbox("📍 Destacar Último Sismo con Pin GPS y Burbuja Roja", value=True)
    mostrar_pred = col_toggles[1].checkbox("🔮 Mostrar Burbujas Translúcidas de Predicción y Vigilancia", value=True)

    if etiquetado is not None and not etiquetado.empty:
        mapa_interactivo_pydeck(
            etiquetado,
            cerebro=cerebro,
            cantidad=cantidad_mapa,
            mag_minima=mag_minima_mapa,
            mostrar_gps=mostrar_gps,
            mostrar_predicciones=mostrar_pred,
        )

    if secuencias is not None and etiquetado is not None and not secuencias.empty:
        activas = secuencias.copy()
        activas["ultima_replica"] = activas["datetime_utc"] + pd.to_timedelta(
            activas["duracion_dias"], unit="D"
        )
        limite = etiquetado["datetime_utc"].max() - pd.Timedelta(days=30)
        activas = activas[activas["ultima_replica"] >= limite]
        if not activas.empty:
            principal = activas.sort_values("n_replicas", ascending=False).iloc[0]
            st.write(
                "Secuencia mas activa en los ultimos 30 dias: "
                f"**M{principal['magnitud']:.1f} "
                f"{nombre_zona(principal['latitud'], principal['longitud'])}** "
                f"({int(principal['n_replicas'])} replicas)"
            )

    ruta_mapa = os.path.join(GRAFICOS, "mapa_vivo.png")
    ruta_gr = os.path.join(GRAFICOS, "07_gutenberg_richter.png")
    izquierda, derecha = st.columns(2)
    if os.path.exists(ruta_mapa):
        izquierda.image(ruta_mapa, caption="Mapa clasificado estatico (90 dias)")
    else:
        izquierda.info("Sin mapa en vivo. Actualiza los datos para generarlo.")
    if os.path.exists(ruta_gr):
        derecha.image(ruta_gr, caption="Ley de Gutenberg-Richter (sismos principales)")
    st.caption(
        f"Cobertura del ajuste: {pron.get('n_eventos_ventana', '-')} principales "
        f"desde {fecha_peru(pron.get('fecha_inicio'), '%d/%m/%Y')} "
        f"(b = {pron.get('b', float('nan')):.2f})."
    )
    metodo = os.path.join(GRAFICOS, "08_probabilidades.png")
    if os.path.exists(metodo):
        st.image(metodo, caption="Probabilidad de al menos un sismo segun ventana de tiempo")

    tarjeta_resumen_tecnico()


def tab_pronostico(cerebro: dict | None) -> None:
    """Pronostico nacional y regional con sus tablas de probabilidad."""
    if cerebro is None:
        st.info("Todavia no hay cerebro entrenado.")
        return
    pron = cerebro.get("pronostico") or {}
    regional = cerebro.get("pronostico_regional") or []

    st.subheader("Todo el Peru")
    if pron:
        st.dataframe(tabla_nacional(pron), hide_index=True)
        st.caption(
            "Cuantos sismos de cada tamano ocurren por ano en el Peru (ley de "
            "Gutenberg-Richter), calculado con datos desde "
            f"{fecha_peru(pron.get('fecha_inicio'), '%d/%m/%Y')}. "
            f"Pendiente b = {pron.get('b', float('nan')):.2f} (valor tipico de Peru)."
        )
    else:
        st.info("Sin pronostico nacional.")

    st.subheader("Por regiones (particion de Voronoi: ciudad mas cercana)")
    if regional:
        st.dataframe(tabla_regional(regional), hide_index=True)
        st.caption(
            "Cada region es una ciudad: el sismo se asigna a la ciudad mas cercana. "
            "'sin registro' = no hay datos suficientes para estimar cada cuanto hay un megasismo. "
            "La probabilidad no aumenta con el tiempo transcurrido: es un promedio."
        )
    else:
        st.info("Sin pronostico regional.")

    izquierda, derecha = st.columns(2)
    ruta_regional = os.path.join(GRAFICOS, "09_probabilidades_regionales.png")
    if os.path.exists(ruta_regional):
        izquierda.image(ruta_regional, caption="Probabilidades regionales a 30 dias")
    ruta_gr = os.path.join(GRAFICOS, "07_gutenberg_richter.png")
    if os.path.exists(ruta_gr):
        derecha.image(ruta_gr, caption="Ajuste Gutenberg-Richter nacional")


def tab_secuencias(cerebro: dict | None) -> None:
    """Secuencias principales y eventos recientes clasificados."""
    if cerebro is None or "secuencias" not in cerebro:
        st.info("Todavia no hay secuencias calculadas.")
        return
    secuencias = cerebro["secuencias"]
    etiquetado = cerebro["catalogo_etiquetado"]

    st.subheader("Secuencias principales")
    with st.expander("Como leer esta tabla", expanded=False):
        st.markdown(
            "- Cada fila es un **sismo principal** y resume su secuencia de replicas.\n"
            "- **Replicas detectadas**: cuantos sismos menores ocurrieron despues, "
            "cerca del principal.\n"
            "- **Mayor replica (M)**: la replica mas fuerte de esa secuencia.\n"
            "- **Delta Bath**: cuanto mas chica es la mayor replica respecto al "
            "principal (suele ser ~1.2 magnitudes menos).\n"
            "- La tabla muestra primero las secuencias con **mas replicas**; "
            "haz clic en un encabezado para reordenar."
        )
    controles = st.columns(2)
    minimo = controles[0].slider(
        "Mostrar secuencias con al menos N replicas", 0, 50, 5, 1
    )
    cantidad = controles[1].slider("Cuantas filas mostrar", 10, 200, 40, 10)
    st.dataframe(tabla_secuencias(secuencias, minimo, cantidad), hide_index=True)
    st.caption(
        "Orden por defecto: de mas a menos replicas. Delta Bath = magnitud del "
        "principal menos la mayor replica; Duracion = dias entre el principal y su "
        "ultima replica."
    )

    st.subheader("Eventos recientes clasificados")
    st.dataframe(tabla_eventos_recientes(etiquetado), hide_index=True)

    ruta_csv = os.path.join(SALIDA, "catalogo_etiquetado.csv")
    if os.path.exists(ruta_csv):
        with open(ruta_csv, "rb") as archivo:
            st.download_button(
                "Descargar catalogo etiquetado (CSV)",
                archivo.read(),
                file_name="catalogo_etiquetado.csv",
                mime="text/csv",
            )


def tab_modelo(cerebro: dict | None) -> None:
    """Desempeno del modelo ML y leyes empiricas."""
    if cerebro is None:
        st.info("Todavia no hay modelo entrenado.")
        return
    metricas = cerebro.get("metricas", {})
    conteo = metricas.get("conteo", {})
    magnitud = metricas.get("magnitud", {})

    holdout = metricas.get("holdout_80_20")
    if holdout:
        st.subheader("Estándar 80% Train / 20% Test Cronológico (Holdout)")
        st.caption(
            f"Evaluación estricta fuera de muestra temporal: Entrenamiento con el primer 80% de secuencias en el tiempo "
            f"(1960 a {holdout.get('fecha_corte', '')[:4]}), prueba con el último 20% ({holdout.get('fecha_corte', '')[:4]}-2026). "
            f"Sin fuga de datos (*data leakage*)."
        )
        h_c = holdout.get("conteo", {})
        h_m = holdout.get("magnitud", {})
        cols_h = st.columns(4)
        cols_h[0].metric(
            "Conteo MAE (80/20)",
            f"{h_c.get('mae', float('nan')):.2f} rep.",
            help=f"Baseline MAE: {h_c.get('baseline_mae', float('nan')):.2f}",
        )
        cols_h[1].metric(
            "Conteo R2 (80/20)",
            f"{h_c.get('r2', float('nan')):.3f}",
            help="R2 en el 20% final de secuencias no vistas.",
        )
        cols_h[2].metric(
            "Magnitud MAE (80/20)",
            f"{h_m.get('mae', float('nan')):.2f} mag.",
            help=f"Baseline MAE: {h_m.get('baseline_mae', float('nan')):.2f}",
        )
        cols_h[3].metric(
            "Magnitud R2 (80/20)",
            f"{h_m.get('r2', float('nan')):.3f}",
            help="R2 en magnitud de la mayor réplica.",
        )
        st.caption(
            f"Muestras: {holdout.get('n_entrenamiento')} secuencias de entrenamiento "
            f"({holdout.get('n_entrenamiento_completas')} con ventana cerrada) | "
            f"{holdout.get('n_prueba')} secuencias en prueba (test set)."
        )
        st.divider()

    censura = metricas.get("censura")
    if censura:
        with st.expander("🛡️ Control de Censura y Completitud Sísmica", expanded=False):
            st.markdown(
                fr"""
                - **Total de secuencias principales en catálogo:** `{censura.get('total_secuencias', '-')}`
                - **Secuencias con ventana cerrada:** `{censura.get('completas', '-')}` *(usadas para entrenamiento fiable)*
                - **Secuencias censuradas a la derecha (en curso):** `{censura.get('censuradas_derecha', '-')}` *(excluidas para evitar subestimación)*
                
                **Criterios científicos aplicados:**
                1. **Censura a la derecha:** Cuando ocurre un sismo principal reciente, su ventana de réplicas de Gardner-Knopoff (hasta 365 días) sigue abierta. Excluir las secuencias en curso del entrenamiento previene que el modelo aprenda conteos de réplicas artificialmente bajos.
                2. **Censura a la izquierda ($M_c$):** El modelo diferencia réplicas generales ($M \ge 3.0$) de réplicas con detección histórica uniforme ($M \ge 4.0$), evitando el sesgo de la red sismológica previa a los años 2000.
                """
            )

    st.subheader("Random Forest: validación Walk-Forward progresiva (2006-2026)")
    if conteo:
        columnas = st.columns(4)
        columnas[0].metric(
            "MAE (error promedio)", f"{conteo.get('mae', float('nan')):.2f} replicas",
            help="En promedio, cuanto se equivoca la prediccion del numero de replicas.",
        )
        columnas[1].metric(
            "RMSE", f"{conteo.get('rmse', float('nan')):.2f}",
            help="Error tipico penalizando fuerte los errores grandes en secuencias enormes.",
        )
        columnas[2].metric(
            "R2", f"{conteo.get('r2', float('nan')):.3f}",
            help="1.0 seria prediccion perfecta; 0.0 es no superar al promedio. "
            "Un R2 bajo en sismos refleja incertidumbre real del fenomeno.",
        )
        columnas[3].metric("Secuencias de prueba", conteo.get("n_prueba", "-"))
        if "baseline_mae" in conteo:
            st.caption(
                f"Baseline (predecir siempre el promedio): MAE = "
                f"{conteo['baseline_mae']:.2f}, R2 = {conteo['baseline_r2']:.3f}. "
                "El modelo solo aporta valor si mejora al baseline."
            )

    st.subheader("Random Forest: magnitud de la mayor replica")
    if magnitud:
        columnas = st.columns(4)
        columnas[0].metric(
            "MAE (error promedio)", f"{magnitud.get('mae', float('nan')):.2f} grados",
            help="En promedio, cuanto se equivoca la magnitud de la mayor replica.",
        )
        columnas[1].metric("RMSE", f"{magnitud.get('rmse', float('nan')):.2f}")
        columnas[2].metric(
            "R2", f"{magnitud.get('r2', float('nan')):.3f}",
            help="1.0 seria prediccion perfecta; 0.0 es no superar al promedio.",
        )
        columnas[3].metric("Secuencias de prueba", magnitud.get("n_prueba", "-"))
        if "baseline_mae" in magnitud:
            st.caption(
                f"Baseline (predecir siempre el promedio): MAE = "
                f"{magnitud['baseline_mae']:.2f}, R2 = {magnitud['baseline_r2']:.3f}."
            )
    st.caption(
        "Validacion walk-forward honesta: en cada corte (2006, 2011, 2016) se entrena "
        "solo con el pasado y se prueba con el tramo siguiente, sin solapamiento y sin "
        "que el ajuste de zonas vea los datos de prueba. "
        "Leer R2: 1.0 = perfecto; 0.0 = no mejor que decir siempre el promedio."
    )

    izquierda, derecha = st.columns(2)
    importancia = metricas.get("importancia_conteo")
    if importancia:
        izquierda.write("Importancia de variables (conteo de replicas)")
        izquierda.bar_chart(
            pd.Series(importancia).sort_values(ascending=False), horizontal=True
        )
    ruta_importancias = os.path.join(GRAFICOS, "05_importancias.png")
    if os.path.exists(ruta_importancias):
        derecha.image(ruta_importancias, caption="Importancia de variables")

    izquierda2, derecha2 = st.columns(2)
    ruta_pred = os.path.join(GRAFICOS, "06_prediccion_vs_real.png")
    if os.path.exists(ruta_pred):
        izquierda2.image(ruta_pred, caption="Prediccion contra lo real (conteo)")
    ruta_omori = os.path.join(GRAFICOS, "03_omori.png")
    if os.path.exists(ruta_omori):
        derecha2.image(ruta_omori, caption="Ley de Omori: decaimiento temporal de replicas")
    ruta_bath = os.path.join(GRAFICOS, "04_bath.png")
    if os.path.exists(ruta_bath):
        izquierda2.image(ruta_bath, caption="Ley de Bath: delta de magnitud")
    delta_bath = cerebro.get("delta_bath_medio")
    delta_bath_texto = f"{delta_bath:.2f}" if isinstance(delta_bath, (int, float)) else "-"
    st.caption(
        f"Delta Bath medio observado: {delta_bath_texto} (magnitud del principal menos "
        "la de su mayor replica). "
        f"Secuencias con ajuste de Omori: {len(cerebro.get('ajustes_omori', []))}."
    )

    historial_metricas = mod_historial.cargar(HISTORIAL)
    if historial_metricas:
        st.subheader("Evolucion entre corridas (que cambio desde la ultima vez)")
        filas = []
        for corrida in historial_metricas[-10:]:
            conteo_corrida = corrida.get("conteo") or {}
            magnitud_corrida = corrida.get("magnitud") or {}
            filas.append(
                {
                    "Fecha": str(corrida.get("fecha", "")).replace("T", " ")[:16],
                    "Reentrenado": "si" if corrida.get("reentrenado") else "no",
                    "Eventos": corrida.get("n_eventos"),
                    "Sec. prueba": corrida.get("n_prueba"),
                    "Conteo MAE": _redondea(conteo_corrida.get("mae")),
                    "Conteo R2": _redondea(conteo_corrida.get("r2")),
                    "Magnitud MAE": _redondea(magnitud_corrida.get("mae")),
                    "Magnitud R2": _redondea(magnitud_corrida.get("r2")),
                }
            )
        st.dataframe(pd.DataFrame(filas), hide_index=True)
        anterior_corrida = (
            historial_metricas[-2] if len(historial_metricas) >= 2 else None
        )
        st.code(
            "\n".join(
                mod_historial.lineas_diff(anterior_corrida, historial_metricas[-1])
            ),
            language=None,
        )


def tab_validacion() -> None:
    """Resultado del backtest contra el pasado real."""
    texto = leer_texto(BACKTEST, mtime_de(BACKTEST))
    st.subheader("Backtest del pronostico")
    st.caption(
        "Se entrena Gutenberg-Richter solo con el pasado anterior a cada corte (2006, "
        "2011, 2016) y se compara lo predicho con lo ocurrido. Nacional: consistente si "
        "real/predicho queda entre 0.5 y 2.0. Regional: banda Poisson ~95%."
    )
    if texto:
        with st.container(height=620):
            st.code(texto, language=None)
    else:
        st.info("Sin backtest. Ejecuta: python backtest.py")
    ruta_metricas = os.path.join(SALIDA, "metricas_resumen.txt")
    texto_metricas = leer_texto(ruta_metricas, mtime_de(ruta_metricas))
    if texto_metricas:
        with st.expander("Metricas de desempeno completas (metricas_resumen.txt)"):
            st.code(texto_metricas, language=None)


def tab_simulador(cerebro: dict | None) -> None:
    """Evalua un sismo nuevo con el cerebro entrenado."""
    if cerebro is None or "modelo" not in cerebro:
        st.info("Todavia no hay modelo entrenado.")
        return
    st.subheader("Evaluar un sismo nuevo")
    st.caption(
        "Usa el mismo cerebro del agente: Random Forest + ley de Gardner-Knopoff "
        "para estimar replicas esperadas, magnitud de la mayor replica y ventana "
        "de vigilancia."
    )
    with st.form("simulador"):
        fila1 = st.columns(3)
        magnitud = fila1[0].number_input("Magnitud", 3.0, 9.0, 6.0, 0.1)
        profundidad = fila1[1].number_input("Profundidad (km)", 0.0, 300.0, 30.0, 5.0)
        fecha = fila1[2].date_input("Fecha", value=dt.date.today())
        fila2 = st.columns(3)
        hora = fila2[0].time_input("Hora (UTC)", value=dt.time(12, 0))
        latitud = fila2[1].number_input("Latitud", -20.0, 0.0, -12.0, 0.1)
        longitud = fila2[2].number_input("Longitud", -82.0, -68.0, -77.5, 0.1)
        enviar = st.form_submit_button("Evaluar", type="primary")

    if not enviar:
        return
    evento = {
        "datetime_utc": pd.Timestamp(dt.datetime.combine(fecha, hora)),
        "magnitud": float(magnitud),
        "latitud": float(latitud),
        "longitud": float(longitud),
        "profundidad_km": float(profundidad),
    }
    try:
        diagnostico = cerebro["modelo"].predecir(evento)
    except Exception as error:
        st.error(f"No se pudo evaluar el sismo: {error}")
        return

    nivel = nivel_riesgo(evento["magnitud"], diagnostico["n_replicas_esperadas"])
    mensaje = (
        f"Sismo M{magnitud:.1f} en {nombre_zona(latitud, longitud)}: "
        f"nivel de riesgo {nivel}."
    )
    if nivel == "ALTO":
        st.error(mensaje)
    elif nivel == "MEDIO":
        st.warning(mensaje)
    else:
        st.success(mensaje)

    columnas = st.columns(4)
    columnas[0].metric(
        "Replicas esperadas", f"{diagnostico['n_replicas_esperadas']:.1f}"
    )
    maximo = diagnostico.get("magnitud_max_esperada")
    columnas[1].metric(
        "Magnitud max esperada", "-" if maximo is None else f"{maximo:.1f}"
    )
    columnas[2].metric(
        "Prob. de al menos una replica",
        pct(diagnostico.get("prob_al_menos_una_replica")),
    )
    columnas[3].metric(
        "Ventana de vigilancia",
        f"{diagnostico['ventana_vigilancia_dias']:.0f} dias / "
        f"{diagnostico['radio_vigilancia_km']:.0f} km",
    )

    st.write("### Área de Vigilancia Estimada (Gardner-Knopoff)")
    df_sim = pd.DataFrame(
        [
            {
                "latitud": float(latitud),
                "longitud": float(longitud),
                "magnitud": float(magnitud),
                "radio_m": float(diagnostico["radio_vigilancia_km"]) * 1000.0,
                "zona": nombre_zona(latitud, longitud),
            }
        ]
    )
    capa_epicentro = pdk.Layer(
        "ScatterplotLayer",
        data=df_sim,
        get_position=["longitud", "latitud"],
        get_color=[255, 68, 68, 255],
        get_radius=15000,
        pickable=True,
    )
    capa_radio = pdk.Layer(
        "ScatterplotLayer",
        data=df_sim,
        get_position=["longitud", "latitud"],
        get_color=[255, 170, 0, 40],
        get_radius="radio_m",
        stroked=True,
        get_line_color=[255, 170, 0, 220],
        line_width_min_pixels=2,
    )
    vista_sim = pdk.ViewState(latitude=float(latitud), longitude=float(longitud), zoom=6.5)
    st.pydeck_chart(
        pdk.Deck(
            layers=[capa_radio, capa_epicentro],
            initial_view_state=vista_sim,
            map_style="dark",
            tooltip={
                "html": "<b>Epicentro:</b> {zona} (M {magnitud})<br/><b>Radio:</b> {radio_m} m"
            },
        ),
        use_container_width=True,
    )

    st.caption(
        "Regla de decision: ALTO si M>=6.5 o 20 replicas esperadas; "
        "MEDIO si M>=5.5 o 5 replicas esperadas; BAJO en el resto. "
        "Las replicas decaen segun la ley de Omori; la mayor replica suele "
        "quedar cerca de 1.2 magnitudes por debajo del principal (ley de Bath)."
    )


def tab_galeria() -> None:
    """Galeria completa de graficos generados por el agente."""
    if not os.path.isdir(GRAFICOS):
        st.info("Todavia no hay graficos generados.")
        return
    archivos = sorted(
        nombre for nombre in os.listdir(GRAFICOS) if nombre.lower().endswith(".png")
    )
    if not archivos:
        st.info("Todavia no hay graficos generados.")
        return
    columnas = st.columns(2)
    for indice, nombre in enumerate(archivos):
        ruta = os.path.join(GRAFICOS, nombre)
        columnas[indice % 2].image(ruta, caption=nombre)


def main() -> None:
    """Estructura del panel: cabecera, barra lateral y pestanas."""
    st.set_page_config(
        page_title="Agente Sísmico del Perú - CENSIS / IGP",
        page_icon="🌋",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    st.markdown(
        """
        <style>
        .stApp {
            background-color: #0b0f17;
            color: #f1f5f9;
        }
        div[data-testid="stMetric"] {
            background: linear-gradient(180deg, #111827 0%, #0f172a 100%);
            border: 1px solid #1e293b;
            border-radius: 8px;
            padding: 12px 16px;
            box-shadow: 0 4px 12px rgba(0,0,0,0.25);
        }
        div[data-testid="stMetricLabel"] {
            color: #94a3b8 !important;
            font-size: 13px !important;
            font-weight: 500 !important;
            white-space: normal !important;
            overflow: visible !important;
            text-overflow: unset !important;
        }
        div[data-testid="stMetricLabel"] > div,
        div[data-testid="stMetricLabel"] p {
            white-space: normal !important;
            overflow: visible !important;
            text-overflow: unset !important;
        }
        div[data-testid="stMetricValue"] {
            color: #f8fafc !important;
            font-weight: 700 !important;
            font-size: 1.3rem !important;
            white-space: normal !important;
            overflow: visible !important;
            text-overflow: unset !important;
        }
        div[data-testid="stMetricValue"] > div {
            font-size: 1.3rem !important;
            white-space: normal !important;
            overflow: visible !important;
            text-overflow: unset !important;
            word-break: break-word !important;
            line-height: 1.25 !important;
        }
        .stTabs [data-baseweb="tab-list"] {
            gap: 8px;
            background-color: #0f172a;
            padding: 8px;
            border-radius: 8px;
            border: 1px solid #1e293b;
        }
        .stTabs [data-baseweb="tab"] {
            border-radius: 6px;
            padding: 8px 16px;
            color: #94a3b8;
        }
        .stTabs [aria-selected="true"] {
            background-color: #1e293b !important;
            color: #38bdf8 !important;
            font-weight: 600 !important;
            box-shadow: 0 2px 8px rgba(0,0,0,0.3);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    cerebro = cargar_cerebro(CEREBRO, mtime_de(CEREBRO))
    estado = cabecera()
    barra_lateral(cerebro)

    pestanas = st.tabs(
        [
            "Resumen",
            "Pronostico",
            "Secuencias",
            "Modelo ML",
            "Validacion",
            "Simulador",
            "Galeria",
        ]
    )
    with pestanas[0]:
        tab_resumen(cerebro, estado)
    with pestanas[1]:
        tab_pronostico(cerebro)
    with pestanas[2]:
        tab_secuencias(cerebro)
    with pestanas[3]:
        tab_modelo(cerebro)
    with pestanas[4]:
        tab_validacion()
    with pestanas[5]:
        tab_simulador(cerebro)
    with pestanas[6]:
        tab_galeria()


if __name__ == "__main__":
    main()
