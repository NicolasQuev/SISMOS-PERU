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
import pandas as pd
import streamlit as st

RAIZ = os.path.dirname(os.path.abspath(__file__))
if RAIZ not in sys.path:
    sys.path.insert(0, RAIZ)

from agente_sismico.accion import a_hora_peru
from agente_sismico.razonamiento import distancia_haversine, nivel_riesgo
from agente_sismico.zonas import nombre_zona

SALIDA = os.path.join(RAIZ, "salida")
GRAFICOS = os.path.join(SALIDA, "graficos")
CEREBRO = os.path.join(SALIDA, "modelos", "cerebro.joblib")
ESTADO_VIVO = os.path.join(SALIDA, "estado_vivo.json")
REPORTE_VIVO = os.path.join(SALIDA, "reporte_en_vivo.txt")
BACKTEST = os.path.join(SALIDA, "backtest_pronostico.txt")

VENTANAS = (7, 30, 90)


def pct(valor: float | None) -> str:
    """Formatea una probabilidad 0-1 como porcentaje legible."""
    if valor is None:
        return "-"
    return f"{valor * 100:.0f}%"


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


def cabecera() -> dict:
    """Dibuja la cabecera y devuelve el estado en vivo."""
    estado = leer_estado_vivo()
    st.title("Agente Sismico del Peru")
    st.caption(
        "Monitoreo de sismicidad y pronostico de replicas - Fuente: IGP/CENSIS - "
        "pronostico probabilistico de largo plazo, no predice fechas exactas."
    )
    ultima = estado.get("actualizado")
    ultima_corta = "sin datos"
    if ultima:
        ultima_corta = str(ultima)[:16].replace("T", " ")
    ultimo_evento = estado.get("ultimo_procesado")
    ultimo_evento_corto = "-"
    if ultimo_evento:
        try:
            ultimo_evento_corto = fecha_peru(ultimo_evento, "%d/%m/%Y %H:%M")
        except (ValueError, TypeError):
            ultimo_evento_corto = str(ultimo_evento)
    columnas = st.columns(3)
    columnas[0].metric(
        "Ultima consulta",
        ultima_corta,
        help="Ultima corrida del ciclo en vivo (hora local del equipo).",
    )
    columnas[1].metric(
        "Alertas / avisos de replica",
        f"{estado.get('total_alertas', 0)} / {estado.get('total_avisos_replicas', 0)}",
        help=(
            "Acumulado historico: alertas de sismo principal y replicas avisadas "
            "como parte de una secuencia."
        ),
    )
    columnas[2].metric(
        "Ultimo evento evaluado (hora Peru)",
        ultimo_evento_corto,
        help="Sismo mas reciente que el agente percibio y clasifico.",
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
        with st.expander("Como funciona el agente"):
            st.markdown(
                "Ciclo del agente: **percibir** (catalogos IGP/CENSIS) -> "
                "**memoria** (estado persistente) -> **razonar** (declustering "
                "Gardner-Knopoff, Omori, Bath y Random Forest) -> **actuar** "
                "(alertas y reportes) -> **retroalimentar** (metricas de desempeno)."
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


def tab_resumen(cerebro: dict | None, estado: dict) -> None:
    """Resumen en vivo: titulares del pronostico y mapa reciente."""
    if cerebro is None:
        st.info("Todavia no hay cerebro. Usa 'Consultar IGP ahora' o ejecuta main.py.")
        return

    pron = cerebro.get("pronostico") or {}
    regional = cerebro.get("pronostico_regional") or []
    columnas = st.columns(4)
    p5 = pron.get("probabilidades", {}).get(5.0, {}).get(30)
    p6 = pron.get("probabilidades", {}).get(6.0, {}).get(30)
    columnas[0].metric(
        "P(M>=5.0 en 30 dias, Peru)", pct(p5),
        help="Probabilidad de que ocurra al menos un sismo M>=5.0 en todo el Peru.",
    )
    columnas[1].metric(
        "P(M>=6.0 en 30 dias, Peru)", pct(p6),
        help="Probabilidad de que ocurra al menos un sismo M>=6.0 en todo el Peru.",
    )
    if regional:
        mejor = regional[0]
        probabilidad = mejor.get("probabilidades", {}).get(5.0, {}).get(30)
        columnas[2].metric("Region mas propensa (30 dias)", f"{mejor['zona']}")
        columnas[3].metric(
            f"P(M>=5.0 en 30 dias, {mejor['zona']})", pct(probabilidad),
            help=(
                "Probabilidad dentro de la celda de esa ciudad (Voronoi). "
                "Es menor que la nacional porque es solo una parte del territorio."
            ),
        )

    secuencias = cerebro.get("secuencias")
    etiquetado = cerebro.get("catalogo_etiquetado")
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
        izquierda.image(ruta_mapa, caption="Ultimos 90 dias clasificados por el agente")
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

    st.subheader("Random Forest: numero de replicas")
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
        page_title="Agente Sismico del Peru",
        layout="wide",
        initial_sidebar_state="expanded",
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
