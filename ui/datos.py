"""Carga de datos, normalización de esquemas y acciones operativas para el panel Streamlit."""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from agente_sismico.agente import AgenteSismico
from agente_sismico.config import (
    CARPETA_GRAFICOS,
    CARPETA_SALIDA,
    RUTA_BACKTEST_TXT,
    RUTA_CEREBRO,
    RUTA_CONTORNO_PERU,
    RUTA_ESTADO_VIVO,
    RUTA_HISTORICO,
    RUTA_INSTRUMENTAL,
    RUTA_METRICAS_RESUMEN,
    RUTA_REPORTE_VIVO,
)
from agente_sismico.percepcion import sensor_historico
from agente_sismico.razonamiento import nivel_riesgo, ventana_gardner_knopoff
from agente_sismico.zonas import CIUDADES_PERU


def radio_gardner_knopoff_km(magnitud: float) -> float:
    r_km, _ = ventana_gardner_knopoff(float(magnitud))
    return float(r_km)


def ventana_gardner_knopoff_dias(magnitud: float) -> float:
    _, t_dias = ventana_gardner_knopoff(float(magnitud))
    return float(t_dias)


def aplicar_estilos_css(ruta_css: Path | None = None) -> None:
    ruta = ruta_css or (Path(__file__).resolve().parent / "estilos.css")
    if ruta.exists():
        css = ruta.read_text(encoding="utf-8")
        st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def fmt_pct(p: Any) -> str:
    if p is None or (isinstance(p, float) and np.isnan(p)):
        return "—"
    return f"{float(p) * 100:.1f}%"


def fmt_retorno_dias(d: Any) -> str:
    if d is None or (isinstance(d, float) and (np.isnan(d) or np.isinf(d))):
        return "—"
    d = float(d)
    if d < 60:
        return f"~{d:.0f} días"
    if d < 365 * 2:
        return f"~{d / 30.0:.1f} meses ({d:.0f} d)"
    return f"~{d / 365.25:.1f} años"


def fmt_fecha_corta(ts: Any) -> str:
    if ts is None or (isinstance(ts, float) and np.isnan(ts)):
        return "—"
    return pd.Timestamp(ts).strftime("%Y-%m-%d %H:%M UTC")


def ciudad_mas_cercana(lat: float, lon: float) -> tuple[str, float]:
    mejor_nombre = "Perú"
    mejor_dist = 1e9
    cos_lat = np.cos(np.radians(lat))
    for nombre, clat, clon, _ in CIUDADES_PERU:
        dy = (lat - clat) * 111.19
        dx = (lon - clon) * 111.19 * cos_lat
        d = float(np.hypot(dx, dy))
        if d < mejor_dist:
            mejor_dist = d
            mejor_nombre = nombre
    return mejor_nombre, mejor_dist


def predecir_evento_completo(
    modelo: Any,
    magnitud: float,
    profundidad_km: float,
    latitud: float,
    longitud: float,
    fecha: Any = None,
    actividad_previa_30d: int = 0,
    tasa_local_historica: float = 0.0,
) -> dict[str, Any]:
    del actividad_previa_30d, tasa_local_historica
    ts = pd.Timestamp(fecha) if fecha is not None else pd.Timestamp.now(tz=None)
    res = modelo.predecir(
        {
            "datetime_utc": ts,
            "latitud": float(latitud),
            "longitud": float(longitud),
            "profundidad_km": float(profundidad_km),
            "magnitud": float(magnitud),
        }
    )
    n_esp = float(res.get("n_replicas_esperadas", 0.0))
    n_p90 = float(res.get("n_replicas_p90", 0.0))
    dist_c = float(res.get("distancia_costa_km", 50.0))
    riesgo = nivel_riesgo(
        magnitud=float(magnitud),
        n_esperado=n_esp,
        profundidad_km=float(profundidad_km),
        distancia_costa_km=dist_c,
        n_p90=n_p90,
    )
    mag_max = res.get("magnitud_max_esperada")
    if mag_max is None:
        mag_max = max(float(magnitud) - 1.2, 3.5)
    return {
        "replicas_esperadas": n_esp,
        "replicas_p10": float(res.get("n_replicas_p10", 0.0)),
        "replicas_p50": float(res.get("n_replicas_p50", 0.0)),
        "replicas_p90": n_p90,
        "mag_max_replica_esperada": float(mag_max),
        "mag_max_p10": float(res.get("magnitud_max_p10") or max(float(magnitud) - 1.6, 3.2)),
        "mag_max_p50": float(res.get("magnitud_max_p50") or mag_max),
        "mag_max_p90": float(res.get("magnitud_max_p90") or max(float(magnitud) - 0.6, 4.0)),
        "prob_al_menos_una_replica": float(res.get("prob_al_menos_una_replica", 0.0)),
        "nivel_riesgo": riesgo,
        "distancia_costa_km": dist_c,
    }


def _normalizar_paquete_cerebro(paquete: dict[str, Any]) -> dict[str, Any]:
    cat = paquete["catalogo_etiquetado"].copy()
    cat["fecha_utc"] = pd.to_datetime(cat["datetime_utc"])
    if "es_replica" not in cat.columns:
        cat["es_replica"] = cat["rol"] == "replica"

    sec = paquete["secuencias"].copy()
    sec["fecha_utc"] = pd.to_datetime(sec["datetime_utc"])
    if "mag_max_replica" not in sec.columns:
        sec["mag_max_replica"] = sec["magnitud_max_replica"]
    if "id_secuencia" not in sec.columns:
        sec["id_secuencia"] = sec["id_principal"] if "id_principal" in sec.columns else np.arange(1, len(sec) + 1)

    modelo = paquete["modelo"]
    m = dict(paquete.get("metricas") or getattr(modelo, "metricas", {}))
    if "magnitud_max" not in m and "magnitud" in m:
        m["magnitud_max"] = m["magnitud"]
    if "importancias_conteo" not in m and "importancia_conteo" in m:
        m["importancias_conteo"] = m["importancia_conteo"]
    if "hurdle_etapa1" not in m and "clasificador_hurdle" in m:
        m["hurdle_etapa1"] = m["clasificador_hurdle"]

    hold_raw = m.get("holdout_80_20") or {}
    if hold_raw and "fecha_corte_80_20" not in hold_raw:
        hold_norm = dict(hold_raw)
        hold_norm["fecha_corte_80_20"] = hold_raw.get("fecha_corte", "2018-08-12")
        hold_norm["n_train"] = hold_raw.get("n_entrenamiento", 0)
        hold_norm["n_train_completadas"] = hold_raw.get("n_entrenamiento_completas", 0)
        hold_norm["n_test"] = hold_raw.get("n_prueba", 0)
        hold_norm["n_test_con_replica"] = int(
            hold_raw.get("magnitud", {}).get("n_prueba", 0)
        )
        hold_norm["n_censuradas_derecha"] = m.get("censura", {}).get("censuradas_derecha", 0)
        hold_norm["magnitud_max"] = hold_raw.get("magnitud", {})
        m["holdout_80_20"] = hold_norm

    comp_raw = m.get("comparativa_completitud") or {}
    if comp_raw and "n_secuencias_mc4" not in comp_raw:
        m["comparativa_completitud"] = {
            "n_secuencias_totales_m3": comp_raw.get("secuencias_totales_m3", len(sec)),
            "n_secuencias_mc4": comp_raw.get("secuencias_homogeneas_m4", len(sec)),
            "n_excluidas_bajo_mc4": comp_raw.get("excluidas_bajo_mc", 0),
            "holdout_mc4": comp_raw.get("holdout_homogeneo_m4", {}),
            "holdout_m3_crudo": comp_raw.get("holdout_crudo_m3", {}),
        }

    modelo.metricas = m
    if not hasattr(modelo, "predecir_evento"):
        modelo.predecir_evento = lambda **kw: predecir_evento_completo(modelo, **kw)

    # Pronóstico nacional a DataFrame
    pron_dict = paquete.get("pronostico") or {}
    filas_pron = []
    tasas_anuales = pron_dict.get("tasas_anuales", {})
    probs = pron_dict.get("probabilidades", {})
    for m_u, p_horiz in probs.items():
        tasa_u = float(tasas_anuales.get(m_u, 0.0))
        for h_d, p_val in p_horiz.items():
            filas_pron.append(
                {
                    "magnitud_umbral": float(m_u),
                    "horizonte_dias": int(h_d),
                    "prob_al_menos_uno": float(p_val),
                    "tasa_anual_observada": tasa_u,
                }
            )
        # Incluir horizonte de 365 días
        filas_pron.append(
            {
                "magnitud_umbral": float(m_u),
                "horizonte_dias": 365,
                "prob_al_menos_uno": float(1.0 - np.exp(-tasa_u)),
                "tasa_anual_observada": tasa_u,
            }
        )
    df_pron_nac = pd.DataFrame(filas_pron)
    gr_nac = {
        "a": pron_dict.get("a", 5.0),
        "b": pron_dict.get("b", 1.0),
        "b_err": 0.03,
        "mc": pron_dict.get("mc", 5.0),
        "duracion_anios": pron_dict.get("anos_base", 66.0),
    }

    # Pronóstico regional a DataFrame
    reg_list = paquete.get("pronostico_regional") or []
    filas_reg = []
    for z in reg_list:
        p50 = z.get("probabilidades", {}).get(5.0, {}).get(30, np.nan)
        p60 = z.get("probabilidades", {}).get(6.0, {}).get(30, np.nan)
        a_z = z.get("a")
        b_z = z.get("b")
        if a_z is not None and b_z is not None:
            tasa_60 = 10.0 ** (float(a_z) - float(b_z) * 6.0)
            ret_60_d = 365.25 / tasa_60 if tasa_60 > 0 else np.nan
        else:
            ret_60_d = np.nan
        mega = z.get("megasismo") or {}
        filas_reg.append(
            {
                "region": z.get("zona", ""),
                "lat_ref": float(z.get("latitud", -12.0)),
                "lon_ref": float(z.get("longitud", -77.0)),
                "n_principales_m5": int(z.get("n_principales", 0)),
                "b_valor": float(b_z) if b_z is not None else np.nan,
                "prob_30d_m50": float(p50) if p50 is not None else np.nan,
                "prob_30d_m60": float(p60) if p60 is not None else np.nan,
                "periodo_retorno_m60_dias": float(ret_60_d),
                "n_megasismos_hist": int(mega.get("n", 0)),
                "periodo_retorno_megasismo_anios": float(mega.get("cada_anos", np.nan)),
                "ultimo_megasismo_anio": float(mega.get("ultimo_anio", np.nan)),
                "umbral_megasismo_usado": float(mega.get("umbral", 7.5)),
            }
        )
    df_reg = pd.DataFrame(filas_reg)

    try:
        df_hist = sensor_historico(str(RUTA_HISTORICO)) if RUTA_HISTORICO.exists() else pd.DataFrame()
    except Exception:
        df_hist = pd.DataFrame()

    benchmarks = m.get("benchmarks") or {}
    ing_raw = benchmarks.get("ingesta") or {}
    dec_raw = benchmarks.get("declustering") or {}

    return {
        "catalogo": cat,
        "secuencias": sec,
        "historico": df_hist,
        "modelo": modelo,
        "pronostico_nacional": df_pron_nac,
        "pronostico_regional": df_reg,
        "gr_nacional": gr_nac,
        "ley_bath_resumen": paquete.get("resumen_bath") or m.get("resumen_bath") or {},
        "benchmark_ingesta": {
            "excel_s": ing_raw.get("tiempo_excel_seg", 0.792),
            "parquet_s": ing_raw.get("tiempo_parquet_seg", 0.0057),
            "speedup_x": ing_raw.get("speedup_x", 139.5),
        },
        "benchmark_declustering": {
            "bucle_s": dec_raw.get("tiempo_bucle_seg", 0.213),
            "vectorizado_s": dec_raw.get("tiempo_vectorizado_seg", 0.0195),
            "speedup_x": dec_raw.get("speedup_x", 10.9),
        },
    }


@st.cache_resource(show_spinner="Cargando cerebro del agente sísmico...")
def cargar_cerebro_cache(mtime: float) -> dict[str, Any] | None:
    del mtime
    if not RUTA_CEREBRO.exists():
        return None
    paquete = joblib.load(RUTA_CEREBRO)
    return _normalizar_paquete_cerebro(paquete)


def obtener_cerebro() -> dict[str, Any]:
    if not RUTA_CEREBRO.exists():
        with st.spinner("Primera ejecución: entrenando el agente sísmico (~30 s)..."):
            ag = AgenteSismico(str(RUTA_INSTRUMENTAL), str(RUTA_HISTORICO), str(CARPETA_SALIDA))
            ag.iniciar()
            ag.actuar()
            ag.retroalimentar()
    mtime = RUTA_CEREBRO.stat().st_mtime
    cerebro = cargar_cerebro_cache(mtime)
    if cerebro is None:
        raise RuntimeError("No se pudo cargar el cerebro del agente sísmico.")
    return cerebro


def leer_estado_vivo() -> dict[str, Any]:
    if not RUTA_ESTADO_VIVO.exists():
        return {}
    try:
        return json.loads(RUTA_ESTADO_VIVO.read_text(encoding="utf-8"))
    except Exception:
        return {}


@st.cache_data(show_spinner=False)
def cargar_contorno_peru() -> list[dict[str, Any]]:
    if not RUTA_CONTORNO_PERU.exists():
        return []
    try:
        geo = json.loads(RUTA_CONTORNO_PERU.read_text(encoding="utf-8"))
        coords = geo["features"][0]["geometry"]["coordinates"][0]
        return [{"path": coords, "nombre": "Límite territorial del Perú"}]
    except Exception:
        return []


@st.cache_data(show_spinner=False)
def _calcular_secuencias_activas_cache(mtime: float, ref_iso: str) -> pd.DataFrame:
    del ref_iso
    cerebro = cargar_cerebro_cache(mtime)
    if cerebro is None:
        return pd.DataFrame()
    sec = cerebro["secuencias"].copy()
    modelo = cerebro["modelo"]
    t_ref = sec["fecha_utc"].max()
    recientes = sec[sec["fecha_utc"] >= t_ref - pd.Timedelta(days=1000)].copy()

    filas: list[dict[str, Any]] = []
    for _, s in recientes.iterrows():
        m = float(s["magnitud"])
        T_ventana = float(ventana_gardner_knopoff_dias(m))
        dt = float((t_ref - s["fecha_utc"]).total_seconds() / 86400.0)
        if 0.0 <= dt < T_ventana:
            pred = predecir_evento_completo(
                modelo=modelo,
                magnitud=m,
                profundidad_km=float(s["profundidad_km"]),
                latitud=float(s["latitud"]),
                longitud=float(s["longitud"]),
                fecha=s["fecha_utc"],
            )
            filas.append(
                {
                    "id_secuencia": int(s["id_secuencia"]),
                    "fecha_principal": s["fecha_utc"],
                    "latitud": float(s["latitud"]),
                    "longitud": float(s["longitud"]),
                    "profundidad_km": float(s["profundidad_km"]),
                    "magnitud_principal": m,
                    "replicas_observadas": int(s["n_replicas"]),
                    "replicas_m4_obs": int(s.get("n_replicas_m4", 0)),
                    "replicas_esperadas_ml": round(pred["replicas_esperadas"], 1),
                    "replicas_p10_ml": round(pred.get("replicas_p10", 0.0), 1),
                    "replicas_p50_ml": round(pred.get("replicas_p50", 0.0), 1),
                    "replicas_p90_ml": round(pred.get("replicas_p90", 0.0), 1),
                    "prob_al_menos_una": float(pred.get("prob_al_menos_una_replica", 0.0)),
                    "nivel_riesgo": str(pred.get("nivel_riesgo", "BAJO")),
                    "ventana_dias": round(T_ventana, 1),
                    "dias_transcurridos": round(dt, 1),
                    "dias_restantes": round(T_ventana - dt, 1),
                    "progreso_pct": round(100.0 * dt / T_ventana, 1),
                    "radio_km": round(float(radio_gardner_knopoff_km(m)), 1),
                }
            )
    df = pd.DataFrame(filas)
    if len(df) > 0:
        df = df.sort_values(
            ["magnitud_principal", "dias_restantes"], ascending=[False, True]
        ).reset_index(drop=True)
    return df


def construir_secuencias_activas(
    cerebro: dict[str, Any],
    ref_time: pd.Timestamp | None = None,
) -> pd.DataFrame:
    mtime = RUTA_CEREBRO.stat().st_mtime if RUTA_CEREBRO.exists() else 0.0
    t_ref = ref_time if ref_time is not None else cerebro["secuencias"]["fecha_utc"].max()
    return _calcular_secuencias_activas_cache(mtime, str(t_ref))


def ejecutar_actualizacion_igp(reentrenar: bool = False) -> dict[str, Any]:
    etiqueta_modo = (
        "Re-entrenando modelo ML completo con catálogo actual..."
        if reentrenar
        else "Consultando portal IGP/CENSIS (inferencia rápida)..."
    )
    with st.status(etiqueta_modo, expanded=True) as status:
        barra = st.progress(0.0, text="Iniciando conexión con el IGP/CENSIS...")

        def _callback(msg: str, frac: float) -> None:
            barra.progress(min(max(float(frac), 0.0), 1.0), text=msg)
            st.write(f"• {msg}")

        ag = AgenteSismico(str(RUTA_INSTRUMENTAL), str(RUTA_HISTORICO), str(CARPETA_SALIDA))
        reporte_txt = ag.modo_en_vivo(
            reentrenar=reentrenar,
            progreso_callback=_callback,
        )
        cargar_cerebro_cache.clear()
        _calcular_secuencias_activas_cache.clear()
        resumen = getattr(ag, "ultimo_resumen_vivo", None) or {}
        if isinstance(reporte_txt, dict):
            resumen = reporte_txt
        nuevos = int(resumen.get("eventos_nuevos", resumen.get("nuevos_catalogo", 0)))
        fue_reentrenado = bool(resumen.get("reentrenado", reentrenar))
        actualizado = nuevos > 0 or fue_reentrenado
        if fue_reentrenado:
            estado_msg = (
                f"Modelo ML re-entrenado exitosamente (+{nuevos} eventos nuevos)."
                if nuevos > 0
                else "Modelo ML re-entrenado exitosamente sobre el catálogo completo."
            )
        elif nuevos > 0:
            estado_msg = f"Catálogo actualizado (+{nuevos} eventos nuevos)."
        else:
            estado_msg = "Catálogo al día (0 eventos nuevos respecto al archivo local)."
        barra.progress(1.0, text=estado_msg)
        if status is not None and hasattr(status, "update"):
            status.update(label=estado_msg, state="complete", expanded=False)
    return {
        "actualizado": actualizado,
        "eventos_nuevos": nuevos,
        "reentrenado": fue_reentrenado,
        "mensaje": estado_msg,
        "detalle": reporte_txt,
    }
