"""Razonamiento y decision del agente.

Fase 2 (deteccion): declustering de Gardner-Knopoff vectorizado O(N log N) con
busqueda binaria temporal y caja delimitadora espacial.

Fase 3 (prediccion):
- Leyes empiricas: Omori para el decaimiento temporal y Ley de Bath auditada por
  regimen de completitud (M>=3.0 crudo vs M>=5.0, M>=6.0 y M>=6.5 sin truncamiento).
- Modelo ML en Dos Etapas (Hurdle) libre de censura instrumental (Mc >= 4.0) y
  de ruido ciclico temporal, con variables sismotectonicas fisicas, probabilidades
  calibradas (CalibratedClassifierCV) e intervalos de incertidumbre (P10, P50, P90).
"""
from __future__ import annotations

import math
import time

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from scipy.spatial import cKDTree
from sklearn.calibration import CalibratedClassifierCV
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (
    brier_score_loss,
    mean_absolute_error,
    r2_score,
    roc_auc_score,
    root_mean_squared_error,
)

from . import config

TABLA_GARDNER_KNOPOFF = {
    2.5: (13.5, 3.0),
    3.0: (20.0, 6.0),
    3.5: (30.0, 11.5),
    4.0: (45.0, 22.0),
    4.5: (67.0, 42.0),
    5.0: (100.0, 83.0),
    5.5: (150.0, 155.0),
    6.0: (180.0, 180.0),
    6.5: (190.0, 240.0),
    7.0: (200.0, 300.0),
    7.5: (200.0, 330.0),
    8.0: (200.0, 365.0),
}

# Puntos costeros de referencia (latitud, longitud) a lo largo del margen de subduccion peruano
COSTA_REFERENCIA_PERU = np.array(
    [
        [-4.58, -81.27],   # Talara / Norte
        [-5.19, -80.63],   # Piura / Paita
        [-6.77, -79.84],   # Chiclayo / Pimentel
        [-8.11, -79.03],   # Trujillo / Salaverry
        [-9.08, -78.59],   # Chimbote
        [-11.10, -77.61],  # Huacho
        [-12.05, -77.04],  # Lima / Callao
        [-13.71, -76.20],  # Pisco
        [-15.35, -75.15],  # Marcona
        [-16.62, -72.71],  # Camana
        [-17.64, -71.34],  # Ilo
        [-18.01, -70.25],  # Tacna / Sur
    ],
    dtype=float,
)

# Variables fisicas y sismotectonicas (poda de hora_sin/cos y mes_sin/cos sin sustento fisico)
FEATURES = [
    "magnitud",
    "profundidad_km",
    "latitud",
    "longitud",
    "distancia_costa_km",
    "regimen_profundidad",
    "tasa_local_historica",
    "actividad_previa_30d",
    "zona",
]

CORTES_EVALUACION = config.CORTES_EVALUACION
MIN_ENTRENAMIENTO = 50
MIN_ENTRENAMIENTO_MAGNITUD = 20


def calcular_distancia_costa_km(
    latitudes: np.ndarray | float, longitudes: np.ndarray | float
) -> np.ndarray:
    """Calcula la distancia Haversine minima (km) al eje costero/subduccion del Peru."""
    lat_arr = np.atleast_1d(np.asarray(latitudes, dtype=float))
    lon_arr = np.atleast_1d(np.asarray(longitudes, dtype=float))
    phi1 = np.radians(lat_arr)[:, None]
    lam1 = np.radians(lon_arr)[:, None]
    phi2 = np.radians(COSTA_REFERENCIA_PERU[:, 0])[None, :]
    lam2 = np.radians(COSTA_REFERENCIA_PERU[:, 1])[None, :]
    dphi = phi2 - phi1
    dlam = lam2 - lam1
    a = (
        np.sin(dphi / 2.0) ** 2
        + np.cos(phi1) * np.cos(phi2) * np.sin(dlam / 2.0) ** 2
    )
    distancias = 2.0 * 6371.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))
    return distancias.min(axis=1)


def clasificar_regimen_profundidad(profundidad_km: np.ndarray | float) -> np.ndarray:
    """Codifica el regimen hipocentral: 0=superficial (<60km), 1=intermedio (60-300km), 2=profundo (>300km)."""
    prof = np.atleast_1d(np.asarray(profundidad_km, dtype=float))
    regimen = np.zeros(len(prof), dtype=float)
    regimen[(prof >= 60.0) & (prof <= 300.0)] = 1.0
    regimen[prof > 300.0] = 2.0
    return regimen


def _metricas_regresion(
    real: list, pred: list, base: list | None = None, log_escala: bool = False
) -> dict:
    """Metricas de una regresion a partir de las predicciones de todos los tramos."""
    real_arr = np.concatenate(real) if real else np.array([])
    pred_arr = np.concatenate(pred) if pred else np.array([])
    if len(real_arr) == 0:
        return {}
    resultado = {
        "mae": float(mean_absolute_error(real_arr, pred_arr)),
        "rmse": float(root_mean_squared_error(real_arr, pred_arr)),
        "r2": float(r2_score(real_arr, pred_arr)),
        "n_prueba": int(len(real_arr)),
    }
    if log_escala:
        resultado["mae_log"] = float(
            mean_absolute_error(
                np.log1p(np.maximum(real_arr, 0.0)),
                np.log1p(np.maximum(pred_arr, 0.0)),
            )
        )
    if base:
        base_arr = np.concatenate(base)
        resultado["baseline_mae"] = float(mean_absolute_error(real_arr, base_arr))
        resultado["baseline_r2"] = float(r2_score(real_arr, base_arr))
    return resultado


def ventana_gardner_knopoff(magnitud: float) -> tuple[float, float]:
    """Radio (km) y ventana temporal (dias) asociados a un sismo de magnitud dada."""
    magnitudes = np.array(sorted(TABLA_GARDNER_KNOPOFF), dtype=float)
    radios = np.array(
        [TABLA_GARDNER_KNOPOFF[m][0] for m in sorted(TABLA_GARDNER_KNOPOFF)]
    )
    dias = np.array(
        [TABLA_GARDNER_KNOPOFF[m][1] for m in sorted(TABLA_GARDNER_KNOPOFF)]
    )
    radio = float(np.interp(magnitud, magnitudes, radios))
    ventana = float(np.interp(magnitud, magnitudes, dias))
    return radio, ventana


def distancia_haversine(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Distancia epicentral en km entre dos puntos geograficos."""
    radio_tierra = 6371.0
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    dphi = phi2 - phi1
    dlambda = math.radians(lon2 - lon1)
    a = (
        math.sin(dphi / 2) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2
    )
    return 2 * radio_tierra * math.asin(math.sqrt(min(max(a, 0.0), 1.0)))


def declustering_gardner_knopoff(catalogo: pd.DataFrame) -> pd.DataFrame:
    """Etiqueta cada evento como 'principal' o 'replica'.

    Recorre el catalogo en orden cronologico con ventanas espacio-temporales
    segun Gardner-Knopoff. Optimizacion O(N log N) con busqueda binaria en tiempo
    y pre-filtro de caja delimitadora espacial antes del calculo Haversine.
    """
    sub = catalogo.reset_index(drop=True).copy()
    tiempos = sub["datetime_utc"].to_numpy()
    latitudes = sub["latitud"].to_numpy()
    longitudes = sub["longitud"].to_numpy()
    magnitudes = sub["magnitud"].to_numpy()
    n = len(sub)
    roles = np.array(["principal"] * n, dtype=object)
    principal_idx = np.full(n, -1)

    for i in range(n):
        if roles[i] == "replica":
            continue
        mag_i = magnitudes[i]
        radio_km, ventana_dias = ventana_gardner_knopoff(mag_i)

        tiempo_limite = tiempos[i] + np.timedelta64(int(ventana_dias * 86400), "s")
        j_max = int(np.searchsorted(tiempos, tiempo_limite, side="right"))
        if j_max <= i + 1:
            continue

        lat_i = latitudes[i]
        lon_i = longitudes[i]
        dlat_max = radio_km / 110.5
        cos_lat = math.cos(math.radians(lat_i))
        dlon_max = radio_km / (111.3 * max(abs(cos_lat), 0.1))

        for j in range(i + 1, j_max):
            if magnitudes[j] >= mag_i:
                continue
            if abs(latitudes[j] - lat_i) > dlat_max:
                continue
            if abs(longitudes[j] - lon_i) > dlon_max:
                continue
            distancia = distancia_haversine(lat_i, lon_i, latitudes[j], longitudes[j])
            if distancia <= radio_km:
                roles[j] = "replica"
                principal_idx[j] = i

    sub["rol"] = roles
    sub["principal_idx"] = principal_idx
    return sub


def _declustering_bucle_referencia(catalogo: pd.DataFrame) -> pd.DataFrame:
    """Implementacion clasica en bucle sin pre-filtro ni searchsorted (para benchmark real)."""
    sub = catalogo.reset_index(drop=True).copy()
    tiempos = sub["datetime_utc"].to_numpy()
    latitudes = sub["latitud"].to_numpy()
    longitudes = sub["longitud"].to_numpy()
    magnitudes = sub["magnitud"].to_numpy()
    n = len(sub)
    roles = np.array(["principal"] * n, dtype=object)
    principal_idx = np.full(n, -1)

    for i in range(n):
        if roles[i] == "replica":
            continue
        radio_km, ventana_dias = ventana_gardner_knopoff(magnitudes[i])
        j = i + 1
        while j < n:
            delta_dias = (tiempos[j] - tiempos[i]) / np.timedelta64(1, "D")
            if delta_dias > ventana_dias:
                break
            distancia = distancia_haversine(
                latitudes[i], longitudes[i], latitudes[j], longitudes[j]
            )
            if distancia <= radio_km and magnitudes[j] < magnitudes[i]:
                roles[j] = "replica"
                principal_idx[j] = i
            j += 1

    sub["rol"] = roles
    sub["principal_idx"] = principal_idx
    return sub


def medir_benchmark_declustering(
    catalogo: pd.DataFrame, muestra_n: int = 2500
) -> dict[str, float]:
    """Ejecuta un benchmark cronometrado real entre el declustering optimizado y el bucle clasico."""
    sub = catalogo.tail(min(len(catalogo), int(muestra_n))).reset_index(drop=True)

    t0_vec = time.perf_counter()
    _ = declustering_gardner_knopoff(sub)
    tiempo_vec = max(time.perf_counter() - t0_vec, 1e-6)

    t0_bucle = time.perf_counter()
    _ = _declustering_bucle_referencia(sub)
    tiempo_bucle = max(time.perf_counter() - t0_bucle, 1e-6)

    return {
        "n_muestra": int(len(sub)),
        "tiempo_vectorizado_s": round(float(tiempo_vec), 4),
        "tiempo_bucle_s": round(float(tiempo_bucle), 4),
        "speedup_x": round(float(tiempo_bucle / tiempo_vec), 2),
    }


def construir_secuencias(catalogo_etiquetado: pd.DataFrame) -> pd.DataFrame:
    """Resume cada secuencia: un sismo principal con el conteo y la mayor replica.

    Incluye metadatos de censura:
    - ventana_gk_dias: duracion teorica de la ventana de replicas.
    - censurada_derecha: True si la ventana de replicas aun estaba abierta al terminar el catalogo.
    - n_replicas_m4: conteo de replicas con M >= 4.0 (homogeneo ante censura instrumental historica).
    - magnitud_max_replica_m4: mayor replica considerando el umbral homogeneo M >= 4.0.
    """
    sub = catalogo_etiquetado.reset_index(drop=True)
    replicas = sub[sub["rol"] == "replica"]
    estadisticas = replicas.groupby("principal_idx").agg(
        n_replicas=("magnitud", "size"),
        magnitud_max_replica=("magnitud", "max"),
        t_ultima_replica=("datetime_utc", "max"),
    )
    replicas_m4 = replicas[replicas["magnitud"] >= config.MC_COMPLETITUD_ML]
    stats_m4 = replicas_m4.groupby("principal_idx").agg(
        n_replicas_m4=("magnitud", "size"),
        magnitud_max_replica_m4=("magnitud", "max"),
    )
    principales = sub[sub["rol"] == "principal"].copy()
    principales = principales.join(estadisticas, how="left")
    principales = principales.join(stats_m4, how="left")
    principales["principal_idx"] = principales.index
    principales["n_replicas"] = principales["n_replicas"].fillna(0).astype(int)
    principales["n_replicas_m4"] = principales["n_replicas_m4"].fillna(0).astype(int)
    principales["delta_bath"] = (
        principales["magnitud"] - principales["magnitud_max_replica"]
    )
    duracion = (
        principales["t_ultima_replica"] - principales["datetime_utc"]
    ).dt.total_seconds() / 86400.0
    principales["duracion_dias"] = duracion.fillna(0.0)

    radios_y_ventanas = [ventana_gardner_knopoff(m) for m in principales["magnitud"]]
    principales["radio_gk_km"] = [rv[0] for rv in radios_y_ventanas]
    principales["ventana_gk_dias"] = [rv[1] for rv in radios_y_ventanas]

    fecha_max_catalogo = sub["datetime_utc"].max()
    fecha_fin_ventana = principales["datetime_utc"] + pd.to_timedelta(
        principales["ventana_gk_dias"], unit="D"
    )
    principales["censurada_derecha"] = (
        fecha_fin_ventana > fecha_max_catalogo
    ).astype(bool)

    columnas = [
        "principal_idx",
        "datetime_utc",
        "latitud",
        "longitud",
        "profundidad_km",
        "magnitud",
        "n_replicas",
        "n_replicas_m4",
        "magnitud_max_replica",
        "delta_bath",
        "duracion_dias",
        "radio_gk_km",
        "ventana_gk_dias",
        "censurada_derecha",
    ]
    return principales[columnas].reset_index(drop=True)


def resumen_ley_bath(secuencias: pd.DataFrame) -> dict[str, dict[str, float | int]]:
    """Audita y resume la Ley de Bath desglosando el efecto del truncamiento instrumental (Mc).

    En el catalogo peruano (1960-2019), el umbral de completitud historico es Mc ~ 4.5.
    Condicionar a tener >= 1 replica en sismos pequenos (M 4.5-5.0) fuerza
    algebraicamente que delta_M = M_main - M_max_replica <= M_main - 4.5 (~0.38).
    Al evaluar en sismos mayores (M >= 6.0 y M >= 6.5) libres de truncamiento,
    delta_M converge al valor teorico clasico de Bath (~1.2).
    """
    con_rep = secuencias.dropna(subset=["delta_bath"]).copy()

    def _stats(df_sub: pd.DataFrame) -> dict[str, float | int]:
        if df_sub.empty:
            return {"n": 0, "media": float("nan"), "mediana": float("nan")}
        s = df_sub["delta_bath"]
        return {
            "n": int(len(s)),
            "media": round(float(s.mean()), 3),
            "mediana": round(float(s.median()), 3),
        }

    return {
        "catalogo_crudo_m3": _stats(con_rep),
        "significativos_m5": _stats(
            con_rep[con_rep["magnitud"] >= config.UMBRAL_BATH_SIGNIFICATIVO]
        ),
        "fuertes_m6": _stats(
            con_rep[con_rep["magnitud"] >= config.UMBRAL_BATH_FUERTE]
        ),
        "mayores_m65": _stats(
            con_rep[con_rep["magnitud"] >= config.UMBRAL_BATH_CLASICO]
        ),
    }


def ajustar_omori(
    tiempos_replicas: np.ndarray, tiempo_principal: pd.Timestamp
) -> dict | None:
    """Ajusta la ley de Omori n(t) = K / (t + c)^p a la tasa diaria de replicas."""
    dias = (tiempos_replicas - np.datetime64(tiempo_principal)) / np.timedelta64(1, "D")
    dias = dias[dias > 0]
    if len(dias) < 10:
        return None
    bordes = np.geomspace(0.05, 365.0, 30)
    conteos, _ = np.histogram(dias, bins=bordes)
    anchos = np.diff(bordes)
    tasas = conteos / anchos
    centros = np.sqrt(bordes[:-1] * bordes[1:])
    mascara = tasas > 0
    if mascara.sum() < 5:
        return None
    centros_validos = centros[mascara]
    tasas_validas = tasas[mascara]

    def omori_log(t, log_k, c, p):
        return log_k - p * np.log10(t + c)

    try:
        parametros, _ = curve_fit(
            omori_log,
            centros_validos,
            np.log10(tasas_validas),
            p0=[np.log10(tasas_validas.max()), 0.1, 1.0],
            bounds=([-10.0, 1e-3, 0.3], [10.0, 100.0, 3.0]),
            maxfev=20000,
        )
    except (RuntimeError, ValueError):
        return None
    log_k, c, p = parametros
    k = 10**log_k
    predichas = omori_log(centros_validos, log_k, c, p)
    observadas = np.log10(tasas_validas)
    ss_res = np.sum((observadas - predichas) ** 2)
    ss_tot = np.sum((observadas - observadas.mean()) ** 2)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan
    return {"K": float(k), "c": float(c), "p": float(p), "r2": float(r2)}


def ajustes_omori_secuencias(
    catalogo_etiquetado: pd.DataFrame,
    secuencias: pd.DataFrame,
    maximo_secuencias: int = 50,
) -> list[dict]:
    """Ajusta la ley de Omori a las secuencias mas activas del catalogo."""
    sub = catalogo_etiquetado.reset_index(drop=True)
    grupos = sub[sub["rol"] == "replica"].groupby("principal_idx").groups
    candidatas = (
        secuencias[secuencias["n_replicas"] >= 20]
        .sort_values("n_replicas", ascending=False)
        .head(maximo_secuencias)
    )
    resultados = []
    for fila in candidatas.itertuples():
        indices = grupos.get(fila.principal_idx)
        if indices is None:
            continue
        tiempos = sub.loc[indices, "datetime_utc"].to_numpy()
        ajuste = ajustar_omori(tiempos, fila.datetime_utc)
        if ajuste is None:
            continue
        ajuste.update(
            {
                "principal_idx": fila.principal_idx,
                "magnitud_principal": fila.magnitud,
                "n_replicas": int(fila.n_replicas),
                "_tiempos_replicas": tiempos,
                "_tiempo_principal": fila.datetime_utc,
            }
        )
        resultados.append(ajuste)
    return resultados


class ModeloPredictor:
    """Modelo ML en Dos Etapas (Hurdle) con intervalos cuantílicos P10/P50/P90 y completitud Mc >= 4.0.

    Etapa 1: Clasificador calibrado (CalibratedClassifierCV + RandomForestClassifier)
             que estima P(replicas >= 1 | X).
    Etapa 2: Regresores de bosque aleatorio para conteo y magnitud maxima, usando la
             distribucion empirica de los arboles para cuantificar incertidumbre (P10, P50, P90).
    """

    def __init__(
        self,
        fecha_corte: str = "2016-01-01",
        semilla: int = config.SEMILLA_ML,
        cortes=CORTES_EVALUACION,
        n_estimators: int = config.N_ARBOLES_RF,
        mc_completitud: float = config.MC_COMPLETITUD_ML,
    ):
        self.fecha_corte = pd.Timestamp(fecha_corte)
        self.cortes = tuple(cortes)
        self.semilla = semilla
        self.n_estimators = int(n_estimators)
        self.mc_completitud = float(mc_completitud)
        self.kmeans = None
        self.clf_replica = None
        self.rf_conteo = None
        self.rf_conteo_pos = None
        self.rf_magnitud = None
        self.metricas: dict = {}
        self.evaluacion: dict = {}
        self.prob_replica_por_magnitud: dict = {}
        self._tree = None
        self._coordenadas = None
        self._tiempos = None

    def _preparar_entorno_espacial(self, catalogo: pd.DataFrame) -> None:
        radio_tierra = 6371.0
        # Filtramos el entorno espacial a eventos con M >= Mc para evitar sesgo de red reciente
        cat_mc = catalogo[catalogo["magnitud"] >= self.mc_completitud]
        if len(cat_mc) < 10:
            cat_mc = catalogo
        latitudes = np.radians(cat_mc["latitud"].to_numpy())
        x = radio_tierra * np.radians(cat_mc["longitud"].to_numpy()) * np.cos(latitudes)
        y = radio_tierra * latitudes
        self._coordenadas = np.column_stack([x, y])
        self._tree = cKDTree(self._coordenadas)
        self._tiempos = cat_mc["datetime_utc"].to_numpy()

    def _calcular_actividad_y_tasa_local(
        self, eventos: pd.DataFrame
    ) -> tuple[np.ndarray, np.ndarray]:
        """Calcula actividad_previa_30d (200km) y tasa_local_historica (150km) estrictamente en t < t_evento."""
        latitudes = np.radians(eventos["latitud"].to_numpy())
        x = 6371.0 * np.radians(eventos["longitud"].to_numpy()) * np.cos(latitudes)
        y = 6371.0 * latitudes
        consultas = np.column_stack([x, y])
        vecinos_200 = self._tree.query_ball_point(consultas, r=200.0)
        vecinos_150 = self._tree.query_ball_point(consultas, r=150.0)
        tiempos_evento = eventos["datetime_utc"].to_numpy()
        actividad_30d = np.zeros(len(eventos), dtype=float)
        tasa_hist = np.zeros(len(eventos), dtype=float)

        for i in range(len(eventos)):
            t_ev = tiempos_evento[i]
            idx_200 = vecinos_200[i]
            if idx_200:
                t_vec = self._tiempos[idx_200]
                lim_inf = t_ev - np.timedelta64(30, "D")
                actividad_30d[i] = float(np.sum((t_vec >= lim_inf) & (t_vec < t_ev)))
            idx_150 = vecinos_150[i]
            if idx_150:
                t_vec_150 = self._tiempos[idx_150]
                previos = int(np.sum(t_vec_150 < t_ev))
                tasa_hist[i] = float(np.log10(1.0 + previos))
        return actividad_30d, tasa_hist

    def _caracteristicas_base(self, eventos: pd.DataFrame) -> pd.DataFrame:
        """Variables fisicas y sismotectonicas que NO dependen del ajuste de KMeans."""
        x = pd.DataFrame(index=eventos.index)
        lats = eventos["latitud"].to_numpy(dtype=float)
        lons = eventos["longitud"].to_numpy(dtype=float)
        profs = eventos["profundidad_km"].to_numpy(dtype=float)
        x["magnitud"] = eventos["magnitud"].to_numpy(dtype=float)
        x["profundidad_km"] = profs
        x["latitud"] = lats
        x["longitud"] = lons
        x["distancia_costa_km"] = calcular_distancia_costa_km(lats, lons)
        x["regimen_profundidad"] = clasificar_regimen_profundidad(profs)
        act_30d, tasa_hist = self._calcular_actividad_y_tasa_local(eventos)
        x["tasa_local_historica"] = tasa_hist
        x["actividad_previa_30d"] = act_30d
        return x

    def _ajustar_kmeans(self, eventos: pd.DataFrame) -> None:
        """Ajusta las zonas (KMeans) SOLO con los eventos de entrenamiento entregados."""
        coordenadas = eventos[["latitud", "longitud"]].to_numpy()
        n = len(coordenadas)
        if n == 0:
            raise ValueError("No hay eventos para ajustar las zonas")
        self.kmeans = KMeans(
            n_clusters=min(8, n), random_state=self.semilla, n_init=10
        )
        self.kmeans.fit(coordenadas)

    def _agregar_zona(
        self, base: pd.DataFrame, eventos: pd.DataFrame
    ) -> pd.DataFrame:
        """Completa las variables con la zona asignada por el KMeans ya ajustado."""
        if self.kmeans is None:
            raise RuntimeError("KMeans sin ajustar: llama antes a _ajustar_kmeans")
        x = base.copy()
        coordenadas = eventos[["latitud", "longitud"]].to_numpy()
        x["zona"] = self.kmeans.predict(coordenadas)
        return x[FEATURES]

    def _caracteristicas(self, eventos: pd.DataFrame) -> pd.DataFrame:
        """Variables completas de un evento para predecir, con el KMeans de produccion."""
        base = self._caracteristicas_base(eventos)
        return self._agregar_zona(base, eventos)

    def _crear_clasificador_calibrado(self, y_bin: np.ndarray):
        base_clf = RandomForestClassifier(
            n_estimators=max(100, self.n_estimators // 2),
            max_depth=10,
            min_samples_leaf=8,
            random_state=self.semilla,
            n_jobs=-1,
        )
        positivos = int(y_bin.sum())
        negativos = int(len(y_bin) - positivos)
        if positivos >= 10 and negativos >= 10:
            return CalibratedClassifierCV(base_clf, method="sigmoid", cv=3)
        return base_clf

    def entrenar(self, secuencias: pd.DataFrame, catalogo: pd.DataFrame) -> dict:
        """Evalua por walk-forward + holdout 80/20 sobre Mc>=4.0 y reentrena produccion."""
        self._preparar_entorno_espacial(catalogo)
        secuencias_todas = secuencias.reset_index(drop=True)

        # Filtrar a secuencias con magnitud >= Mc_completitud (4.0) para eliminar
        # la censura instrumental a la izquierda (eventos M 3.0-3.9 solo presentes en 2020-2026)
        mascara_mc = secuencias_todas["magnitud"] >= self.mc_completitud
        if mascara_mc.sum() >= MIN_ENTRENAMIENTO:
            sec = secuencias_todas[mascara_mc].reset_index(drop=True)
        else:
            sec = secuencias_todas.copy()

        base = self._caracteristicas_base(sec)
        fechas = sec["datetime_utc"]
        col_conteo = "n_replicas_m4" if "n_replicas_m4" in sec.columns else "n_replicas"
        n_replicas = sec[col_conteo].to_numpy(dtype=float)
        n_replicas_crudo = sec["n_replicas"].to_numpy(dtype=float)
        mag_max = sec["magnitud_max_replica"].to_numpy(dtype=float)
        con_replica = ~np.isnan(mag_max)
        tiene_replica_m4 = (n_replicas >= 1.0).astype(int)
        log_replicas = np.log1p(n_replicas)

        real_conteo, pred_conteo, base_conteo = [], [], []
        real_magnitud, pred_magnitud, base_magnitud = [], [], []
        detalle_cortes = []

        for indice, corte_texto in enumerate(self.cortes):
            corte = pd.Timestamp(corte_texto)
            fin = (
                pd.Timestamp(self.cortes[indice + 1])
                if indice + 1 < len(self.cortes)
                else None
            )
            entrenamiento = (fechas < corte).to_numpy()
            if fin is None:
                prueba = (fechas >= corte).to_numpy()
            else:
                prueba = ((fechas >= corte) & (fechas < fin)).to_numpy()
            if entrenamiento.sum() < MIN_ENTRENAMIENTO or prueba.sum() == 0:
                continue

            if "ventana_gk_dias" in sec.columns:
                censurada_corte = (
                    fechas + pd.to_timedelta(sec["ventana_gk_dias"], unit="D") > corte
                ).to_numpy()
                entrena_conteo = entrenamiento & (~censurada_corte)
                if entrena_conteo.sum() < MIN_ENTRENAMIENTO:
                    entrena_conteo = entrenamiento
            else:
                entrena_conteo = entrenamiento

            self._ajustar_kmeans(sec[entrenamiento])
            x = self._agregar_zona(base, sec).to_numpy()

            rf_conteo = RandomForestRegressor(
                n_estimators=self.n_estimators, random_state=self.semilla, n_jobs=-1
            )
            rf_conteo.fit(x[entrena_conteo], log_replicas[entrena_conteo])
            pred_conteo.append(np.expm1(rf_conteo.predict(x[prueba])))
            real_conteo.append(n_replicas[prueba])
            base_conteo.append(
                np.full(
                    int(prueba.sum()),
                    float(np.expm1(log_replicas[entrena_conteo].mean())),
                )
            )

            entrena_mag = entrenamiento & con_replica
            prueba_mag = prueba & con_replica
            if (
                entrena_mag.sum() >= MIN_ENTRENAMIENTO_MAGNITUD
                and prueba_mag.sum() > 0
            ):
                rf_magnitud = RandomForestRegressor(
                    n_estimators=self.n_estimators,
                    random_state=self.semilla,
                    n_jobs=-1,
                )
                rf_magnitud.fit(x[entrena_mag], mag_max[entrena_mag])
                pred_magnitud.append(rf_magnitud.predict(x[prueba_mag]))
                real_magnitud.append(mag_max[prueba_mag])
                base_magnitud.append(
                    np.full(int(prueba_mag.sum()), float(mag_max[entrena_mag].mean()))
                )

            detalle_cortes.append(
                {
                    "corte": corte_texto,
                    "fin": fin.isoformat() if fin is not None else None,
                    "n_entrenamiento": int(entrenamiento.sum()),
                    "n_prueba": int(prueba.sum()),
                }
            )

        self.metricas["conteo"] = _metricas_regresion(
            real_conteo, pred_conteo, base_conteo, log_escala=True
        )
        self.metricas["magnitud"] = _metricas_regresion(
            real_magnitud, pred_magnitud, base_magnitud
        )
        self.metricas["cortes"] = detalle_cortes
        if real_conteo:
            self.evaluacion["conteo"] = (
                np.concatenate(real_conteo),
                np.concatenate(pred_conteo),
            )
        if real_magnitud:
            self.evaluacion["magnitud"] = (
                np.concatenate(real_magnitud),
                np.concatenate(pred_magnitud),
            )

        # Evaluacion estandar 80% Train / 20% Test Cronologico (Holdout sin fuga temporal)
        corte_80 = fechas.quantile(0.80)
        entrena_80 = (fechas < corte_80).to_numpy()
        prueba_80 = (fechas >= corte_80).to_numpy()
        if "ventana_gk_dias" in sec.columns:
            censura_80 = (
                fechas + pd.to_timedelta(sec["ventana_gk_dias"], unit="D") > corte_80
            ).to_numpy()
            entrena_80_conteo = entrena_80 & (~censura_80)
            if entrena_80_conteo.sum() < MIN_ENTRENAMIENTO:
                entrena_80_conteo = entrena_80
        else:
            entrena_80_conteo = entrena_80

        self._ajustar_kmeans(sec[entrena_80])
        x_80 = self._agregar_zona(base, sec).to_numpy()

        # Etapa 1 en Holdout 80/20: Clasificador Calibrado P(replicas >= 1)
        clf_80 = self._crear_clasificador_calibrado(tiene_replica_m4[entrena_80_conteo])
        clf_80.fit(x_80[entrena_80_conteo], tiene_replica_m4[entrena_80_conteo])
        prob_80 = clf_80.predict_proba(x_80[prueba_80])[:, 1]
        y_bin_prueba_80 = tiene_replica_m4[prueba_80]
        brier_80 = float(brier_score_loss(y_bin_prueba_80, prob_80))
        auc_80 = (
            float(roc_auc_score(y_bin_prueba_80, prob_80))
            if len(np.unique(y_bin_prueba_80)) > 1
            else float("nan")
        )
        self.metricas["clasificador_hurdle"] = {
            "brier_score": round(brier_80, 4),
            "roc_auc": round(auc_80, 4) if not np.isnan(auc_80) else None,
            "tasa_positiva_train": round(float(tiene_replica_m4[entrena_80_conteo].mean()), 4),
            "tasa_positiva_test": round(float(y_bin_prueba_80.mean()), 4),
        }

        # Regresor directo sobre log1p(n_replicas_m4)
        rf_conteo_80 = RandomForestRegressor(
            n_estimators=self.n_estimators, random_state=self.semilla, n_jobs=-1
        )
        rf_conteo_80.fit(x_80[entrena_80_conteo], log_replicas[entrena_80_conteo])
        pred_c_80 = np.expm1(rf_conteo_80.predict(x_80[prueba_80]))
        base_c_80 = np.full(
            int(prueba_80.sum()),
            float(np.expm1(log_replicas[entrena_80_conteo].mean())),
        )
        metrica_c_80 = _metricas_regresion(
            [n_replicas[prueba_80]], [pred_c_80], [base_c_80], log_escala=True
        )

        # Regresor condicional Hurdle Etapa 2 (entrenado solo donde n_replicas_m4 >= 1)
        entrena_80_pos = entrena_80_conteo & (n_replicas >= 1.0)
        metrica_hurdle_80 = {}
        if entrena_80_pos.sum() >= MIN_ENTRENAMIENTO_MAGNITUD:
            rf_pos_80 = RandomForestRegressor(
                n_estimators=self.n_estimators, random_state=self.semilla, n_jobs=-1
            )
            rf_pos_80.fit(x_80[entrena_80_pos], log_replicas[entrena_80_pos])
            pred_cond_80 = np.expm1(rf_pos_80.predict(x_80[prueba_80]))
            pred_hurdle_80 = prob_80 * pred_cond_80
            metrica_hurdle_80 = _metricas_regresion(
                [n_replicas[prueba_80]], [pred_hurdle_80], [base_c_80], log_escala=True
            )
        self.metricas["hurdle_vs_directo"] = {
            "directo_log_rf": metrica_c_80,
            "hurdle_dos_etapas": metrica_hurdle_80,
        }

        # Comparativa explicita contra el conteo crudo M>=3.0 (con sesgo instrumental)
        log_crudo = np.log1p(n_replicas_crudo)
        rf_crudo_80 = RandomForestRegressor(
            n_estimators=self.n_estimators, random_state=self.semilla, n_jobs=-1
        )
        rf_crudo_80.fit(x_80[entrena_80_conteo], log_crudo[entrena_80_conteo])
        pred_crudo_80 = np.expm1(rf_crudo_80.predict(x_80[prueba_80]))
        base_crudo_80 = np.full(
            int(prueba_80.sum()),
            float(np.expm1(log_crudo[entrena_80_conteo].mean())),
        )
        metrica_crudo_80 = _metricas_regresion(
            [n_replicas_crudo[prueba_80]],
            [pred_crudo_80],
            [base_crudo_80],
            log_escala=True,
        )
        self.metricas["comparativa_completitud"] = {
            "mc_aplicado": self.mc_completitud,
            "secuencias_totales_m3": int(len(secuencias_todas)),
            "secuencias_homogeneas_m4": int(len(sec)),
            "excluidas_bajo_mc": int(len(secuencias_todas) - len(sec)),
            "holdout_homogeneo_m4": metrica_c_80,
            "holdout_crudo_m3": metrica_crudo_80,
        }

        entrena_m_80 = entrena_80 & con_replica
        prueba_m_80 = prueba_80 & con_replica
        metrica_m_80 = {}
        if entrena_m_80.sum() >= MIN_ENTRENAMIENTO_MAGNITUD and prueba_m_80.sum() > 0:
            rf_mag_80 = RandomForestRegressor(
                n_estimators=self.n_estimators, random_state=self.semilla, n_jobs=-1
            )
            rf_mag_80.fit(x_80[entrena_m_80], mag_max[entrena_m_80])
            pred_m_80 = rf_mag_80.predict(x_80[prueba_m_80])
            base_m_80 = np.full(
                int(prueba_m_80.sum()), float(mag_max[entrena_m_80].mean())
            )
            metrica_m_80 = _metricas_regresion(
                [mag_max[prueba_m_80]], [pred_m_80], [base_m_80]
            )

        self.metricas["holdout_80_20"] = {
            "fecha_corte": pd.Timestamp(corte_80).strftime("%Y-%m-%d"),
            "n_entrenamiento": int(entrena_80.sum()),
            "n_entrenamiento_completas": int(entrena_80_conteo.sum()),
            "n_prueba": int(prueba_80.sum()),
            "conteo": metrica_c_80,
            "magnitud": metrica_m_80,
        }

        # Modelo de produccion: reentrenado con las secuencias completas Mc>=4.0
        self._ajustar_kmeans(sec)
        x_final = self._agregar_zona(base, sec).to_numpy()

        censuradas = (
            sec["censurada_derecha"].to_numpy()
            if "censurada_derecha" in sec.columns
            else np.zeros(len(sec), dtype=bool)
        )
        entrena_prod_conteo = ~censuradas
        if entrena_prod_conteo.sum() < MIN_ENTRENAMIENTO:
            entrena_prod_conteo = np.ones(len(sec), dtype=bool)

        # Clasificador calibrado Etapa 1 de produccion
        self.clf_replica = self._crear_clasificador_calibrado(
            tiene_replica_m4[entrena_prod_conteo]
        )
        self.clf_replica.fit(
            x_final[entrena_prod_conteo], tiene_replica_m4[entrena_prod_conteo]
        )

        # Regresores Etapa 2 de produccion
        self.rf_conteo = RandomForestRegressor(
            n_estimators=self.n_estimators, random_state=self.semilla, n_jobs=-1
        )
        self.rf_conteo.fit(
            x_final[entrena_prod_conteo], log_replicas[entrena_prod_conteo]
        )

        entrena_prod_pos = entrena_prod_conteo & (n_replicas >= 1.0)
        self.rf_conteo_pos = None
        if entrena_prod_pos.sum() >= MIN_ENTRENAMIENTO_MAGNITUD:
            self.rf_conteo_pos = RandomForestRegressor(
                n_estimators=self.n_estimators, random_state=self.semilla, n_jobs=-1
            )
            self.rf_conteo_pos.fit(
                x_final[entrena_prod_pos], log_replicas[entrena_prod_pos]
            )

        self.rf_magnitud = None
        if con_replica.sum() > 0:
            self.rf_magnitud = RandomForestRegressor(
                n_estimators=self.n_estimators, random_state=self.semilla, n_jobs=-1
            )
            self.rf_magnitud.fit(x_final[con_replica], mag_max[con_replica])

        self.metricas["importancia_conteo"] = dict(
            zip(FEATURES, self.rf_conteo.feature_importances_.round(4))
        )
        if self.rf_magnitud is not None:
            self.metricas["importancia_magnitud"] = dict(
                zip(FEATURES, self.rf_magnitud.feature_importances_.round(4))
            )

        entrenadas = sec.copy()
        entrenadas["bin_magnitud"] = (entrenadas["magnitud"] * 2).round(0) / 2
        tabla = entrenadas.groupby("bin_magnitud")[col_conteo].apply(
            lambda n: float((n > 0).mean())
        )
        self.prob_replica_por_magnitud = tabla.to_dict()

        self.metricas["censura"] = {
            "total_secuencias_catalogo": int(len(secuencias_todas)),
            "total_secuencias": int(len(sec)),
            "completas": int(entrena_prod_conteo.sum()),
            "censuradas_derecha": int(censuradas.sum()),
            "excluidas_izquierda_mc": int(len(secuencias_todas) - len(sec)),
        }
        self.metricas["n_entrenamiento"] = int(len(sec))
        return self.metricas

    def predecir(self, evento: dict) -> dict:
        """Predice replicas esperadas, probabilidad calibrada e intervalos P10/P50/P90."""
        fila = pd.DataFrame(
            {
                "datetime_utc": [pd.Timestamp(evento["datetime_utc"])],
                "latitud": [float(evento["latitud"])],
                "longitud": [float(evento["longitud"])],
                "profundidad_km": [float(evento["profundidad_km"])],
                "magnitud": [float(evento["magnitud"])],
            }
        )
        df_feat = self._caracteristicas(fila)
        x = df_feat.to_numpy()
        dist_costa = float(df_feat["distancia_costa_km"].iloc[0])

        # Etapa 1: Probabilidad calibrada de >= 1 replica
        probabilidad = None
        if getattr(self, "clf_replica", None) is not None:
            try:
                probabilidad = float(self.clf_replica.predict_proba(x)[0, 1])
            except Exception:
                probabilidad = None
        if probabilidad is None:
            bin_magnitud = round(evento["magnitud"] * 2) / 2
            probabilidad = self.prob_replica_por_magnitud.get(bin_magnitud)
            if probabilidad is None and self.prob_replica_por_magnitud:
                binario_cercano = min(
                    self.prob_replica_por_magnitud,
                    key=lambda b: abs(b - bin_magnitud),
                )
                probabilidad = self.prob_replica_por_magnitud[binario_cercano]
        probabilidad = float(np.clip(probabilidad if probabilidad is not None else 0.1, 0.0, 1.0))

        # Etapa 2: Conteo esperado e intervalos cuantílicos P10, P50, P90 desde los arboles
        arboles_c = np.array(
            [np.expm1(est.predict(x)[0]) for est in self.rf_conteo.estimators_],
            dtype=float,
        )
        arboles_c = np.maximum(arboles_c, 0.0)
        n_directo = float(np.expm1(self.rf_conteo.predict(x)[0]))
        if getattr(self, "rf_conteo_pos", None) is not None:
            n_cond = float(np.expm1(self.rf_conteo_pos.predict(x)[0]))
            n_esperado = max(0.5 * n_directo + 0.5 * (probabilidad * n_cond), 0.0)
        else:
            n_esperado = max(n_directo, 0.0)

        p10_c, p50_c, p90_c = np.percentile(arboles_c, [10, 50, 90])

        # Magnitud maxima condicional e intervalos P10, P50, P90
        m_max_esperada = None
        m_p10, m_p50, m_p90 = None, None, None
        if self.rf_magnitud is not None:
            arboles_m = np.array(
                [est.predict(x)[0] for est in self.rf_magnitud.estimators_],
                dtype=float,
            )
            m_p10, m_p50, m_p90 = (
                float(np.percentile(arboles_m, 10)),
                float(np.percentile(arboles_m, 50)),
                float(np.percentile(arboles_m, 90)),
            )
            if n_esperado >= 0.5 or probabilidad >= 0.35:
                m_max_esperada = float(self.rf_magnitud.predict(x)[0])

        radio_km, ventana_dias = ventana_gardner_knopoff(evento["magnitud"])
        return {
            "n_replicas_esperadas": round(float(n_esperado), 2),
            "n_replicas_p10": round(float(p10_c), 2),
            "n_replicas_p50": round(float(p50_c), 2),
            "n_replicas_p90": round(float(p90_c), 2),
            "magnitud_max_esperada": (
                round(float(m_max_esperada), 2) if m_max_esperada is not None else None
            ),
            "magnitud_max_p10": round(float(m_p10), 2) if m_p10 is not None else None,
            "magnitud_max_p50": round(float(m_p50), 2) if m_p50 is not None else None,
            "magnitud_max_p90": round(float(m_p90), 2) if m_p90 is not None else None,
            "prob_al_menos_una_replica": round(float(probabilidad), 4),
            "radio_vigilancia_km": radio_km,
            "ventana_vigilancia_dias": ventana_dias,
            "distancia_costa_km": round(dist_costa, 1),
        }


def nivel_riesgo(
    magnitud: float,
    n_esperado: float,
    profundidad_km: float = 40.0,
    distancia_costa_km: float = 50.0,
    n_p90: float | None = None,
) -> str:
    """Regla de decision calibrada por magnitud, productividad de replicas, profundidad y exposicion.

    - Sismos profundos (>300 km) sufren fuerte atenuacion geometrica y generan muy
      pocas replicas sentidas en superficie -> penalizacion hacia la baja (-0.8 M equivalente).
    - Sismos superficiales (<60 km) cercanos a la costa/ciudades (<120 km) tienen
      mayor impacto operativo -> incremento de sensibilidad (+0.2 M equivalente).
    """
    mag_efectiva = float(magnitud)
    if profundidad_km > 300.0:
        mag_efectiva -= 0.85
    elif profundidad_km > 120.0:
        mag_efectiva -= 0.30
    elif profundidad_km < 60.0 and distancia_costa_km <= 120.0:
        mag_efectiva += 0.15

    replicas_ref = max(float(n_esperado), float(n_p90 or 0.0) * 0.55)

    if mag_efectiva >= 6.4 or replicas_ref >= 15.0:
        return "ALTO"
    if mag_efectiva >= 5.4 or replicas_ref >= 3.5:
        return "MEDIO"
    return "BAJO"
