"""Razonamiento y decision del agente.

Fase 2 (deteccion): declustering de Gardner-Knopoff, el metodo clasico usado
por el USGS para separar sismos principales de sus replicas usando ventanas
espacio-temporales dependientes de la magnitud.

Fase 3 (prediccion): leyes empiricas (Omori para el decaimiento temporal de
las replicas, Bath para la diferencia de magnitud entre principal y la mayor
replica) y un modelo de Machine Learning (Random Forest) entrenado sobre las
secuencias detectadas para estimar, ante un sismo principal nuevo, cuantas
replicas se esperan y con que magnitud maxima.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from scipy.spatial import cKDTree
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

# Ventanas espacio-temporales de Gardner-Knopoff para separar replicas.
#
# NOTA: la tabla clasica del USGS usa radios gigantes para sismos grandes
# (M7 -> 510 km, M8 -> 1140 km). Eso hace que un sismo independiente a 500 km
# de distancia (ej. en Lima) quede etiquetado como "replica" de un sismo de
# Marcona, lo cual es fisicamente incorrecto. Por eso aqui se ACOTA el radio
# a un maximo de 200 km y la ventana temporal a 365 dias (1 anio): la zona de
# replicas real de un sismo es del orden del tamano de su ruptura (~100-200 km
# en sismos grandes), no de todo el pais.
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

FEATURES = [
    "magnitud",
    "profundidad_km",
    "latitud",
    "longitud",
    "hora_sin",
    "hora_cos",
    "mes_sin",
    "mes_cos",
    "zona",
    "actividad_previa_30d",
]


def ventana_gardner_knopoff(magnitud: float) -> tuple[float, float]:
    """Radio (km) y ventana temporal (dias) asociados a un sismo de magnitud dada."""
    magnitudes = np.array(sorted(TABLA_GARDNER_KNOPOFF), dtype=float)
    radios = np.array([TABLA_GARDNER_KNOPOFF[m][0] for m in sorted(TABLA_GARDNER_KNOPOFF)])
    dias = np.array([TABLA_GARDNER_KNOPOFF[m][1] for m in sorted(TABLA_GARDNER_KNOPOFF)])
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
    return 2 * radio_tierra * math.asin(math.sqrt(a))


def declustering_gardner_knopoff(catalogo: pd.DataFrame) -> pd.DataFrame:
    """Etiqueta cada evento como 'principal' o 'replica'.

    Recorre el catalogo en orden cronologico. El primer evento que aun no fue
    asignado a una secuencia se considera sismo principal y abre una ventana
    espacio-temporal (radio y duracion segun su magnitud). Todo evento posterior
    dentro de esa ventana y de menor magnitud se etiqueta como replica.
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


def construir_secuencias(catalogo_etiquetado: pd.DataFrame) -> pd.DataFrame:
    """Resume cada secuencia: un sismo principal con el conteo y la mayor replica."""
    sub = catalogo_etiquetado.reset_index(drop=True)
    replicas = sub[sub["rol"] == "replica"]
    estadisticas = replicas.groupby("principal_idx").agg(
        n_replicas=("magnitud", "size"),
        magnitud_max_replica=("magnitud", "max"),
        t_ultima_replica=("datetime_utc", "max"),
    )
    principales = sub[sub["rol"] == "principal"].copy()
    principales = principales.join(estadisticas, how="left")
    principales["principal_idx"] = principales.index
    principales["n_replicas"] = principales["n_replicas"].fillna(0).astype(int)
    principales["delta_bath"] = principales["magnitud"] - principales["magnitud_max_replica"]
    duracion = (
        principales["t_ultima_replica"] - principales["datetime_utc"]
    ).dt.total_seconds() / 86400.0
    principales["duracion_dias"] = duracion.fillna(0.0)
    columnas = [
        "principal_idx",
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
    return principales[columnas].reset_index(drop=True)


def ajustar_omori(tiempos_replicas: np.ndarray, tiempo_principal: pd.Timestamp) -> dict | None:
    """Ajusta la ley de Omori n(t) = K / (t + c)^p a la tasa diaria de replicas.

    Devuelve K (productividad), c (offset inicial) y p (decaimiento). Un p cercano
    a 1 confirma el comportamiento clasico: muchas replicas justo despues del
    principal que decaen con el tiempo.
    """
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
    catalogo_etiquetado: pd.DataFrame, secuencias: pd.DataFrame, maximo_secuencias: int = 50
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
    """Modelo ML del agente: estima replicas esperadas y magnitud maxima de un sismo principal.

    Entrena dos Random Forest sobre las secuencias detectadas por el declustering:
    uno para el numero de replicas y otro para la magnitud de la mayor replica.
    La validacion es temporal: se entrena con el pasado y se evalua con eventos
    posteriores a la fecha de corte, simulando el uso real del agente.
    """

    def __init__(self, fecha_corte: str = "2016-01-01", semilla: int = 42):
        self.fecha_corte = pd.Timestamp(fecha_corte)
        self.semilla = semilla
        self.kmeans = None
        self.rf_conteo = None
        self.rf_magnitud = None
        self.metricas: dict = {}
        self.evaluacion: dict = {}
        self.prob_replica_por_magnitud: dict = {}
        self._tree = None
        self._coordenadas = None
        self._tiempos = None

    def _preparar_entorno_espacial(self, catalogo: pd.DataFrame) -> None:
        radio_tierra = 6371.0
        latitudes = np.radians(catalogo["latitud"].to_numpy())
        x = radio_tierra * np.radians(catalogo["longitud"].to_numpy()) * np.cos(latitudes)
        y = radio_tierra * latitudes
        self._coordenadas = np.column_stack([x, y])
        self._tree = cKDTree(self._coordenadas)
        self._tiempos = catalogo["datetime_utc"].to_numpy()

    def _contar_actividad_previa(self, eventos: pd.DataFrame) -> np.ndarray:
        latitudes = np.radians(eventos["latitud"].to_numpy())
        x = 6371.0 * np.radians(eventos["longitud"].to_numpy()) * np.cos(latitudes)
        y = 6371.0 * latitudes
        consultas = np.column_stack([x, y])
        vecinos = self._tree.query_ball_point(consultas, r=200.0)
        tiempos_evento = eventos["datetime_utc"].to_numpy()
        actividad = np.zeros(len(eventos), dtype=float)
        for i, indices in enumerate(vecinos):
            if len(indices) == 0:
                continue
            tiempos_vecinos = self._tiempos[indices]
            limite_inferior = tiempos_evento[i] - np.timedelta64(30, "D")
            actividad[i] = np.sum(
                (tiempos_vecinos >= limite_inferior) & (tiempos_vecinos < tiempos_evento[i])
            )
        return actividad

    def _caracteristicas(
        self, eventos: pd.DataFrame, ajustar_zona: bool = False
    ) -> pd.DataFrame:
        x = pd.DataFrame(index=eventos.index)
        x["magnitud"] = eventos["magnitud"].to_numpy()
        x["profundidad_km"] = eventos["profundidad_km"].to_numpy()
        x["latitud"] = eventos["latitud"].to_numpy()
        x["longitud"] = eventos["longitud"].to_numpy()
        horas = eventos["datetime_utc"].dt.hour.to_numpy()
        meses = eventos["datetime_utc"].dt.month.to_numpy()
        x["hora_sin"] = np.sin(2 * np.pi * horas / 24)
        x["hora_cos"] = np.cos(2 * np.pi * horas / 24)
        x["mes_sin"] = np.sin(2 * np.pi * meses / 12)
        x["mes_cos"] = np.cos(2 * np.pi * meses / 12)
        coordenadas = eventos[["latitud", "longitud"]].to_numpy()
        if ajustar_zona:
            self.kmeans = KMeans(n_clusters=8, random_state=self.semilla, n_init=10)
            self.kmeans.fit(coordenadas)
        x["zona"] = self.kmeans.predict(coordenadas)
        x["actividad_previa_30d"] = self._contar_actividad_previa(eventos)
        return x[FEATURES]

    def entrenar(self, secuencias: pd.DataFrame, catalogo: pd.DataFrame) -> dict:
        """Entrena los dos Random Forest y evalua con split temporal."""
        self._preparar_entorno_espacial(catalogo)
        x = self._caracteristicas(secuencias, ajustar_zona=True)
        entrenamiento = secuencias["datetime_utc"] < self.fecha_corte
        prueba = ~entrenamiento

        y_conteo = np.log1p(secuencias["n_replicas"].to_numpy())
        self.rf_conteo = RandomForestRegressor(
            n_estimators=300, random_state=self.semilla, n_jobs=-1
        )
        self.rf_conteo.fit(x[entrenamiento], y_conteo[entrenamiento])
        pred_conteo = np.expm1(self.rf_conteo.predict(x[prueba]))
        real_conteo = secuencias["n_replicas"].to_numpy()[prueba]
        self.metricas["conteo"] = {
            "mae": float(mean_absolute_error(real_conteo, pred_conteo)),
            "rmse": float(root_mean_squared_error(real_conteo, pred_conteo)),
            "r2": float(r2_score(real_conteo, pred_conteo)),
            "n_prueba": int(prueba.sum()),
        }
        self.evaluacion["conteo"] = (real_conteo, pred_conteo)

        con_replicas = secuencias["magnitud_max_replica"].notna()
        y_magnitud = secuencias.loc[con_replicas, "magnitud_max_replica"].to_numpy()
        x_magnitud = x[con_replicas]
        entrenamiento_mag = secuencias.loc[con_replicas, "datetime_utc"] < self.fecha_corte
        prueba_mag = ~entrenamiento_mag
        self.rf_magnitud = RandomForestRegressor(
            n_estimators=300, random_state=self.semilla, n_jobs=-1
        )
        self.rf_magnitud.fit(x_magnitud[entrenamiento_mag], y_magnitud[entrenamiento_mag])
        pred_magnitud = self.rf_magnitud.predict(x_magnitud[prueba_mag])
        real_magnitud = y_magnitud[prueba_mag]
        self.metricas["magnitud"] = {
            "mae": float(mean_absolute_error(real_magnitud, pred_magnitud)),
            "rmse": float(root_mean_squared_error(real_magnitud, pred_magnitud)),
            "r2": float(r2_score(real_magnitud, pred_magnitud)),
            "n_prueba": int(prueba_mag.sum()),
        }
        self.evaluacion["magnitud"] = (real_magnitud, pred_magnitud)

        self.metricas["importancia_conteo"] = dict(
            zip(FEATURES, self.rf_conteo.feature_importances_.round(4))
        )
        self.metricas["importancia_magnitud"] = dict(
            zip(FEATURES, self.rf_magnitud.feature_importances_.round(4))
        )

        entrenadas = secuencias[entrenamiento].copy()
        entrenadas["bin_magnitud"] = (entrenadas["magnitud"] * 2).round(0) / 2
        tabla = entrenadas.groupby("bin_magnitud")["n_replicas"].apply(
            lambda n: float((n > 0).mean())
        )
        self.prob_replica_por_magnitud = tabla.to_dict()

        self.metricas["n_entrenamiento"] = int(entrenamiento.sum())
        return self.metricas

    def predecir(self, evento: dict) -> dict:
        """Predice replicas esperadas y magnitud maxima para un sismo principal nuevo."""
        fila = pd.DataFrame(
            {
                "datetime_utc": [pd.Timestamp(evento["datetime_utc"])],
                "latitud": [evento["latitud"]],
                "longitud": [evento["longitud"]],
                "profundidad_km": [evento["profundidad_km"]],
                "magnitud": [evento["magnitud"]],
            }
        )
        x = self._caracteristicas(fila, ajustar_zona=False)
        n_esperado = float(np.expm1(self.rf_conteo.predict(x)[0]))
        n_esperado = max(n_esperado, 0.0)
        m_max_esperada = None
        if self.rf_magnitud is not None and n_esperado >= 0.5:
            m_max_esperada = float(self.rf_magnitud.predict(x)[0])
        bin_magnitud = round(evento["magnitud"] * 2) / 2
        probabilidad = self.prob_replica_por_magnitud.get(bin_magnitud)
        if probabilidad is None and self.prob_replica_por_magnitud:
            binario_cercano = min(
                self.prob_replica_por_magnitud,
                key=lambda b: abs(b - bin_magnitud),
            )
            probabilidad = self.prob_replica_por_magnitud[binario_cercano]
        radio_km, ventana_dias = ventana_gardner_knopoff(evento["magnitud"])
        return {
            "n_replicas_esperadas": n_esperado,
            "magnitud_max_esperada": m_max_esperada,
            "prob_al_menos_una_replica": probabilidad,
            "radio_vigilancia_km": radio_km,
            "ventana_vigilancia_dias": ventana_dias,
        }


def nivel_riesgo(magnitud: float, n_esperado: float) -> str:
    """Regla de decision del agente: convierte el diagnostico en un nivel de alerta."""
    if magnitud >= 6.5 or n_esperado >= 20:
        return "ALTO"
    if magnitud >= 5.5 or n_esperado >= 5:
        return "MEDIO"
    return "BAJO"
