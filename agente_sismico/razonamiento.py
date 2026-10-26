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

# Cortes de la validacion walk-forward: cada corte entrena con el pasado y
# prueba con el tramo siguiente (2006-2011, 2011-2016, 2016-hoy). Se usan los
# mismos cortes que el backtest del pronostico para que el proyecto hable un
# solo idioma.
CORTES_EVALUACION = ("2006-01-01", "2011-01-01", "2016-01-01")

# Minimos de datos para que entrenar/evaluar tenga sentido; por debajo de esto
# las metricas serian ruido (sobre todo en el modelo de magnitud, que solo usa
# secuencias que tuvieron al menos una replica).
MIN_ENTRENAMIENTO = 50
MIN_ENTRENAMIENTO_MAGNITUD = 20


def _metricas_regresion(
    real: list, pred: list, base: list | None = None, log_escala: bool = False
) -> dict:
    """Metricas de una regresion a partir de las predicciones de todos los tramos.

    'base' es la prediccion del baseline (siempre el promedio del entrenamiento):
    el modelo solo se puede considerar util si le gana. 'log_escala' agrega el
    error sobre log1p, que es la escala en la que el modelo realmente aprende
    para el conteo de replicas (evita que una secuencia gigante domine la metrica).
    """
    real = np.concatenate(real) if real else np.array([])
    pred = np.concatenate(pred) if pred else np.array([])
    if len(real) == 0:
        return {}
    resultado = {
        "mae": float(mean_absolute_error(real, pred)),
        "rmse": float(root_mean_squared_error(real, pred)),
        "r2": float(r2_score(real, pred)),
        "n_prueba": int(len(real)),
    }
    if log_escala:
        resultado["mae_log"] = float(
            mean_absolute_error(np.log1p(real), np.log1p(pred))
        )
    if base:
        base = np.concatenate(base)
        resultado["baseline_mae"] = float(mean_absolute_error(real, base))
        resultado["baseline_r2"] = float(r2_score(real, base))
    return resultado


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

        # Busqueda binaria del limite temporal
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


def construir_secuencias(catalogo_etiquetado: pd.DataFrame) -> pd.DataFrame:
    """Resume cada secuencia: un sismo principal con el conteo y la mayor replica.

    Incluye metadatos de censura:
    - ventana_gk_dias: duracion teorica de la ventana de replicas.
    - censurada_derecha: True si la ventana de replicas aun estaba abierta al terminar el catalogo.
    - n_replicas_m4: conteo de replicas con M >= 4.0 (homogeneo ante censura instrumental historica).
    """
    sub = catalogo_etiquetado.reset_index(drop=True)
    replicas = sub[sub["rol"] == "replica"]
    estadisticas = replicas.groupby("principal_idx").agg(
        n_replicas=("magnitud", "size"),
        magnitud_max_replica=("magnitud", "max"),
        t_ultima_replica=("datetime_utc", "max"),
    )
    replicas_m4 = replicas[replicas["magnitud"] >= 4.0]
    stats_m4 = replicas_m4.groupby("principal_idx").agg(
        n_replicas_m4=("magnitud", "size"),
    )
    principales = sub[sub["rol"] == "principal"].copy()
    principales = principales.join(estadisticas, how="left")
    principales = principales.join(stats_m4, how="left")
    principales["principal_idx"] = principales.index
    principales["n_replicas"] = principales["n_replicas"].fillna(0).astype(int)
    principales["n_replicas_m4"] = principales["n_replicas_m4"].fillna(0).astype(int)
    principales["delta_bath"] = principales["magnitud"] - principales["magnitud_max_replica"]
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
    principales["censurada_derecha"] = (fecha_fin_ventana > fecha_max_catalogo).astype(bool)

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

    La validacion es temporal y walk-forward: para cada corte se entrena SOLO con
    las secuencias anteriores y se prueba con el tramo siguiente, de modo que las
    metricas salgan de datos que el modelo nunca vio. El mismo conjunto de zonas
    (KMeans) se ajusta unicamente con el entrenamiento de cada corte, sin fuga.

    Al terminar la evaluacion, el modelo que queda para uso en produccion se
    reentrena con TODO el catalogo, para no desperdiciar los sismos recientes.
    """

    def __init__(
        self,
        fecha_corte: str = "2016-01-01",
        semilla: int = 42,
        cortes=CORTES_EVALUACION,
    ):
        self.fecha_corte = pd.Timestamp(fecha_corte)
        self.cortes = tuple(cortes)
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

    def _caracteristicas_base(self, eventos: pd.DataFrame) -> pd.DataFrame:
        """Variables que NO dependen del ajuste de zonas (se calculan una sola vez)."""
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
        x["actividad_previa_30d"] = self._contar_actividad_previa(eventos)
        return x

    def _ajustar_kmeans(self, eventos: pd.DataFrame) -> None:
        """Ajusta las zonas (KMeans) SOLO con los eventos que se le entregan.

        En la evaluacion se le pasan unicamente las secuencias de entrenamiento de
        cada corte: nunca ve las de prueba. Evita la fuga clasica de datos.
        """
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

    def entrenar(self, secuencias: pd.DataFrame, catalogo: pd.DataFrame) -> dict:
        """Evalua por walk-forward temporal y reentrena el modelo de produccion.

        Para cada corte de ``self.cortes`` entrena con las secuencias anteriores y
        prueba con el tramo siguiente (2006-2011, 2011-2016, 2016-hoy), sin que los
        tramos de prueba se solapen. Las metricas salen de juntar todos los tramos.

        Al terminar, reentrena los Random Forest que quedan para producir alertas
        con el catalogo completo, de modo que el agente en vivo use tambien los
        sismos mas recientes.
        """
        self._preparar_entorno_espacial(catalogo)
        secuencias = secuencias.reset_index(drop=True)
        base = self._caracteristicas_base(secuencias)
        fechas = secuencias["datetime_utc"]
        n_replicas = secuencias["n_replicas"].to_numpy(dtype=float)
        mag_max = secuencias["magnitud_max_replica"].to_numpy(dtype=float)
        con_replica = ~np.isnan(mag_max)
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

            # Censura a la derecha: excluir del entrenamiento secuencias cuya ventana
            # Gardner-Knopoff todavia no se habia cerrado a la fecha de corte.
            if "ventana_gk_dias" in secuencias.columns:
                censurada_corte = (
                    fechas + pd.to_timedelta(secuencias["ventana_gk_dias"], unit="D") > corte
                ).to_numpy()
                entrena_conteo = entrenamiento & (~censurada_corte)
                if entrena_conteo.sum() < MIN_ENTRENAMIENTO:
                    entrena_conteo = entrenamiento
            else:
                entrena_conteo = entrenamiento

            # El KMeans de zonas ve SOLO el entrenamiento de este corte.
            self._ajustar_kmeans(secuencias[entrenamiento])
            x = self._agregar_zona(base, secuencias).to_numpy()

            rf_conteo = RandomForestRegressor(
                n_estimators=300, random_state=self.semilla, n_jobs=-1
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
                    n_estimators=300, random_state=self.semilla, n_jobs=-1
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
        if "ventana_gk_dias" in secuencias.columns:
            censura_80 = (
                fechas + pd.to_timedelta(secuencias["ventana_gk_dias"], unit="D") > corte_80
            ).to_numpy()
            entrena_80_conteo = entrena_80 & (~censura_80)
            if entrena_80_conteo.sum() < MIN_ENTRENAMIENTO:
                entrena_80_conteo = entrena_80
        else:
            entrena_80_conteo = entrena_80

        self._ajustar_kmeans(secuencias[entrena_80])
        x_80 = self._agregar_zona(base, secuencias).to_numpy()

        rf_conteo_80 = RandomForestRegressor(
            n_estimators=300, random_state=self.semilla, n_jobs=-1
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

        entrena_m_80 = entrena_80 & con_replica
        prueba_m_80 = prueba_80 & con_replica
        metrica_m_80 = {}
        if entrena_m_80.sum() >= MIN_ENTRENAMIENTO_MAGNITUD and prueba_m_80.sum() > 0:
            rf_mag_80 = RandomForestRegressor(
                n_estimators=300, random_state=self.semilla, n_jobs=-1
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

        # Modelo de produccion: reentrenado con todo el catalogo.
        # Excluye del modelo de conteo las secuencias aun censuradas a la derecha
        # para evitar sesgo negativo en eventos muy recientes.
        self._ajustar_kmeans(secuencias)
        x_final = self._agregar_zona(base, secuencias).to_numpy()

        censuradas = (
            secuencias["censurada_derecha"].to_numpy()
            if "censurada_derecha" in secuencias.columns
            else np.zeros(len(secuencias), dtype=bool)
        )
        entrena_prod_conteo = ~censuradas
        if entrena_prod_conteo.sum() < MIN_ENTRENAMIENTO:
            entrena_prod_conteo = np.ones(len(secuencias), dtype=bool)

        self.rf_conteo = RandomForestRegressor(
            n_estimators=300, random_state=self.semilla, n_jobs=-1
        )
        self.rf_conteo.fit(x_final[entrena_prod_conteo], log_replicas[entrena_prod_conteo])
        self.rf_magnitud = None
        if con_replica.sum() > 0:
            self.rf_magnitud = RandomForestRegressor(
                n_estimators=300, random_state=self.semilla, n_jobs=-1
            )
            self.rf_magnitud.fit(x_final[con_replica], mag_max[con_replica])

        self.metricas["importancia_conteo"] = dict(
            zip(FEATURES, self.rf_conteo.feature_importances_.round(4))
        )
        if self.rf_magnitud is not None:
            self.metricas["importancia_magnitud"] = dict(
                zip(FEATURES, self.rf_magnitud.feature_importances_.round(4))
            )

        entrenadas = secuencias.copy()
        entrenadas["bin_magnitud"] = (entrenadas["magnitud"] * 2).round(0) / 2
        tabla = entrenadas.groupby("bin_magnitud")["n_replicas"].apply(
            lambda n: float((n > 0).mean())
        )
        self.prob_replica_por_magnitud = tabla.to_dict()

        self.metricas["censura"] = {
            "total_secuencias": int(len(secuencias)),
            "completas": int(entrena_prod_conteo.sum()),
            "censuradas_derecha": int(censuradas.sum()),
        }
        self.metricas["n_entrenamiento"] = int(len(secuencias))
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
        x = self._caracteristicas(fila).to_numpy()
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
