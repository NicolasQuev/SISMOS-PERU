# 🌐 SISMOS-PERÚ — Real-Time Seismic Monitoring, Statistical Forecasting & Aftershock ML Engine

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Hurdle_RF-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-PyDeck_3D_%2B_Altair-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Tests](https://img.shields.io/badge/Pytest-21%2F21_Passing-0A9EDC?logo=pytest&logoColor=white)](./tests/)
[![License: MIT](https://img.shields.io/badge/License-MIT-2EA043.svg)](./LICENSE)

> **[🇺🇸 Read in English](#-english) · [🇵🇪 Leer en Español](#-español)**

<p align="center">
  <img src="docs/assets/sismos_peru_demo.gif" alt="SISMOS-PERÚ Interactive 3D Dashboard Tour" width="100%">
</p>

---

<a id="-english"></a>

## 🇺🇸 English

**SISMOS-PERÚ** is an end-to-end computational seismology and machine learning platform built on official earthquake catalogs from the **Geophysical Institute of Peru (IGP / CENSIS)** spanning **1471–2026** (+25,850 instrumental events since 1960 plus live CENSIS ingestion).

Rather than making scientifically invalid deterministic earthquake predictions, SISMOS-PERÚ combines **classical statistical seismology** (vectorized Gardner-Knopoff declustering, Gutenberg-Richter recurrence, homogeneous Poisson regional forecasting, Omori-Utsu decay, and Båth's Law completeness auditing) with a **leak-free Two-Stage Hurdle Machine Learning architecture** that estimates calibrated aftershock probabilities and empirical **P10 / P50 / P90** uncertainty intervals as soon as a new mainshock occurs.

### ✨ Key Engineering & Scientific Highlights

- **Resilient Data Ingestion & Columnar Caching (`agente_sismico/percepcion.py`):**
  - Live HTTP sensor querying the official IGP/CENSIS endpoint with automatic retries, exponential backoff, strict 6-column schema validation, and geophysical bounding-box checks.
  - Transparent `.xlsx` $\to$ Apache **Parquet** columnar cache with modification-time invalidation (**64.5× faster** I/O than raw Excel parsing: `2.88 s` $\to$ `0.045 s` on 25,663 rows, measured via `medir_benchmark_ingesta`).
- **$O(N \log N)$ Vectorized Gardner-Knopoff Declustering (`agente_sismico/razonamiento.py`):**
  - Separates independent mainshocks from dependent aftershocks using magnitude-dependent spatiotemporal windows, accelerated via temporal binary search (`numpy.searchsorted`) and spatial bounding-box pre-filtering prior to exact Haversine distance evaluation (**10.4× faster** than classical nested loops).
  - Explicitly detects **right-censored sequences** (`censurada_derecha`) whose aftershock window is still open at catalog or fold cutoff, preventing downward bias during model training.
- **Completeness-Corrected Seismotectonic Feature Engineering:**
  - Enforces a homogeneous completeness threshold of **$M_c \ge 4.0$** (`n_replicas_m4`) to eliminate historical left-censoring from pre-digital seismic networks.
  - Removes non-physical cyclic clock/calendar features (hour of day, month) in favor of **9 physically grounded features**: mainshock magnitude, hypocentral depth, latitude, longitude, Haversine distance to the Nazca–South American subduction coastline (`distancia_costa_km`), hypocentral depth regime (`<60 km` shallow, `60–300 km` intermediate, `>300 km` deep), causal historical local seismicity rate within 150 km (`cKDTree`, strictly $t_j < t_i$), causal 30-day preceding activity within 200 km ($[t_i - 30\text{d}, t_i)$), and out-of-fold `KMeans` tectonic zone.
- **Two-Stage Hurdle ML Model with Quantile Uncertainty (`ModeloPredictor`):**
  - **Stage 1 (Calibrated Occurrence Gate):** `CalibratedClassifierCV` (sigmoid calibration) over `RandomForestClassifier` estimating $P(N_{\text{aftershocks}, M \ge 4.0} \ge 1 \mid \mathbf{x})$ (**ROC-AUC = 0.8526**, **Brier Score = 0.1261**).
  - **Stage 2 (Productivity & Maximum Magnitude):** 300-tree `RandomForestRegressor` ensembles modeling $\log(1 + N_{M \ge 4.0})$ and maximum aftershock magnitude $M_{\max}$ (**MAE = 0.20 magnitude units**, $R^2 = 0.610$ in walk-forward validation), extracting empirical **P10 / P50 / P90** prediction intervals across individual trees.
  - **Depth-Attenuated Risk Triage (`nivel_riesgo`):** Adjusts operational alert levels (`BAJO`, `MEDIO`, `ALTO`) for deep Amazonian slab events (`>300 km`, strong geometric attenuation) versus shallow coastal interplate events (`<60 km`).
- **Regional Voronoi Poisson Forecasting & Strict Chronological Backtesting:**
  - Fits Gutenberg-Richter ($\log_{10} N = a - bM$, $b \approx 1.0$) strictly on declustered mainshocks to compute 7-, 30-, and 90-day exceedance probabilities $P(N \ge 1) = 1 - e^{-\lambda T / 365.25}$ nationally and across **17 Voronoi cells clipped to Peru's official GeoJSON border**.
  - Validated via multi-cutoff walk-forward splits (`2006-01-01`, `2011-01-01`, `2016-01-01`), an 80/20 chronological holdout, and regional 95% Poisson confidence-band backtests (`backtest.py`).
- **Accessible 3D WebGL Control Panel (`app.py` + `ui/`):**
  - Modular Streamlit interface featuring 2D/3D **PyDeck** maps (clipped Voronoi polygons, 3D hypocentral columns, active Gardner-Knopoff surveillance rings, Nazca trench axis), interactive **Altair** charts, WCAG AA contrast, and a colorblind-safe **Okabe-Ito** depth palette.

---

### 📊 Measured Results & Benchmarks

| Evaluation / Metric | Measured Result | Baseline / Reference |
|---|---|---|
| **Catalog Scope** | `25,857` events (`8,665` mainshocks · `17,192` aftershocks) | + `180` historical megathrusts (`1471–1959`) |
| **Hurdle Stage 1 (`P(aftershocks ≥ 1)`)** | **ROC-AUC `0.8526`** · Brier `0.1261` | Calibrated `RandomForestClassifier` |
| **Walk-Forward Max Magnitude (`2006–2026`)** | **MAE `0.20`** · **$R^2$ `0.610`** | Mean baseline MAE `0.393` ($R^2 = -0.254$) |
| **Walk-Forward Aftershock Count (`Mc ≥ 4.0`)** | **MAE `1.45`** · **$R^2$ `0.584`** | Mean baseline MAE `2.324` ($R^2 = -0.036$) |
| **80/20 Chronological Holdout (`2018-09-15`)** | Count MAE **`0.98`** (`R² 0.325`) · Mag MAE **`0.32`** (`R² 0.358`) | Baseline MAE `1.69` / `0.62` |
| **Båth's Law Completeness Audit (`M ≥ 6.5`, n=80)** | Mean `ΔM = 1.22` · **Median `1.20`** | Classical theoretical law `~1.20` |
| **National & Regional Backtest (`2006 / 2011 / 2016`)** | **`15 / 15` (100%)** national · **`34 / 34`** regional (2016) | 95% Poisson confidence band |
| **Ingestion & Declustering Speedups** | Parquet **`64.5×`** faster · Declustering **`10.4×`** faster | `2.88 s → 0.045 s` · `0.738 s → 0.071 s` |
| **Automated Verification (`pytest -v`)** | **`21 / 21` tests passing** | Leakage, I/O, Voronoi, ML & UI AppTest |

---

### 📸 Screenshots & Scientific Results

#### Interactive Streamlit + PyDeck 3D Dashboard

| 3D Situation Room & Nazca Subduction | 17-Zone Voronoi Regional Forecast |
| :---: | :---: |
| <img src="docs/assets/dashboard_3d_overview.png" alt="3D Situation Room Overview" width="100%"><br><sub><b>Tab 1 — Situation Room:</b> Live IGP sync, 3D hypocentral bars, active Gardner-Knopoff rings & 30-day national KPIs.</sub> | <img src="docs/assets/dashboard_voronoi_forecast.png" alt="Regional Voronoi Forecast" width="100%"><br><sub><b>Tab 2 — Regional Forecast:</b> Dynamic 7d/30d/90d/1y horizon selector, clipped Voronoi choropleth & uncertainty ranking.</sub> |
| **Active Sequence & Omori Inspector** | **Two-Stage Hurdle ML Diagnostics** |
| <img src="docs/assets/dashboard_sequences.png" alt="Sequence and Omori Inspector" width="100%"><br><sub><b>Tab 3 — Sequences:</b> Master–detail swarm inspector with spatial aftershock map, Båth check & Omori cumulative decay.</sub> | <img src="docs/assets/dashboard_hurdle_ml.png" alt="Two-Stage Hurdle ML Diagnostics" width="100%"><br><sub><b>Tab 4 — ML Model:</b> 5-stage pipeline telemetry, 80/20 leak-free holdout metrics, feature importances & 45° calibration.</sub> |
| **Chronological Time-Machine Backtesting** | **What-If Earthquake Scenario Simulator** |
| <img src="docs/assets/dashboard_backtest.png" alt="Chronological Backtesting" width="100%"><br><sub><b>Tab 5 — Validation:</b> Multi-cutoff walk-forward verification (`2006`, `2011`, `2016`) with 100% national threshold consistency.</sub> | <img src="docs/assets/dashboard_simulator.png" alt="Earthquake Scenario Simulator" width="100%"><br><sub><b>Tab 6 — Simulator:</b> Hypothetical earthquake impact rings (`0.5×`, `1.0×`, `1.5×` Gardner-Knopoff) & P10–P90 AI intervals.</sub> |

#### Scientific & Model Validation Figures (`salida/graficos/`)

| Clipped Voronoi 30-Day Regional Risk | Båth's Law & Completeness Bias ($M_c \ge 4.0$) |
| :---: | :---: |
| <img src="docs/assets/fig_voronoi_regional.png" alt="Voronoi Regional Risk" width="100%"><br><sub>Colorblind-safe Cividis Voronoi partition across Peru's 17 monitoring zones (`P(M ≥ 5.0)` in 30 days).</sub> | <img src="docs/assets/fig_bath_law.png" alt="Bath Law Completeness" width="100%"><br><sub>Demonstrates left-censoring distortion at `M ≥ 3.0` vs. convergence to theoretical `ΔM = 1.20` for `M ≥ 6.5`.</sub> |
| **Physical Feature Importance (300 Trees)** | **Walk-Forward Predicted vs. Observed** |
| <img src="docs/assets/fig_feature_importance.png" alt="Feature Importance" width="100%"><br><sub>Dominance of magnitude, causal local seismicity rate (`tasa_local_historica`) & subduction trench distance.</sub> | <img src="docs/assets/fig_pred_vs_real.png" alt="Predicted vs Real" width="100%"><br><sub>Out-of-sample walk-forward evaluation (`2006–2026`) for aftershock count (`R² = 0.58`) and max magnitude (`MAE = 0.20`).</sub> |

---

### 🏗️ Repository Architecture

```text
.
├── main.py                      # Full autonomous agent cycle (Init -> Live IGP -> Reports/Plots -> Metrics)
├── app.py                       # Modular Streamlit web application entrypoint (7 analytical views)
├── backtest.py                  # Strict chronological & regional Voronoi Poisson backtesting CLI
├── requirements.txt             # Pinned scientific & visualization dependencies
├── datos-sismicos_Instrumental_1960-01-01_2026-08-30.xlsx   # Official IGP/CENSIS instrumental catalog
├── datos-sismicos_Historico_1471-01-01_1959-12-31.xlsx      # Official IGP historical megathrust catalog
├── agente_sismico/              # Core computational seismology & ML package
│   ├── config.py                # Centralized pathlib routes, geophysical bounds & ML constants
│   ├── percepcion.py            # Excel/Parquet sensors, schema validation & exponential-backoff IGP client
│   ├── razonamiento.py          # O(N log N) Gardner-Knopoff, Omori, Båth audit & 2-Stage Hurdle ML model
│   ├── pronostico.py            # National Gutenberg-Richter & homogeneous Poisson recurrence engine
│   ├── regiones.py              # 17-zone regional Gutenberg-Richter & Poisson confidence-band verifier
│   ├── zonas.py                 # Reference coordinates for Peru's 17 seismic monitoring zones
│   ├── memoria.py               # Structured agent state & catalog memory container
│   ├── agente.py                # Orchestrator supporting full retrain & non-blocking live inference
│   ├── visualizacion.py         # Matplotlib scientific figures & Peru-clipped Voronoi polygon geometry
│   ├── reportes.py              # Structured TXT/CSV bulletins, alerts & sequence tables
│   ├── historial.py             # Longitudinal metrics & live-run history tracker
│   └── accion.py                # Backward-compatible facade for reporting & visualization
├── ui/                          # Modular frontend package (WCAG AA + Okabe-Ito accessible theme)
│   ├── estilos.css              # Custom dark theme tokens & keyboard focus-visible rules
│   ├── datos.py                 # State loaders, formatters & live IGP refresh bridge
│   ├── componentes/             # Reusable PyDeck 2D/3D maps, header KPIs & Altair interactive charts
│   └── vistas/                  # 7 tabs: Summary, Forecast, Sequences, ML Model, Validation, Simulator, Gallery
├── docs/assets/                 # Dashboard tour GIF, high-DPI UI screenshots & scientific figures
├── salida/
│   └── datos_vivo/peru_contorno.json   # Official Peru boundary GeoJSON for Voronoi clipping
└── tests/                       # 21 automated pytest unit, integration, leakage & UI AppTest checks
```

---

### 🚀 Quick Start

#### 1. Clone & Set Up Environment

```bash
git clone https://github.com/NicolasQuev/SISMOS-PERU.git
cd SISMOS-PERU

python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```

*(Alternatively, run `./ejecutar.sh` on Linux/macOS or `ejecutar.bat` on Windows to bootstrap `.venv` and execute the full pipeline automatically.)*

#### 2. Train the Agent, Query Live IGP Data & Generate Artifacts

```bash
python main.py
```

This runs the complete cycle: builds the Parquet cache, performs Gardner-Knopoff declustering, trains and evaluates the Two-Stage Hurdle ML model (`salida/modelos/cerebro.joblib`), fetches recent live events from IGP/CENSIS, and exports analytical reports and scientific plots to `salida/`.

#### 3. Run Chronological Backtesting

```bash
python backtest.py
```

Evaluates out-of-sample Gutenberg-Richter + Poisson forecasts across historical cutoffs (`2006`, `2011`, `2016`) at both national and 17-region Voronoi levels, saving the audit to `salida/backtest_pronostico.txt`.

#### 4. Launch the Interactive Web Dashboard

```bash
streamlit run app.py
```

#### 5. Run the Automated Test Suite

```bash
pip install pytest
pytest -v
```

---

### 🗺️ Active Engineering Roadmap

- [ ] **Spatiotemporal ETAS Benchmark:** Implement an Epidemic-Type Aftershock Sequence (ETAS) point-process baseline via maximum likelihood to benchmark against the Two-Stage Hurdle Random Forest across magnitude regimes.
- [ ] **Slab2 Subduction Geometry Features:** Incorporate local slab dip, strike, and depth-to-slab distance from USGS Slab2 to sharpen intraslab vs. interplate aftershock productivity estimates.
- [ ] **FastAPI + SSE Real-Time Alert Service:** Expose non-blocking `modo_en_vivo` inference and regional Voronoi probabilities through a typed REST/Server-Sent Events API with automated webhook notifications.
- [ ] **Containerization & CI Pipeline:** Add multi-stage `Dockerfile` and GitHub Actions workflow running `pytest` and artifact smoke tests on every push.

---

<a id="-español"></a>

## 🇵🇪 Español

**SISMOS-PERÚ** es una plataforma integral de sismología computacional y Machine Learning construida sobre los catálogos oficiales del **Instituto Geofísico del Perú (IGP / CENSIS)** entre **1471 y 2026** (+25,850 sismos instrumentales desde 1960 más conexión en vivo al portal CENSIS).

En lugar de intentar predecir el día exacto de un terremoto (algo físicamente imposible), el sistema combina **sismología estadística clásica** (declustering vectorizado de Gardner-Knopoff, ley de Gutenberg-Richter, proceso de Poisson regional sobre celdas Voronoi, ley de Omori-Utsu y auditoría de completitud de la ley de Båth) con un **Modelo Hurdle de Machine Learning en 2 Etapas** libre de fuga temporal que estima probabilidades calibradas de réplicas e intervalos empíricos de incertidumbre **P10 / P50 / P90** ante cada nuevo sismo principal.

### ✨ Características Técnicas Principales

1. **Ingesta Resiliente y Caché Columnar Parquet (`percepcion.py`):**
   - Descarga en vivo desde la API oficial del IGP/CENSIS con reintentos automáticos, *exponential backoff*, validación estricta de esquema y filtrado geofísico de coordenadas.
   - Conversión automática de `.xlsx` a **Parquet** (**64.5× más rápido** en lectura: `2.88 s` $\to$ `0.045 s`, cronometrado con `medir_benchmark_ingesta`).
2. **Declustering de Gardner-Knopoff $O(N \log N)$ y Control de Censura (`razonamiento.py`):**
   - Búsqueda binaria temporal (`np.searchsorted`) + pre-filtro espacial por caja delimitadora antes del cálculo Haversine (**10.4× más veloz** que el bucle clásico).
   - Identifica secuencias con ventana aún abierta al cierre del catálogo o corte temporal (`censurada_derecha`) para excluirlas del conteo cerrado y evitar sesgos a la baja.
3. **Ingeniería de Variables Sismotectónicas y Completitud $M_c \ge 4.0$:**
   - Entrena sobre el umbral homogéneo $M_c \ge 4.0$ (`n_replicas_m4`) eliminando el sesgo instrumental de décadas con menor cobertura de estaciones.
   - Descarta variables horarias/mensuales sin sustento físico e incorpora **9 variables físicas**: magnitud, profundidad, latitud, longitud, distancia Haversine al eje costero de subducción (`distancia_costa_km`), régimen hipocentral (`<60 km`, `60–300 km`, `>300 km`), tasa histórica local a 150 km y actividad previa de 30 días a 200 km mediante `cKDTree` estrictamente en el pasado ($t_j < t_i$, cero fuga temporal), y zonificación `KMeans` ajustada solo en entrenamiento.
4. **Arquitectura ML Hurdle en 2 Etapas con Intervalos P10 / P50 / P90 (`ModeloPredictor`):**
   - **Etapa 1:** Clasificador calibrado (`CalibratedClassifierCV` + `RandomForestClassifier`) para $P(\text{réplicas } M \ge 4.0 \ge 1)$ (**ROC-AUC = 0.8526**, **Brier = 0.1261**).
   - **Etapa 2:** Bosques de 300 árboles (`RandomForestRegressor`) para conteo $\log(1 + N)$ y magnitud de la mayor réplica (**MAE = 0.20 grados**, $R^2 = 0.610$ en validación *walk-forward*), extrayendo percentiles P10/P50/P90 directamente de los árboles y calibrando el nivel de alerta operativa (`nivel_riesgo`) según profundidad y exposición costera.
5. **Pronóstico Regional Voronoi y Panel Web 3D (`app.py` + `ui/`):**
   - Probabilidades Poisson a 7, 30 y 90 días a nivel nacional (**`15/15` umbrales consistentes** en backtests 2006, 2011 y 2016) y en **17 celdas Voronoi recortadas al contorno oficial del Perú** (**`34/34` celdas consistentes** en el corte 2016).
   - Interfaz modular en **Streamlit + PyDeck 2D/3D + Altair**, diseñada con contraste accesible WCAG AA y paleta **Okabe-Ito** apta para daltonismo.

### 📸 Capturas del Panel y Resultados Científicos

| Panel 3D de Situación y Fosa de Nazca | Pronóstico Voronoi y Simulador de Escenarios |
| :---: | :---: |
| <img src="docs/assets/dashboard_3d_overview.png" alt="Panel 3D Situación" width="100%"><br><sub><b>Pestaña 1:</b> Vigilancia activa con barras 3D, anillos Gardner-Knopoff y KPIs nacionales.</sub> | <img src="docs/assets/dashboard_simulator.png" alt="Simulador de Escenarios" width="100%"><br><sub><b>Pestaña 6:</b> Simulador *What-If* por ciudad con anillos de impacto y rangos P10–P90.</sub> |
| **Auditoría de la Ley de Båth ($M_c \ge 4.0$)** | **Predicción vs. Realidad (Walk-Forward)** |
| <img src="docs/assets/fig_bath_law.png" alt="Ley de Bath" width="100%"><br><sub>Media `1.22` y mediana exacta `1.20` en sismos mayores (`M ≥ 6.5`), validando la teoría clásica.</sub> | <img src="docs/assets/fig_pred_vs_real.png" alt="Predicción vs Realidad" width="100%"><br><sub>Evaluación temporal `2006–2026`: error medio de `0.20` grados en magnitud máxima (`R² = 0.61`).</sub> |

### ⚡ Uso Rápido

```bash
# 1. Ejecutar flujo completo (entrenamiento, consulta IGP en vivo, reportes y gráficos)
./ejecutar.sh          # En Windows: ejecutar.bat (o: python main.py)

# 2. Ejecutar auditoría retrospectiva (backtest nacional y regional Voronoi)
python backtest.py

# 3. Abrir el panel interactivo Streamlit (http://localhost:8501)
./panel.sh             # En Windows: panel.bat (o: streamlit run app.py)

# 4. Ejecutar las 21 pruebas automatizadas
pytest -v
```

---

### 📊 Data Attribution & Author

- **Seismic Data Source:** Official instrumental (1960–2026) and historical (1471–1959) earthquake catalogs provided by the **Instituto Geofísico del Perú (IGP) — Centro Sismológico Nacional (CENSIS)** (`https://ultimosismo.igp.gob.pe/`).
- **Author:** **Nicolás André Quevedo Sánchez** — [GitHub (@NicolasQuev)](https://github.com/NicolasQuev) · [Portfolio](https://nicqevportafolio.vercel.app) · MIT License
