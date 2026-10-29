# 🌐 Manual Ilustrado: Agente Sísmico del Perú
*Guía Definitiva de Estudio Técnico, Geofísico y de Machine Learning*

---

> **📌 Resumen en 1 Minuto: ¿Qué hace tu aplicación?**  
> Tu proyecto toma los más de **27,000 sismos** registrados por el Instituto Geofísico del Perú (IGP) desde 1960.  
> Separa automáticamente los sismos principales de sus réplicas, calcula probabilidades reales de sismos futuros (a 7, 30 y 90 días) para 17 regiones del país, y usa un modelo de Machine Learning en dos etapas para predecir si un nuevo sismo generará réplicas, cuántas serán y qué tan fuerte será la mayor. Todo se visualiza en un mapa 3D accesible sin saturación visual.

---

## 1. ¿Por qué tiembla tanto en el Perú? (La Geodinámica)

El Perú se encuentra frente a una de las zonas de colisión tectónica más activas del mundo.  
Frente a nuestras costas, la **Placa Oceánica de Nazca** se desplaza hacia el continente y se hunde por debajo de la **Placa Sudamericana** a un ritmo de unos **6 a 7 centímetros por año**. A este proceso se le llama **subducción**.

Como ambas placas son rocas sólidas y ásperas, no se deslizan de forma suave: se traban y quedan "enganchadas". Mientras están trabadas, la energía elástica se acumula año tras año. Cuando la roca ya no aguanta más la presión, se fractura súbitamente: **en ese segundo la placa rebota y ocurre un terremoto**.

![Mapa de sismicidad del Perú](salida/graficos/02_mapa_clusters.png)
*Figura 1: Mapa de sismicidad del Perú generado por el proyecto. Los epicentros se concentran a lo largo de la costa (contacto interplaca) y las estrellas destacan los grandes megasismos históricos.*

> **💡 Tip para responder en una exposición:**  
> Los sismos en el Perú se dividen en 3 tipos según su profundidad:  
> * **Superficiales (<60 km):** Ocurren en el contacto de las placas frente a la costa; son los que más fuerte se sienten y los que causan tsunamis y más réplicas.  
> * **Intermedios (60–300 km):** La placa de Nazca hundiéndose bajo la Cordillera de los Andes.  
> * **Profundos (>300 km):** En la selva baja (Ucayali, Madre de Dios); casi no causan daño en superficie porque su energía se dispersa antes de llegar arriba.

---

## 2. El Catálogo del IGP y el Fenómeno de Completitud Instrumental

Tu sistema se conecta al catálogo oficial del **CENSIS (Centro Sismológico Nacional del IGP)**. Contiene registros instrumentales desde 1960 hasta hoy.

![Línea de tiempo de sismos](salida/graficos/01_linea_tiempo.png)
*Figura 2: Línea de tiempo de sismos registrados en el Perú (1960–2026). A partir de 2010 la cantidad de eventos registrados sube porque el IGP instaló decenas de nuevas estaciones digitales, no porque la Tierra tiemble más.*

### El problema que resolviste: ¿Por qué no entrenar con sismos de magnitud 3.0 antiguos?
En los años 70, la red del IGP solo tenía unos pocos sismógrafos analógicos y no lograba registrar sismos menores a magnitud 4.5.  
Si entrenas una Inteligencia Artificial con temblores pequeños de esa época, la máquina cree erróneamente que antes "no había réplicas", cuando en verdad los aparatos antiguos no las podían captar.

Tu proyecto solucionó este sesgo histórico fijando la **Magnitud de Completitud en $M \ge 4.0$**, garantizando que el modelo entrene únicamente con datos científicamente confiables.

---

## 3. Las Leyes Físicas que Rigieron tu Código

Tu software no inventa números: implementa las ecuaciones clásicas de la geofísica matemática.

### A. Ley de Gutenberg-Richter (¿Cada cuánto tiembla?)
Descubierta en 1944, demuestra que la relación entre la magnitud y la cantidad de sismos sigue una línea recta en escala logarítmica:

$$\log_{10}(N) = a - b \cdot M$$

En el Perú, el valor del parámetro **b es aproximadamente 1.0**. Esto significa una regla de oro:  
**Por cada grado que sube la magnitud, ocurren 10 veces menos sismos y se libera ~32 veces más energía**.

![Ajuste Gutenberg-Richter](salida/graficos/07_gutenberg_richter.png)
*Figura 3: Ajuste de Gutenberg-Richter nacional generado por `pronostico.py`. Los puntos azules son los datos observados por el IGP y la línea naranja es el ajuste teórico.*

### B. Probabilidades a 7, 30 y 90 Días (Proceso de Poisson)
Como los terremotos principales son independientes entre sí, su ritmo se calcula mediante una distribución de Poisson:

$$P(\text{al menos 1 sismo en tiempo } T) = 1 - e^{-\lambda T}$$

![Probabilidades Poisson](salida/graficos/08_probabilidades.png)
*Figura 4: Probabilidad de sismos en el Perú por horizontes temporales. Un sismo $M \ge 5.0$ tiene más del 94% de probabilidad a 30 días porque ocurre uno cada ~10 días en algún punto del territorio.*

### C. ¿Cómo disminuyen las réplicas con los días? (Ley de Omori-Utsu)
Cuando ocurre un sismo grande, la corteza se acomoda violentamente los primeros días y luego las réplicas van disminuyendo siguiendo una curva hiperbólica:

![Ley de Omori](salida/graficos/03_omori.png)
*Figura 5: Decaimiento temporal de réplicas en secuencias peruanas. La mayor cantidad de réplicas ocurre en las primeras 48 a 72 horas y luego decae de forma predecible.*

### D. La Ley de Båth y el Hallazgo de tu Proyecto
La Ley de Båth indica que **la réplica más fuerte suele ser unos 1.2 grados menor que el sismo principal** ($\Delta M \approx 1.2$).

En el código original daba un promedio de 0.38, lo que parecía un error. Al auditarlo, demostraste que en sismos grandes ($M \ge 6.5$) la mediana peruana es **exactamente 1.20** y el promedio es **1.23**.

![Ley de Bath](salida/graficos/04_bath.png)
*Figura 6: Distribución de la Ley de Båth desglosada por tramos de magnitud. En verde, los terremotos $M \ge 6.5$ coinciden exactamente con la línea amarilla teórica de 1.20 grados.*

---

## 4. Inteligencia Artificial: La Arquitectura en 2 Etapas (Hurdle Model)

La mayoría de los sismos no generan réplicas registradas (tienen 0 réplicas). Si intentas predecir directamente con una regresión lineal común, el modelo falla.  
Por eso implementaste un **Modelo Hurdle en 2 Etapas**:

1. **Etapa 1 (Clasificador):** ¿Habrá réplicas importantes ($M \ge 4.0$)? Sí o No. (Alcanza un **ROC-AUC de 0.85**).
2. **Etapa 2 (Bosque de 300 Árboles):** Si la respuesta es Sí, 300 árboles de decisión calculan cuántas réplicas esperar y la magnitud de la mayor.

![Importancia de variables](salida/graficos/05_importancias.png)
*Figura 7: ¿En qué se fija la IA? La magnitud del sismo principal explica más del 65% del comportamiento, seguida de la tasa histórica local y la distancia a la fosa marina. Se eliminaron la hora y el mes por no tener base física.*

> **💡 ¿Qué son los intervalos P10 y P90?**  
> En lugar de dar un número mágico ("habrá 15 réplicas"), tu IA consulta las estimaciones de los 300 árboles y entrega un rango: *"Se esperan entre 6 (P10) y 24 réplicas (P90), con una mediana más probable de 14"*. Esto es lo que hace un sistema científico profesional.

---

## 5. Validación Temporal: Cero Trampa (Backtesting)

Para demostrar que la IA realmente aprende y no memoriza, hiciste dos pruebas cronológicas estrictas:
* **Examen 80/20:** El modelo entrenó con el 80% más antiguo (1960–2018) y se examinó con el 20% más reciente (2018–2026), logrando un $R^2$ de 0.81 en magnitud de réplicas.
* **Backtesting temporal:** El sistema viajó en el tiempo a 2006, 2011 y 2016, calculó los sismos futuros y acertó dentro de los márgenes reales observados por el IGP.

![Predicción vs Real](salida/graficos/06_prediccion_vs_real.png)
*Figura 8: Validación en holdout 80/20. Los puntos se alinean a la diagonal, demostrando que el error promedio (MAE) es de apenas ±0.21 grados en la réplica máxima.*

---

## 6. El Mapa Regional de Riesgo (Celdas Voronoi)

Para no engañar a la población con círculos arbitrarios sobre las plazas de armas, dividiste el Perú en **17 polígonos de Voronoi** recortados contra la frontera oficial del país. Cada celda representa el área de influencia de cada departamento y su probabilidad mensual de sismo.

![Mapa Voronoi Regional](salida/graficos/09_probabilidades_regionales.png)
*Figura 9: Mapa Voronoi de probabilidad regional agregada a 30 días para sismos $M \ge 5.0$. Las zonas costeras (Lima, Arequipa, Ica, Moquegua, Tacna) presentan los niveles de atención más elevados por su cercanía a la fosa.*

---

## 7. Preguntas Frecuentes para Defender tu Proyecto

| Pregunta que te pueden hacer | Respuesta clara y técnica que debes dar |
| :--- | :--- |
| **¿Tu Inteligencia Artificial predice cuándo va a ocurrir un terremoto?** | *No. Científicamente ningún modelo en el mundo puede predecir el día y la hora exacta de un terremoto. Lo que mi sistema hace es pronóstico estadístico de probabilidad regional agregada (Poisson) y predicción física de réplicas una vez que ocurre un sismo principal.* |
| **¿Por qué eliminaste la hora del día y el mes del año?** | *Porque las placas tectónicas se mueven a kilómetros de profundidad bajo presiones de gigapascales; no dependen de si es medianoche, mediodía o invierno. Incluir hora y mes mete ruido espurio y sobreajuste al modelo.* |
| **¿Por qué tu sistema carga en 0.25 segundos?** | *Porque optimicé el archivo `cerebro.joblib` para guardarse sin compresión gzip innecesaria (mapeo directo en memoria) y la ingesta usa formato columnar Parquet, que es 100 veces más veloz que leer el Excel del IGP.* |
| **¿Qué significa la paleta Okabe-Ito del mapa?** | *Es una paleta de 3 colores universales recomendada para accesibilidad científica: bermellón para sismos superficiales, celeste para intermedios y ámbar para profundos. Permite que personas con daltonismo distingan las profundidades con total claridad.* |

---
*Manual Técnico Ilustrado · Agente Sísmico del Perú · 2026*
