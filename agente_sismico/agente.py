"""Agente sismico inteligente: ciclo completo percibir -> memoria -> razonar -> actuar -> retroalimentar.

Arquitectura: Entorno (catalogos IGP/CENSIS) -> Percepcion (sensores) ->
Memoria (estado interno persistente) -> Razonamiento/Decision (declustering,
leyes empiricas y ML) -> Accion (alertas y reportes) -> Retroalimentacion
(metricas que validan y recalibran el aprendizaje).

El modo en vivo conecta el sensor al portal oficial del IGP/CENSIS
(ultimosismo.igp.gob.pe), filtrado exclusivamente al territorio peruano.
Con aprendizaje continuo: si el IGP publica eventos nuevos, el agente
re-etiqueta y re-entrena su cerebro con ellos; el cerebro entrenado se
persiste en disco para que las corridas sin novedades tarden segundos.
El reporte en vivo esta escrito para personas: resumen rapido, nombres de
zonas, tablas compactas y cajas de detalle solo para las alertas de riesgo.
"""
from __future__ import annotations

import datetime
import json
import os

import joblib
import pandas as pd

from . import accion
from . import historial
from . import pronostico
from . import regiones
from .memoria import MemoriaSismica
from .percepcion import sensor_historico, sensor_instrumental, sensor_igp_en_vivo
from .razonamiento import (
    ModeloPredictor,
    ajustes_omori_secuencias,
    construir_secuencias,
    declustering_gardner_knopoff,
    distancia_haversine,
    nivel_riesgo,
)
from .zonas import nombre_zona


class AgenteSismico:
    """Agente de prediccion y priorizacion post-sismico para todo el Peru."""

    def __init__(
        self,
        ruta_instrumental: str,
        ruta_historico: str | None = None,
        carpeta_salida: str = "salida",
        magnitud_minima: float = 3.0,
    ):
        self.ruta_instrumental = ruta_instrumental
        self.ruta_historico = ruta_historico
        self.carpeta_salida = carpeta_salida
        self.magnitud_minima = magnitud_minima
        self.memoria = MemoriaSismica()
        self.modelo = ModeloPredictor()
        self.ruta_cerebro = os.path.join(carpeta_salida, "modelos", "cerebro.joblib")
        self._reentrenado = False

    def iniciar(self) -> None:
        """Pone al agente listo: carga su cerebro guardado o aprende desde cero."""
        if self.memoria.catalogo_etiquetado is None:
            if not self._cargar_cerebro():
                self.percibir()
                self.razonar()

    def percibir(self) -> None:
        """Percepcion: los sensores leen el entorno y actualizan la memoria."""
        print("[PERCEPCION] Leyendo catalogo instrumental del IGP/CENSIS...")
        self.memoria.catalogo = sensor_instrumental(
            self.ruta_instrumental, magnitud_minima=self.magnitud_minima
        )
        if self.ruta_historico:
            print("[PERCEPCION] Leyendo catalogo historico (contexto)...")
            self.memoria.historico = sensor_historico(self.ruta_historico)
        print(self.memoria.resumen())

    def razonar(self, catalogo_etiquetado: pd.DataFrame | None = None) -> None:
        """Razonamiento y decision: detecta secuencias, aprende patrones y entrena modelos.

        Si se entrega un catalogo ya etiquetado (modo en vivo con eventos nuevos),
        aprende directamente de el; si no, etiqueta el catalogo offline con el
        declustering. Al terminar persiste el cerebro en disco.
        """
        self._reentrenado = True
        if catalogo_etiquetado is None:
            print("[RAZONAMIENTO] Fase 2: declustering Gardner-Knopoff (puede tardar)...")
            catalogo_etiquetado = declustering_gardner_knopoff(self.memoria.catalogo)
        self.memoria.catalogo_etiquetado = catalogo_etiquetado.reset_index(drop=True)
        etiquetado = self.memoria.catalogo_etiquetado
        roles = etiquetado["rol"].value_counts()
        print(
            f"[RAZONAMIENTO] Detectados {roles.get('principal', 0)} principales y "
            f"{roles.get('replica', 0)} replicas"
        )
        self.memoria.secuencias = construir_secuencias(etiquetado)
        con_replicas = (self.memoria.secuencias["n_replicas"] > 0).sum()
        print(f"[RAZONAMIENTO] Secuencias con replicas: {con_replicas}")

        print("[RAZONAMIENTO] Fase 3a: ajustando leyes de Omori y Bath...")
        self.memoria.ajustes_omori = ajustes_omori_secuencias(etiquetado, self.memoria.secuencias)
        deltas = self.memoria.secuencias["delta_bath"].dropna()
        self.memoria.delta_bath_medio = float(deltas.mean())
        p_promedio = (
            sum(a["p"] for a in self.memoria.ajustes_omori) / len(self.memoria.ajustes_omori)
            if self.memoria.ajustes_omori
            else float("nan")
        )
        print(
            f"[RAZONAMIENTO] Omori ajustado a {len(self.memoria.ajustes_omori)} secuencias "
            f"(p promedio = {p_promedio:.2f}); Bath delta M medio = "
            f"{self.memoria.delta_bath_medio:.2f}"
        )

        print("[RAZONAMIENTO] Fase 3b: entrenando modelo ML (Random Forest)...")
        metricas = self.modelo.entrenar(self.memoria.secuencias, etiquetado)
        self.memoria.modelos["random_forest"] = self.modelo
        self.memoria.metricas = metricas
        print(
            f"[RAZONAMIENTO] Modelo de produccion reentrenado con "
            f"{metricas['n_entrenamiento']} secuencias; evaluado walk-forward con "
            f"{metricas['conteo']['n_prueba']} secuencias de prueba (2006-2026)"
        )

        print("[RAZONAMIENTO] Fase 3c: pronostico estadistico (Gutenberg-Richter)...")
        self.memoria.pronostico = pronostico.calcular_pronostico(etiquetado)
        if self.memoria.historico is not None:
            print("[RAZONAMIENTO] Fase 3d: pronostico regional (zonas por ciudad)...")
            self.memoria.pronostico_regional = regiones.calcular_pronostico_regionales(
                etiquetado, self.memoria.historico
            )
        self._guardar_cerebro()

    def actuar(self) -> None:
        """Accion: reportes CSV y graficos del reporte visual."""
        print("[ACCION] Generando reportes y graficos...")
        carpeta = self.carpeta_salida
        carpeta_graficos = os.path.join(carpeta, "graficos")
        os.makedirs(carpeta_graficos, exist_ok=True)

        accion.generar_reporte_catalogo(
            self.memoria.catalogo_etiquetado,
            os.path.join(carpeta, "catalogo_etiquetado.csv"),
        )
        accion.generar_reporte_secuencias(
            self.memoria.secuencias,
            os.path.join(carpeta, "secuencias_principales.csv"),
        )
        accion.grafico_linea_tiempo(
            self.memoria.catalogo_etiquetado,
            os.path.join(carpeta_graficos, "01_linea_tiempo.png"),
        )
        accion.grafico_mapa(
            self.memoria.catalogo_etiquetado,
            os.path.join(carpeta_graficos, "02_mapa_clusters.png"),
            historico=self.memoria.historico,
        )
        accion.grafico_omori(
            self.memoria.ajustes_omori,
            os.path.join(carpeta_graficos, "03_omori.png"),
        )
        accion.grafico_bath(
            self.memoria.secuencias,
            os.path.join(carpeta_graficos, "04_bath.png"),
        )
        accion.grafico_importancias(
            self.memoria.metricas,
            os.path.join(carpeta_graficos, "05_importancias.png"),
        )
        accion.grafico_prediccion_vs_real(
            self.modelo.evaluacion,
            os.path.join(carpeta_graficos, "06_prediccion_vs_real.png"),
        )
        if self.memoria.pronostico:
            accion.grafico_gutenberg_richter(
                self.memoria.catalogo_etiquetado,
                self.memoria.pronostico,
                os.path.join(carpeta_graficos, "07_gutenberg_richter.png"),
            )
            accion.grafico_probabilidades(
                self.memoria.pronostico,
                os.path.join(carpeta_graficos, "08_probabilidades.png"),
            )
        if self.memoria.pronostico_regional:
            accion.grafico_probabilidades_regionales(
                self.memoria.pronostico_regional,
                os.path.join(carpeta_graficos, "09_probabilidades_regionales.png"),
            )
        print(f"[ACCION] Salidas en: {os.path.abspath(carpeta)}")

    def retroalimentar(self) -> None:
        """Retroalimentacion: las metricas cierran el ciclo y quedan en memoria."""
        m = self.memoria.metricas
        conteo = m.get("conteo", {})
        magnitud = m.get("magnitud", {})
        lineas = [
            "RESUMEN DE DESEMPENO DEL AGENTE SISMICO",
            "=======================================",
            self.memoria.resumen(),
            "",
            f"Secuencias Omori ajustadas : {len(self.memoria.ajustes_omori)}",
            "",
            "Modelo ML - numero de replicas (validacion walk-forward 2006-2026):",
            f"  MAE       = {conteo.get('mae', float('nan')):.2f}",
            f"  MAE (log) = {conteo.get('mae_log', float('nan')):.2f}",
            f"  RMSE      = {conteo.get('rmse', float('nan')):.2f}",
            f"  R2        = {conteo.get('r2', float('nan')):.3f}",
        ]
        if "baseline_mae" in conteo:
            lineas.append(
                f"  Baseline  = {conteo['baseline_mae']:.2f} (predecir el promedio; "
                f"R2 = {conteo['baseline_r2']:.3f})"
            )
        lineas.extend(
            [
                "",
                "Modelo ML - magnitud maxima de replica (validacion walk-forward 2006-2026):",
                f"  MAE  = {magnitud.get('mae', float('nan')):.2f}",
                f"  RMSE = {magnitud.get('rmse', float('nan')):.2f}",
                f"  R2   = {magnitud.get('r2', float('nan')):.3f}",
            ]
        )
        if "baseline_mae" in magnitud:
            lineas.append(
                f"  Baseline = {magnitud['baseline_mae']:.2f} "
                f"(predecir el promedio; R2 = {magnitud['baseline_r2']:.3f})"
            )

        holdout = m.get("holdout_80_20")
        if holdout:
            h_conteo = holdout.get("conteo", {})
            h_mag = holdout.get("magnitud", {})
            lineas.extend(
                [
                    "",
                    f"ESTANDAR 80% TRAIN / 20% TEST CRONOLOGICO (Corte: {holdout.get('fecha_corte')}):",
                    f"  Secuencias Train (1960-{holdout.get('fecha_corte', '')[:4]}): {holdout.get('n_entrenamiento')} "
                    f"({holdout.get('n_entrenamiento_completas')} completadas)",
                    f"  Secuencias Test  (Holdout final): {holdout.get('n_prueba')}",
                    f"  Conteo Replicas : MAE = {h_conteo.get('mae', float('nan')):.2f} | R2 = {h_conteo.get('r2', float('nan')):.3f} "
                    f"(Baseline MAE = {h_conteo.get('baseline_mae', float('nan')):.2f})",
                    f"  Magnitud Maxima : MAE = {h_mag.get('mae', float('nan')):.2f} | R2 = {h_mag.get('r2', float('nan')):.3f} "
                    f"(Baseline MAE = {h_mag.get('baseline_mae', float('nan')):.2f})",
                ]
            )

        censura = m.get("censura")
        if censura:
            lineas.extend(
                [
                    "",
                    "CONTROL DE CENSURA SISMOLOGICA:",
                    f"  Total secuencias en catalogo : {censura.get('total_secuencias')}",
                    f"  Secuencias cerradas/completas: {censura.get('completas')} (entrenamiento valido)",
                    f"  Censuradas a la derecha      : {censura.get('censuradas_derecha')} "
                    "(con ventana Gardner-Knopoff en curso, excluidas para evitar subestimacion)",
                ]
            )

        lineas.extend(
            [
                "",
                "Importancia de variables (conteo):",
            ]
        )
        for nombre, valor in sorted(
            m["importancia_conteo"].items(), key=lambda kv: -kv[1]
        ):
            lineas.append(f"  {nombre:22s} {valor:.3f}")

        entrada = historial.construir_entrada(
            m,
            self.memoria.catalogo_etiquetado,
            self.memoria.delta_bath_medio,
            self._reentrenado,
            pronostico=self.memoria.pronostico,
            regional=self.memoria.pronostico_regional,
        )
        anterior = historial.registrar(
            os.path.join(self.carpeta_salida, "historial_metricas.json"), entrada
        )
        lineas.append("")
        lineas.extend(historial.lineas_diff(anterior, entrada))
        diff_pronostico = historial.lineas_diff_pronostico(anterior, entrada)
        if diff_pronostico:
            lineas.append("")
            lineas.extend(diff_pronostico)

        lineas.append("")
        lineas.append("PRONOSTICO ESTADISTICO DE SISMICIDAD (todo el Peru):")
        lineas.extend(accion.tabla_pronostico(self.memoria.pronostico))
        if self.memoria.pronostico_regional:
            lineas.append("")
            lineas.append("PRONOSTICO REGIONAL (30 dias, circulos por ciudad):")
            lineas.extend(
                accion.tabla_pronostico_regional(
                    self.memoria.pronostico_regional, ventanas=(30,)
                )
            )
        historica = pronostico.estadistica_historica(self.memoria.historico)
        if historica:
            lineas.append("")
            lineas.append(
                f"REGISTRO HISTORICO (desde {historica['desde']}): "
                f"{historica['n']} terremotos de magnitud {historica['umbral']} o mas en "
                f"{historica['anos']:.0f} anos -> uno cada ~{historica['cada_anos']:.0f} anos."
            )
        texto = "\n".join(lineas)
        ruta = os.path.join(self.carpeta_salida, "metricas_resumen.txt")
        accion.guardar_texto(texto, ruta)
        print("[RETROALIMENTACION] Metricas guardadas en " + ruta)

    def emitir_alerta(self, evento: dict) -> str:
        """Evaluacion individual de un evento concreto: percibir -> decidir -> actuar."""
        diagnostico = self.modelo.predecir(evento)
        nivel = nivel_riesgo(evento["magnitud"], diagnostico["n_replicas_esperadas"])
        texto = accion.emitir_alerta(evento, diagnostico, nivel, modo="EVALUACION INDIVIDUAL")
        ruta = os.path.join(self.carpeta_salida, "alerta_evento.txt")
        accion.guardar_texto(texto, ruta)
        return texto

    def modo_en_vivo(self, dias_atras: int = 90, horas_primera_vez: int = 48) -> str:
        """Ciclo en vivo: consulta al IGP oficial y reporta TODO evento nuevo.

        Diferencia cada evento percibido:
        - Sismo principal nuevo -> alerta de riesgo con predicciones.
        - Replica nueva -> linea compacta indicando a que secuencia pertenece.

        Aprendizaje continuo: si el IGP trae eventos nuevos, el cerebro se
        re-etiqueta y re-entrena con ellos; si no, se reutiliza el cerebro
        persistido en disco y la corrida toma segundos.

        Todo queda en un unico archivo escrito para personas:
        salida/reporte_en_vivo.txt.
        """
        self.iniciar()
        if self.memoria.historico is None and self.ruta_historico:
            print("[PERCEPCION] Leyendo registro historico (1471-1959)...")
            try:
                self.memoria.historico = sensor_historico(self.ruta_historico)
            except Exception as error:
                print(f"[PERCEPCION] Historico no disponible: {error}")

        print("[VIVO] Consultando el portal oficial del IGP/CENSIS...")
        vivo = sensor_igp_en_vivo(
            dias_atras=dias_atras,
            magnitud_minima=self.magnitud_minima,
            carpeta_respaldo=os.path.join(self.carpeta_salida, "datos_vivo"),
        )

        estado = self._leer_estado_vivo()
        etiquetado = self.memoria.catalogo_etiquetado.reset_index(drop=True)
        cuerpo_cerebro = "sin cambios desde la ultima consulta"

        if vivo.empty:
            print("[VIVO] Sin respuesta del IGP; se usa el cerebro guardado")
            candidatos = pd.DataFrame()
        else:
            print(f"[VIVO] {len(vivo)} eventos recientes percibidos del catalogo oficial")
            claves = ["datetime_utc", "latitud", "longitud", "magnitud"]
            marca = pd.concat(
                [etiquetado[claves], vivo[claves]], keys=["memoria", "vivo"]
            ).duplicated(keep="first")
            nuevos = vivo[(~marca.loc["vivo"]).to_numpy()]
            print(f"[VIVO] {len(nuevos)} evento(s) genuinamente nuevo(s) para el cerebro")

            if len(nuevos) > 0:
                print("[VIVO] Aprendizaje continuo: re-etiquetando y re-entrenando...")
                base = etiquetado.drop(columns=["rol", "principal_idx"])
                combinado = pd.concat([base, nuevos], ignore_index=True)
                combinado = combinado.drop_duplicates(subset=claves)
                combinado = combinado.sort_values("datetime_utc").reset_index(drop=True)
                etiquetado = declustering_gardner_knopoff(combinado)
                self.razonar(catalogo_etiquetado=etiquetado)
                etiquetado = self.memoria.catalogo_etiquetado.reset_index(drop=True)
                cuerpo_cerebro = f"actualizado con {len(nuevos)} evento(s) nuevo(s) del IGP"
            else:
                print("[VIVO] Sin eventos nuevos: cerebro reutilizado (corrida rapida)")

            ultimo = estado.get("ultimo_procesado")
            if ultimo:
                candidatos = etiquetado[etiquetado["datetime_utc"] > pd.Timestamp(ultimo)]
            else:
                limite = pd.Timestamp.now(tz="UTC").tz_localize(None) - pd.Timedelta(
                    hours=horas_primera_vez
                )
                candidatos = etiquetado[etiquetado["datetime_utc"] >= limite]
            candidatos = candidatos.reset_index(drop=True)

        print(f"[VIVO] {len(candidatos)} evento(s) nuevo(s) por evaluar")

        replicas_por_principal = (
            etiquetado[etiquetado["rol"] == "replica"]
            .groupby("principal_idx")
            .size()
        )
        lineas_nuevos = []
        cajas_riesgo = []
        n_replicas_nuevas = 0
        for fila in candidatos.itertuples():
            if fila.rol == "principal":
                evento = {
                    "datetime_utc": fila.datetime_utc,
                    "magnitud": float(fila.magnitud),
                    "latitud": float(fila.latitud),
                    "longitud": float(fila.longitud),
                    "profundidad_km": float(fila.profundidad_km),
                }
                diagnostico = self.modelo.predecir(evento)
                nivel = nivel_riesgo(
                    evento["magnitud"], diagnostico["n_replicas_esperadas"]
                )
                cajas_riesgo.append(
                    accion.emitir_alerta(
                        evento,
                        diagnostico,
                        nivel,
                        modo="EN VIVO (fuente oficial IGP/CENSIS)",
                    )
                )
                lineas_nuevos.append(
                    accion.linea_evento(
                        fila.datetime_utc,
                        fila.magnitud,
                        fila.latitud,
                        fila.longitud,
                        "SISMO PRINCIPAL (abre secuencia propia)",
                    )
                )
            else:
                principal = etiquetado.loc[fila.principal_idx]
                distancia = distancia_haversine(
                    principal["latitud"],
                    principal["longitud"],
                    fila.latitud,
                    fila.longitud,
                )
                zona_principal = nombre_zona(
                    principal["latitud"], principal["longitud"]
                )
                detalle = (
                    f"REPLICA del M{principal['magnitud']:.1f} {zona_principal} "
                    f"(a {distancia:.0f} km)"
                )
                lineas_nuevos.append(
                    accion.linea_evento(
                        fila.datetime_utc,
                        fila.magnitud,
                        fila.latitud,
                        fila.longitud,
                        detalle,
                    )
                )
                n_replicas_nuevas += 1

        if lineas_nuevos:
            self._guardar_estado_vivo(
                str(candidatos["datetime_utc"].max().isoformat()),
                len(cajas_riesgo),
                n_replicas_nuevas,
            )
            print(
                f"[VIVO] {len(cajas_riesgo)} alerta(s) de principal y "
                f"{n_replicas_nuevas} replica(s) detectada(s)"
            )
        else:
            self._guardar_estado_vivo(estado.get("ultimo_procesado"), 0, 0)
            print("[VIVO] Sin eventos nuevos desde la ultima consulta")

        ahora_peru = (
            pd.Timestamp.now(tz="UTC")
            .tz_convert("America/Lima")
            .tz_localize(None)
            .strftime("%d/%m/%Y %H:%M")
        )
        ruta_mapa = self._mapa_vivo(etiquetado)
        pron = pronostico.calcular_pronostico(etiquetado)
        self.memoria.pronostico = pron
        pron_reg = []
        if self.memoria.historico is not None:
            print("[VIVO] Calculando pronostico regional por ciudades...")
            pron_reg = regiones.calcular_pronostico_regionales(
                etiquetado, self.memoria.historico
            )
            self.memoria.pronostico_regional = pron_reg
        self._graficos_pronostico(etiquetado, pron, pron_reg)

        texto = self._construir_reporte(
            ahora_peru,
            candidatos,
            lineas_nuevos,
            cajas_riesgo,
            n_replicas_nuevas,
            pron,
            pron_reg,
            etiquetado,
            cuerpo_cerebro,
            ruta_mapa,
        )
        accion.guardar_texto(
            texto, os.path.join(self.carpeta_salida, "reporte_en_vivo.txt")
        )
        return texto

    def _construir_reporte(
        self,
        ahora_peru: str,
        candidatos: pd.DataFrame,
        lineas_nuevos: list,
        cajas_riesgo: list,
        n_replicas_nuevas: int,
        pron: dict,
        pron_reg: list,
        etiquetado: pd.DataFrame,
        cuerpo_cerebro: str,
        ruta_mapa: str | None,
    ) -> str:
        """Arma el reporte unico, escrito para personas: resumen, tablas y alertas."""
        lineas = [
            "============================================================",
            "   REPORTE EN VIVO - AGENTE SISMICO DEL PERU",
            f"   Consulta: {ahora_peru} (hora Peru) | Fuente: IGP-CENSIS",
            "============================================================",
            "",
            "RESUMEN RAPIDO",
            "--------------",
        ]

        if candidatos.empty:
            lineas.append("  Eventos nuevos        : ninguno desde la ultima consulta")
        else:
            n_principales = int((candidatos["rol"] == "principal").sum())
            n_replicas = len(candidatos) - n_principales
            partes = []
            if n_principales:
                partes.append(f"{n_principales} principal(es)")
            if n_replicas:
                partes.append(f"{n_replicas} replica(s)")
            lineas.append(
                f"  Eventos nuevos        : {len(candidatos)} ({', '.join(partes)})"
            )

        if cajas_riesgo:
            lineas.append(
                f"  Alertas de riesgo     : {len(cajas_riesgo)} - VER SECCION DE ALERTAS"
            )
        else:
            lineas.append("  Alertas de riesgo     : NINGUNA")

        activas = self._secuencias_activas(etiquetado)
        if activas and not activas[0].startswith("("):
            lineas.append(f"  Secuencia mas activa  : {activas[0]}")
        else:
            lineas.append("  Secuencia mas activa  : ninguna en los ultimos 30 dias")

        if pron:
            p5 = pron["probabilidades"][5.0][30] * 100
            p6 = pron["probabilidades"][6.0][30] * 100
            lineas.append(
                f"  Pronostico 30 dias    : {p5:.0f}% de un M>=5.0 | {p6:.0f}% de un M>=6.0"
            )

        if pron_reg and pron_reg[0]["probabilidades"].get(5.0):
            mejor = pron_reg[0]
            lineas.append(
                f"  Zona mas propensa     : {mejor['zona']} "
                f"({mejor['probabilidades'][5.0][30] * 100:.0f}% de un M>=5.0 en 30 dias)"
            )

        lineas.extend(
            [
                "",
                "QUE PASO DESDE LA ULTIMA CONSULTA",
                "---------------------------------",
            ]
        )
        lineas.extend(lineas_nuevos if lineas_nuevos else ["(nada nuevo)"])

        if cajas_riesgo:
            lineas.extend(
                [
                    "",
                    "ALERTAS DE RIESGO (sismos principales nuevos)",
                    "---------------------------------------------",
                ]
            )
            lineas.extend(cajas_riesgo)

        lineas.extend(
            [
                "",
                "PRONOSTICO PARA TODO EL PERU (probabilidad de al menos un sismo)",
                "----------------------------------------------------------------",
            ]
        )
        lineas.extend(accion.tabla_pronostico(pron))

        if pron_reg:
            lineas.extend(
                [
                    "",
                    "PRONOSTICO POR REGIONES (probabilidad de al menos un sismo)",
                    "-----------------------------------------------------------",
                ]
            )
            lineas.extend(accion.tabla_pronostico_regional(pron_reg))

        historica = pronostico.estadistica_historica(self.memoria.historico)
        if historica:
            lineas.append("")
            lineas.append(
                f"Historia del Peru (desde {historica['desde']}): "
                f"{historica['n']} terremotos de magnitud {historica['umbral']} o mas en "
                f"{historica['anos']:.0f} anos -> uno cada ~{historica['cada_anos']:.0f} anos."
            )

        lineas.extend(
            [
                "",
                "SECUENCIAS ACTIVAS (con replicas en los ultimos 30 dias)",
                "--------------------------------------------------------",
            ]
        )
        lineas.extend(activas)

        lineas.extend(
            [
                "",
                "ULTIMOS 20 EVENTOS DEL PERU (clasificados por el agente)",
                "--------------------------------------------------------",
            ]
        )
        lineas.extend(self._historial_reciente(etiquetado, cantidad=20))

        lineas.append("")
        if ruta_mapa:
            lineas.append(
                "Graficos: salida/graficos/mapa_vivo.png, "
                "07_gutenberg_richter.png, 08_probabilidades.png, "
                "09_probabilidades_regionales.png"
            )
        lineas.append(f"Nota tecnica: cerebro {cuerpo_cerebro}.")
        return "\n".join(lineas)

    def _historial_reciente(self, etiquetado: pd.DataFrame, cantidad: int = 20) -> list:
        """Ultimos eventos del catalogo combinado con su clasificacion legible."""
        replicas_por_principal = (
            etiquetado[etiquetado["rol"] == "replica"]
            .groupby("principal_idx")
            .size()
        )
        lineas = []
        recientes = etiquetado.tail(cantidad).iloc[::-1]
        for fila in recientes.itertuples():
            if fila.rol == "principal":
                n = int(replicas_por_principal.get(fila.principal_idx, 0))
                detalle = f"PRINCIPAL (su secuencia lleva {n} replicas)"
            else:
                principal = etiquetado.loc[fila.principal_idx]
                distancia = distancia_haversine(
                    principal["latitud"],
                    principal["longitud"],
                    fila.latitud,
                    fila.longitud,
                )
                zona_principal = nombre_zona(
                    principal["latitud"], principal["longitud"]
                )
                detalle = (
                    f"REPLICA del M{principal['magnitud']:.1f} {zona_principal} "
                    f"(a {distancia:.0f} km)"
                )
            lineas.append(
                accion.linea_evento(
                    fila.datetime_utc,
                    fila.magnitud,
                    fila.latitud,
                    fila.longitud,
                    detalle,
                )
            )
        return lineas

    def _secuencias_activas(
        self, etiquetado: pd.DataFrame, dias_recientes: int = 30, cantidad: int = 5
    ) -> list:
        """Top de secuencias con actividad de replicas reciente."""
        replicas = etiquetado[etiquetado["rol"] == "replica"]
        if replicas.empty:
            return ["(sin replicas registradas)"]
        estadisticas = replicas.groupby("principal_idx").agg(
            ultima=("datetime_utc", "max"),
            total=("datetime_utc", "size"),
        )
        limite = etiquetado["datetime_utc"].max() - pd.Timedelta(days=dias_recientes)
        activas = (
            estadisticas[estadisticas["ultima"] >= limite]
            .sort_values("ultima", ascending=False)
            .head(cantidad)
        )
        lineas = []
        for indice, fila in activas.iterrows():
            principal = etiquetado.loc[indice]
            zona = nombre_zona(principal["latitud"], principal["longitud"])
            fecha_principal = accion.a_hora_peru(
                principal["datetime_utc"]
            ).strftime("%d/%m")
            lineas.append(
                f"M{principal['magnitud']:.1f} {zona} ({fecha_principal}) | "
                f"{int(fila['total'])} replicas | ultima: "
                f"{accion.tiempo_relativo(fila['ultima'])}"
            )
        if not lineas:
            return [
                "(sin secuencias con actividad de replicas en los ultimos 30 dias)"
            ]
        return lineas

    def _mapa_vivo(self, etiquetado: pd.DataFrame, dias: int = 90) -> str | None:
        """Genera el mapa de los ultimos dias clasificados; devuelve la ruta o None."""
        try:
            limite = etiquetado["datetime_utc"].max() - pd.Timedelta(days=dias)
            ventana = etiquetado[etiquetado["datetime_utc"] >= limite]
            carpeta_graficos = os.path.join(self.carpeta_salida, "graficos")
            os.makedirs(carpeta_graficos, exist_ok=True)
            ruta = os.path.join(carpeta_graficos, "mapa_vivo.png")
            accion.grafico_mapa(
                ventana,
                ruta,
                subtitulo=(
                    f"Sismos de los ultimos {dias} dias, clasificados por el agente: "
                    "el tamano del punto es la magnitud."
                ),
            )
            return ruta
        except Exception as error:
            print(f"[VIVO] No se pudo generar el mapa en vivo: {error}")
            return None

    def _graficos_pronostico(
        self, etiquetado: pd.DataFrame, pron: dict, pron_reg: list | None = None
    ) -> None:
        """Genera las graficas del pronostico en el modo en vivo (silencioso si falla)."""
        if not pron:
            return
        try:
            carpeta_graficos = os.path.join(self.carpeta_salida, "graficos")
            os.makedirs(carpeta_graficos, exist_ok=True)
            accion.grafico_gutenberg_richter(
                etiquetado, pron, os.path.join(carpeta_graficos, "07_gutenberg_richter.png")
            )
            accion.grafico_probabilidades(
                pron, os.path.join(carpeta_graficos, "08_probabilidades.png")
            )
            if pron_reg:
                accion.grafico_probabilidades_regionales(
                    pron_reg,
                    os.path.join(carpeta_graficos, "09_probabilidades_regionales.png"),
                )
        except Exception as error:
            print(f"[VIVO] No se pudieron generar las graficas del pronostico: {error}")

    def _guardar_cerebro(self) -> None:
        """Persiste el cerebro aprendido: catalogo etiquetado + modelos + metricas."""
        paquete = {
            "catalogo_etiquetado": self.memoria.catalogo_etiquetado,
            "secuencias": self.memoria.secuencias,
            "modelo": self.modelo,
            "metricas": self.memoria.metricas,
            "delta_bath_medio": self.memoria.delta_bath_medio,
            "ajustes_omori": self.memoria.ajustes_omori,
            "pronostico": self.memoria.pronostico,
            "pronostico_regional": self.memoria.pronostico_regional,
            "creado": datetime.datetime.now().isoformat(timespec="seconds"),
        }
        os.makedirs(os.path.dirname(self.ruta_cerebro), exist_ok=True)
        joblib.dump(paquete, self.ruta_cerebro, compress=3)
        print(f"[MEMORIA] Cerebro persistido en {self.ruta_cerebro}")

    def _cargar_cerebro(self) -> bool:
        """Carga el cerebro persistido. Devuelve True si la carga fue exitosa."""
        if not os.path.exists(self.ruta_cerebro):
            return False
        try:
            paquete = joblib.load(self.ruta_cerebro)
        except Exception as error:
            print(f"[MEMORIA] Cerebro persistido ilegible ({error}); se vuelve a aprender")
            return False
        self.memoria.catalogo_etiquetado = paquete["catalogo_etiquetado"]
        self.memoria.secuencias = paquete["secuencias"]
        self.modelo = paquete["modelo"]
        self.memoria.modelos["random_forest"] = self.modelo
        self.memoria.metricas = paquete["metricas"]
        self.memoria.delta_bath_medio = paquete["delta_bath_medio"]
        self.memoria.ajustes_omori = paquete.get("ajustes_omori", [])
        self.memoria.pronostico = paquete.get("pronostico")
        self.memoria.pronostico_regional = paquete.get("pronostico_regional") or []
        print(f"[MEMORIA] Cerebro cargado desde disco (creado {paquete['creado']})")
        return True

    def _leer_estado_vivo(self) -> dict:
        ruta = os.path.join(self.carpeta_salida, "estado_vivo.json")
        if os.path.exists(ruta):
            with open(ruta, "r", encoding="utf-8") as archivo:
                return json.load(archivo)
        return {}

    def _guardar_estado_vivo(self, ultimo_procesado, alertas_nuevas: int, avisos_nuevos: int) -> None:
        """Retroalimentacion del modo vivo: marca hasta donde ya evaluo el agente."""
        ruta = os.path.join(self.carpeta_salida, "estado_vivo.json")
        estado = self._leer_estado_vivo()
        if ultimo_procesado:
            estado["ultimo_procesado"] = ultimo_procesado
        estado["total_alertas"] = estado.get("total_alertas", 0) + alertas_nuevas
        estado["total_avisos_replicas"] = (
            estado.get("total_avisos_replicas", 0) + avisos_nuevos
        )
        estado["actualizado"] = datetime.datetime.now().isoformat(timespec="seconds")
        with open(ruta, "w", encoding="utf-8") as archivo:
            json.dump(estado, archivo, ensure_ascii=False, indent=2)
