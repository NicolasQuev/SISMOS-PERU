"""Memoria del agente: estado interno que persiste entre percepciones y decisiones.

Guarda el catalogo percibido, las secuencias principal-replica detectadas,
los patrones aprendidos (leyes empiricas y modelos ML) y las metricas de
desempeno. Es la 'libreta de aprendizaje' mencionada en la especificacion
del agente: sin ella el agente no podria comparar un sismo nuevo con el pasado.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd


@dataclass
class MemoriaSismica:
    """Estado interno del agente sismico."""

    catalogo: pd.DataFrame | None = None
    historico: pd.DataFrame | None = None
    catalogo_etiquetado: pd.DataFrame | None = None
    secuencias: pd.DataFrame | None = None
    modelos: dict = field(default_factory=dict)
    ajustes_omori: list = field(default_factory=list)
    delta_bath_medio: float | None = None
    resumen_bath: dict = field(default_factory=dict)
    pronostico: dict | None = None
    pronostico_regional: list = field(default_factory=list)
    metricas: dict = field(default_factory=dict)

    def resumen(self) -> str:
        """Resumen legible del estado interno actual."""
        lineas = []
        if self.catalogo is not None:
            lineas.append(
                f"Catalogo instrumental en memoria: {len(self.catalogo)} eventos "
                f"({self.catalogo['datetime_utc'].min().date()} a "
                f"{self.catalogo['datetime_utc'].max().date()})"
            )
        if self.historico is not None:
            lineas.append(f"Catalogo historico en memoria: {len(self.historico)} eventos")
        if self.catalogo_etiquetado is not None:
            roles = self.catalogo_etiquetado["rol"].value_counts()
            lineas.append(
                f"Eventos etiquetados: {roles.get('principal', 0)} principales, "
                f"{roles.get('replica', 0)} replicas"
            )
        if self.secuencias is not None:
            con_replicas = (self.secuencias["n_replicas"] > 0).sum()
            con_replicas_m4 = (
                (self.secuencias["n_replicas_m4"] > 0).sum()
                if "n_replicas_m4" in self.secuencias.columns
                else con_replicas
            )
            lineas.append(
                f"Secuencias con al menos una replica: {con_replicas} (M>=3.0) | {con_replicas_m4} (Mc>=4.0 homogeneo)"
            )
        if self.resumen_bath:
            m65 = self.resumen_bath.get("mayores_m65", {})
            m50 = self.resumen_bath.get("significativos_m5", {})
            crudo = self.resumen_bath.get("catalogo_crudo_m3", {})
            lineas.append(
                f"Ley de Bath (delta M): M>=6.5 sin truncamiento = {m65.get('media', float('nan')):.2f} "
                f"(mediana {m65.get('mediana', float('nan')):.2f}) | M>=5.0 = {m50.get('media', float('nan')):.2f} | "
                f"catalogo crudo M>=3.0 = {crudo.get('media', float('nan')):.2f}"
            )
        elif self.delta_bath_medio is not None:
            lineas.append(
                f"Ley de Bath observada: delta M medio = {self.delta_bath_medio:.2f}"
            )
        if self.pronostico_regional:
            con_datos = sum(1 for z in self.pronostico_regional if z["probabilidades"])
            lineas.append(f"Pronostico regional: {con_datos} zonas con datos suficientes")
        return "\n".join(lineas)
