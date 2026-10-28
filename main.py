"""Punto de entrada del Agente Sismico de Prediccion de Replica (Peru).

Un solo flujo completo en cada ejecucion:

1. INICIAR        : carga el cerebro aprendido (o lo entrena desde cero con los
                    catalogos oficiales IGP/CENSIS).
2. EN VIVO        : consulta el portal oficial del IGP (exclusivamente Peru),
                    clasifica cada evento nuevo (principal = alerta, replica =
                    aviso), genera el reporte y aprende de lo nuevo.
3. ACTUAR         : refresca reportes CSV y todos los graficos con el
                    conocimiento actualizado.
4. RETROALIMENTAR : guarda las metricas de desempeno del agente.

Resultado principal para el usuario: salida/reporte_en_vivo.txt
"""
from __future__ import annotations

import sys

from agente_sismico import AgenteSismico, config


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    agente = AgenteSismico(
        ruta_instrumental=str(config.RUTA_INSTRUMENTAL),
        ruta_historico=str(config.RUTA_HISTORICO),
        carpeta_salida=str(config.CARPETA_SALIDA),
    )
    agente.iniciar()
    agente.modo_en_vivo(reentrenar=True)
    agente.actuar()
    agente.retroalimentar()
    print()
    print(f"Todo listo. Revisa: {config.RUTA_REPORTE_VIVO}")


if __name__ == "__main__":
    main()
