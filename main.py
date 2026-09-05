"""Punto de entrada del Agente Sismico de Prediccion de Replica (Peru).

Un solo flujo completo en cada ejecucion:

1. INICIAR    : carga el cerebro aprendido (o lo entrena desde cero con los
                catalogos oficiales IGP/CENSIS).
2. EN VIVO    : consulta el portal oficial del IGP (exclusivamente Peru),
                clasifica cada evento nuevo (principal = alerta, replica =
                aviso), genera el reporte y aprende de lo nuevo.
3. ACTUAR     : refresca reportes CSV y todos los graficos con el
                conocimiento actualizado.
4. RETROALIMENTAR : guarda las metricas de desempeno del agente.

Resultado principal para el usuario: salida/reporte_en_vivo.txt
"""
import sys

from agente_sismico import AgenteSismico


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    agente = AgenteSismico(
        ruta_instrumental="datos-sismicos_Instrumental_1960-01-01_2026-08-30.xlsx",
        ruta_historico="datos-sismicos_Historico_1471-01-01_1959-12-31.xlsx",
        carpeta_salida="salida",
    )
    agente.iniciar()
    agente.modo_en_vivo()
    agente.actuar()
    agente.retroalimentar()
    print()
    print("Todo listo. Revisa: salida\\reporte_en_vivo.txt")


if __name__ == "__main__":
    main()
