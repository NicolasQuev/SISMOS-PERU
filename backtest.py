"""Backtest del pronostico sismico: validacion contra el pasado real.

Entrena la ley de Gutenberg-Richter SOLO con los sismos anteriores a la
fecha de corte y compara lo que el modelo predice para el periodo posterior
con lo que realmente ocurrio segun el catalogo del IGP. Si lo predicho y lo
ocurrido coinciden, el pronostico queda validado con datos que el modelo
nunca vio.
"""
import sys

from agente_sismico import pronostico
from agente_sismico.accion import guardar_texto
from agente_sismico.percepcion import sensor_instrumental
from agente_sismico.razonamiento import declustering_gardner_knopoff

CORTES = ["2006-01-01", "2011-01-01", "2016-01-01"]


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    print("Preparando catalogo etiquetado (declustering)...")
    catalogo = sensor_instrumental(
        "datos-sismicos_Instrumental_1960-01-01_2026-08-30.xlsx"
    )
    etiquetado = declustering_gardner_knopoff(catalogo)

    lineas = [
        "BACKTEST DEL PRONOSTICO SISMICO (validacion contra el pasado real)",
        "==================================================================",
        "Metodo: se entrena Gutenberg-Richter solo con sismos anteriores al",
        "corte, se predice el periodo posterior y se compara con lo ocurrido.",
        "",
    ]
    for corte in CORTES:
        resultado = pronostico.verificar_pronostico(etiquetado, corte)
        if resultado is None:
            lineas.append(f"Corte {corte}: datos insuficientes.")
            continue
        lineas.append(
            f"Corte {corte}: entrenado con {resultado['anos_pasado']:.0f} anos "
            f"({resultado['n_pasado']} principales), predice "
            f"{resultado['anos_futuro']:.1f} anos posteriores (b = {resultado['b']:.2f})"
        )
        lineas.append(
            f"  {'Umbral':>8} | {'Predicho':>9} | {'Ocurrido':>9} | {'P(>=1)':>7} | Resultado"
        )
        aciertos = 0
        for r in resultado["resultados"]:
            dif = r["real"] / r["esperado"] if r["esperado"] > 0 else float("nan")
            dentro = 0.5 <= dif <= 2.0
            aciertos += dentro
            veredicto = "CONSISTENTE" if dentro else "desviado"
            lineas.append(
                f"  M>={r['umbral']:<5} | {r['esperado']:9.1f} | {r['real']:9d} | "
                f"{r['prob_al_menos_uno'] * 100:6.0f}% | {veredicto} "
                f"(real/predicho = {dif:.2f})"
            )
        lineas.append(
            f"  Balance del corte: {aciertos} de {len(resultado['resultados'])} "
            "umbrales consistentes (dentro del factor 0.5-2.0)"
        )
        lineas.append("")

    texto = "\n".join(lineas)
    print(texto)
    guardar_texto(texto, "salida/backtest_pronostico.txt")


if __name__ == "__main__":
    main()
