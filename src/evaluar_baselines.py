"""
Paso 2 (§4 punto 2 del enunciado): evaluar los dos baselines.

Juega muchos episodios con cada agente de referencia (aleatorio y heuristico),
sin ventana para que vaya rapido, y calcula sus metricas (§6.1):
retorno medio +- desviacion tipica, tasa de exito y pasos medios.
Guarda el resultado de cada episodio en results/baselines.csv (§7).

Uso (desde la carpeta del proyecto, con el entorno activado):
    python src/evaluar_baselines.py
"""
import gymnasium as gym
import pandas as pd
import yaml

from politicas_base import politica_aleatoria, politica_heuristica

# Los agentes que vamos a evaluar: nombre -> politica
AGENTES = {"aleatorio": politica_aleatoria, "heuristico": politica_heuristica}


def jugar_episodio(env, politica, semilla):
    """Juega un episodio completo con una politica y devuelve (retorno, pasos, exito)."""
    estado, info = env.reset(seed=semilla)
    retorno = 0.0
    pasos = 0
    terminado = False
    truncado = False
    while not (terminado or truncado):
        accion = politica(estado, env)
        estado, recompensa, terminado, truncado, info = env.step(accion)
        retorno += recompensa
        pasos += 1
    # Exito = el episodio ha terminado porque el coche ha llegado a la bandera
    return retorno, pasos, terminado


# 1. Leer la configuracion del experimento (§7: los valores no van escritos en el codigo)
with open("configs/baselines.yaml", encoding="utf-8") as f:
    config = yaml.safe_load(f)

# 2. Jugar los episodios de cada agente y apuntar el resultado de cada uno
env = gym.make(config["entorno"])
env.action_space.seed(config["semilla_inicial"])  # semilla para las acciones al azar
filas = []
for nombre, politica in AGENTES.items():
    for i in range(config["episodios"]):
        semilla = config["semilla_inicial"] + i
        retorno, pasos, exito = jugar_episodio(env, politica, semilla)
        filas.append({"agente": nombre, "episodio": i, "semilla": semilla,
                      "retorno": retorno, "pasos": pasos, "exito": exito})
env.close()

# 3. Guardar los resultados en crudo, un episodio por fila (§7)
resultados = pd.DataFrame(filas)
resultados.to_csv("results/baselines.csv", index=False)
print("Resultados guardados en results/baselines.csv")

# 4. Resumen con las metricas de cada agente (§6.1)
print(f"\nEvaluacion de {config['episodios']} episodios por agente:")
for nombre in AGENTES:
    r = resultados[resultados["agente"] == nombre]
    print(f"  {nombre:10s} | retorno {r['retorno'].mean():7.1f} +- {r['retorno'].std():4.1f}"
          f" | exito {100 * r['exito'].mean():5.1f} % | pasos medios {r['pasos'].mean():6.1f}")
