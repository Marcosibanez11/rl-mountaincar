"""
Paso 3: entrenar Q-learning con discretizacion en MountainCar-v0.

Para cada semilla del fichero de configuracion:
  1. entrena el agente,
  2. guarda la curva de aprendizaje y la tabla Q,
  3. evalua la politica final sin explorar (epsilon = 0) en los mismos 100 episodios
     que los baselines (semillas 1000-1099), para que la comparacion sea justa (§6.3).

Uso (desde la carpeta del proyecto, con el entorno activado):
    python src/entrenar_qlearning.py                          -> usa configs/qlearning.yaml
    python src/entrenar_qlearning.py configs/otro.yaml        -> usa otra configuracion
"""
import os
import sys
import time

import gymnasium as gym
import pandas as pd
import yaml

from qlearning import QLearningDiscreto

# 1. Leer la configuracion
fichero_config = sys.argv[1] if len(sys.argv) > 1 else "configs/qlearning.yaml"
with open(fichero_config, encoding="utf-8") as f:
    config = yaml.safe_load(f)

# Los resultados van a una carpeta con el nombre del fichero de configuracion
# (p. ej. configs/qlearning.yaml -> results/qlearning y models/qlearning)
nombre = os.path.splitext(os.path.basename(fichero_config))[0]
carpeta_resultados = os.path.join("results", nombre)
carpeta_modelos = os.path.join("models", nombre)
os.makedirs(carpeta_resultados, exist_ok=True)
os.makedirs(carpeta_modelos, exist_ok=True)

resumen = []
for semilla in config["semillas"]:
    print(f"\n=== Semilla {semilla} ===")
    env = gym.make(config["entorno"])       # para entrenar
    env_eval = gym.make(config["entorno"])  # para evaluar
    agente = QLearningDiscreto(env, env_eval, config, semilla)

    # 2. Entrenar (y medir cuanto tarda: es la metrica de coste del §6.1)
    inicio = time.time()
    curva, curva_eval = agente.entrenar(config["episodios"], config["evaluar_cada"],
                                        config["episodios_eval_rapida"], config["semilla_eval_rapida"])
    segundos = time.time() - inicio

    # 3. Evaluacion final, separada del entrenamiento (§4 punto 5)
    ev = config["evaluacion"]
    evaluacion = pd.DataFrame(agente.evaluar(ev["episodios"], ev["semilla_inicial"]))

    # 4. Guardar resultados en crudo (§7) y la tabla Q entrenada
    pd.DataFrame(curva).to_csv(os.path.join(carpeta_resultados, f"curva_semilla{semilla}.csv"), index=False)
    pd.DataFrame(curva_eval).to_csv(os.path.join(carpeta_resultados, f"curva_eval_semilla{semilla}.csv"), index=False)
    evaluacion.to_csv(os.path.join(carpeta_resultados, f"evaluacion_semilla{semilla}.csv"), index=False)
    agente.guardar(os.path.join(carpeta_modelos, f"qtabla_semilla{semilla}.npy"))

    resumen.append({"semilla": semilla,
                    "retorno_medio": evaluacion["retorno"].mean(),
                    "retorno_std": evaluacion["retorno"].std(),
                    "exito": evaluacion["exito"].mean(),
                    "segundos": round(segundos, 1)})
    print(f"  Evaluacion final: retorno {evaluacion['retorno'].mean():.1f} +- {evaluacion['retorno'].std():.1f}"
          f" | exito {100 * evaluacion['exito'].mean():.0f} % | tiempo {segundos:.0f} s")
    env.close()
    env_eval.close()

# 5. Resumen de todas las semillas
resumen = pd.DataFrame(resumen)
resumen.to_csv(os.path.join(carpeta_resultados, "resumen.csv"), index=False)
print("\n=== Resumen ===")
print(resumen.to_string(index=False))
print(f"\nMedia de las {len(resumen)} semillas: retorno {resumen['retorno_medio'].mean():.1f}"
      f" +- {resumen['retorno_medio'].std():.1f} | exito {100 * resumen['exito'].mean():.0f} %")
