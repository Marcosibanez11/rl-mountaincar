"""
Paso 2: ver el entorno MountainCar-v0 por dentro.

Un agente juega UN episodio. Se abre una ventana con el coche y, en la consola,
se imprime en cada paso lo que pasa en el MDP: estado, accion, recompensa y si
el episodio ha acabado.

Uso (desde la carpeta del proyecto, con el entorno activado):
    python src/ver_entorno.py              -> agente aleatorio
    python src/ver_entorno.py heuristico   -> agente con la regla hecha a mano
"""
import sys

import gymnasium as gym

from politicas_base import politica_aleatoria, politica_heuristica

# Que agente usar. sys.argv es la lista de palabras escritas al ejecutar el script:
# sys.argv[0] es el nombre del script y sys.argv[1], si existe, el agente elegido.
agente = sys.argv[1] if len(sys.argv) > 1 else "aleatorio"


# 1. Crear el entorno. render_mode="human" abre una ventana para ver el coche.
env = gym.make("MountainCar-v0", render_mode="human")

# 2. Empezar un episodio. reset() devuelve el estado inicial (posicion, velocidad)
#    y un diccionario con informacion extra (aqui viene vacio).
#    La semilla hace que el estado inicial sea siempre el mismo.
estado, info = env.reset(seed=0)
env.action_space.seed(0)  # semilla tambien para las acciones al azar
print("Agente:", agente)
print("Estado inicial:", estado)

retorno = 0.0  # suma de todas las recompensas del episodio
paso = 0
terminado = False
truncado = False

# 3. Bucle del episodio: en cada paso el agente elige una accion y el entorno responde.
while not (terminado or truncado):
    if agente == "heuristico":
        accion = politica_heuristica(estado, env)
    else:
        accion = politica_aleatoria(estado, env)  # accion al azar: 0, 1 o 2
    estado, recompensa, terminado, truncado, info = env.step(accion)
    retorno += recompensa
    paso += 1
    print(
        f"Paso {paso:3d} | accion {accion} | posicion {estado[0]:+.3f} | "
        f"velocidad {estado[1]:+.4f} | recompensa {recompensa} | "
        f"terminado {terminado} | truncado {truncado}"
    )

# 4. Resumen del episodio
print("Fin del episodio tras", paso, "pasos. Retorno total:", retorno)
if terminado:
    print("El coche ha llegado a la bandera (episodio terminado).")
else:
    print("Se acabaron los 200 pasos sin llegar (episodio truncado).")

env.close()
