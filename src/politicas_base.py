"""
Politicas de los dos agentes de referencia (baselines, §4 punto 2 del enunciado).

Una politica es la regla que decide que accion tomar en cada estado.
Las dos reciben lo mismo (el estado y el entorno) para poder usarlas igual.
"""


def politica_aleatoria(estado, env):
    """Elige una accion al azar (0, 1 o 2) sin mirar el estado."""
    return env.action_space.sample()


def politica_heuristica(estado, env=None):
    """Regla hecha a mano: acelerar en el sentido en que se mueve el coche,
    como cuando se empuja un columpio. Asi el coche gana impulso en cada vaiven."""
    velocidad = estado[1]
    if velocidad < 0:
        return 0  # se mueve hacia la izquierda -> acelerar hacia la izquierda
    else:
        return 2  # se mueve hacia la derecha (o esta parado) -> acelerar hacia la derecha
