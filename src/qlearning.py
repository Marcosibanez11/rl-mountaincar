"""
Metodo 1 (§4 punto 3 del enunciado): Q-learning con discretizacion del estado.

Adaptado de la clase QLearningD de la practica 2 (parte A, LunarLander), con cuatro cambios:
  1. Semillas fijas para que el entrenamiento sea reproducible (§7).
  2. Los hiperparametros vienen de un fichero YAML (§7).
  3. Si el episodio se TRUNCA (200 pasos sin llegar) se sigue usando max Q(s') en el objetivo;
     solo cuando TERMINA (el coche llega a la bandera) el futuro vale 0.
  4. La tabla Q es un array de N x N casillas x 3 acciones (en lugar de un diccionario),
     porque el estado solo tiene 2 variables y asi se puede dibujar (§6.2 punto 4).
"""
import numpy as np


class QLearningDiscreto:
    def __init__(self, env, env_eval, config, semilla):
        self.env = env            # entorno para entrenar
        self.env_eval = env_eval  # entorno aparte para evaluar, asi evaluar no altera el entrenamiento
        # Hiperparametros (vienen del YAML)
        self.n_casillas = config["n_casillas"]
        self.alpha = config["alpha"]
        self.gamma = config["gamma"]
        self.epsilon_max = config["epsilon_max"]
        self.epsilon_min = config["epsilon_min"]
        self.epsilon_porcentaje = config["epsilon_porcentaje"]
        self.n_acciones = env.action_space.n  # 3 acciones: 0 izquierda, 1 nada, 2 derecha

        # Semilla: generador de numeros aleatorios propio para la exploracion
        self.semilla = semilla
        self.rng = np.random.default_rng(semilla)

        # Bordes de las casillas: dividimos cada variable en N trozos iguales.
        # np.linspace da N+1 bordes; quitamos el primero y el ultimo porque
        # np.digitize solo necesita los bordes interiores.
        bajo = env.observation_space.low     # [-1.2, -0.07]
        alto = env.observation_space.high    # [ 0.6,  0.07]
        self.bordes_posicion = np.linspace(bajo[0], alto[0], self.n_casillas + 1)[1:-1]
        self.bordes_velocidad = np.linspace(bajo[1], alto[1], self.n_casillas + 1)[1:-1]

        # La tabla Q: una fila de 3 notas por casilla, empezando todo en 0
        self.q_tabla = np.zeros((self.n_casillas, self.n_casillas, self.n_acciones))

    def discretizar(self, estado):
        """Convierte el estado continuo (posicion, velocidad) en la casilla (i, j) de la rejilla."""
        i = int(np.digitize(estado[0], self.bordes_posicion))
        j = int(np.digitize(estado[1], self.bordes_velocidad))
        return (i, j)

    def elegir_accion(self, casilla, epsilon):
        """Epsilon-voraz: con probabilidad epsilon explora (accion al azar);
        si no, explota (la accion con la nota Q mas alta)."""
        if self.rng.random() < epsilon:
            return int(self.rng.integers(self.n_acciones))  # explorar
        return int(np.argmax(self.q_tabla[casilla]))       # explotar

    def actualizar(self, casilla, accion, recompensa, casilla_sig, terminado):
        """Regla de Q-learning: Q(s,a) <- Q(s,a) + alpha * [objetivo - Q(s,a)]."""
        if terminado:
            # Ha llegado a la bandera: no hay futuro, el objetivo es solo la recompensa
            objetivo = recompensa
        else:
            # No ha llegado (sigue jugando o se ha truncado): recompensa + lo mejor que queda
            objetivo = recompensa + self.gamma * np.max(self.q_tabla[casilla_sig])
        error = objetivo - self.q_tabla[casilla][accion]
        self.q_tabla[casilla][accion] += self.alpha * error

    def entrenar(self, episodios, evaluar_cada=100, episodios_eval=10, semilla_eval=2000):
        """Entrena durante 'episodios' episodios. Devuelve dos listas de filas:
        - curva: una fila por episodio de entrenamiento (retorno, pasos, exito, epsilon)
        - curva_eval: una fila cada 'evaluar_cada' episodios con la evaluacion voraz rapida
        """
        # Epsilon baja de forma geometrica (como EpsilonGreedyGeom de clase) hasta epsilon_min
        # en el porcentaje de episodios indicado, y despues se queda ahi.
        episodios_objetivo = self.epsilon_porcentaje * episodios
        decaimiento = (self.epsilon_min / self.epsilon_max) ** (1.0 / episodios_objetivo)
        epsilon = self.epsilon_max

        curva = []
        curva_eval = []
        # La semilla solo se pasa en el primer reset: los siguientes episodios siguen la
        # secuencia aleatoria del entorno, que tambien queda fijada por esa semilla.
        estado, info = self.env.reset(seed=self.semilla)
        for episodio in range(episodios):
            if episodio > 0:
                estado, info = self.env.reset()
            casilla = self.discretizar(estado)
            retorno, pasos = 0.0, 0
            terminado = truncado = False
            while not (terminado or truncado):
                accion = self.elegir_accion(casilla, epsilon)
                estado_sig, recompensa, terminado, truncado, info = self.env.step(accion)
                casilla_sig = self.discretizar(estado_sig)
                self.actualizar(casilla, accion, recompensa, casilla_sig, terminado)
                casilla = casilla_sig
                retorno += recompensa
                pasos += 1
            curva.append({"episodio": episodio, "retorno": retorno, "pasos": pasos,
                          "exito": terminado, "epsilon": epsilon})
            epsilon = max(self.epsilon_min, epsilon * decaimiento)

            # Evaluacion rapida sin explorar (como el inline_test de clase)
            if (episodio + 1) % evaluar_cada == 0:
                res = self.evaluar(episodios_eval, semilla_eval)
                curva_eval.append({"episodio": episodio + 1,
                                   "retorno_medio": float(np.mean([r["retorno"] for r in res])),
                                   "exito": float(np.mean([r["exito"] for r in res]))})
                print(f"  episodio {episodio + 1:5d} | epsilon {epsilon:.3f} | "
                      f"retorno evaluacion {curva_eval[-1]['retorno_medio']:7.1f}")
        return curva, curva_eval

    def evaluar(self, episodios, semilla_inicial):
        """Evaluacion separada del entrenamiento (§4 punto 5): politica voraz (epsilon = 0),
        sin actualizar la tabla. El episodio i usa la semilla semilla_inicial + i.
        Usa su propio entorno (env_eval) para no tocar el del entrenamiento."""
        filas = []
        for i in range(episodios):
            estado, info = self.env_eval.reset(seed=semilla_inicial + i)
            retorno, pasos = 0.0, 0
            terminado = truncado = False
            while not (terminado or truncado):
                accion = int(np.argmax(self.q_tabla[self.discretizar(estado)]))
                estado, recompensa, terminado, truncado, info = self.env_eval.step(accion)
                retorno += recompensa
                pasos += 1
            filas.append({"episodio": i, "semilla": semilla_inicial + i,
                          "retorno": retorno, "pasos": pasos, "exito": terminado})
        return filas

    def guardar(self, fichero):
        np.save(fichero, self.q_tabla)

    def cargar(self, fichero):
        self.q_tabla = np.load(fichero)
