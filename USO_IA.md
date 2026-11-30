# Registro de uso de IA

El enunciado (apartado 10) permite usar asistentes de IA siempre que se declare en la memoria: qué herramientas se usaron, para qué y qué se comprobó por cuenta propia. Este archivo sirve para ir apuntándolo durante el trabajo y escribir después ese apartado.

| Fecha | Herramienta | Para qué la usé | Qué comprobé yo |
|---|---|---|---|
| 17–20 nov 2026 | Claude (Anthropic) | Entender el enunciado y los conceptos básicos (aprendizaje por refuerzo, MDP) y preparar un borrador de la propuesta de tema. | Consulté la ficha de MountainCar-v0 en la documentación de Gymnasium y revisé la propuesta antes de entregarla. |
| 24 nov 2026 | Claude (Anthropic) | Guía para crear el entorno de Python con conda, instalar las librerías y crear el repositorio con su estructura de carpetas. | Ejecuté yo cada orden y comprobé que Gymnasium y PyTorch funcionan (MountainCar-v0 con las semillas 0 y 1). |
| 25 nov 2026 | Claude (Anthropic) | Explicación del bucle `reset()`/`step()` y de los baselines. Escribió los scripts `ver_entorno.py`, `politicas_base.py` y `evaluar_baselines.py` y la configuración `configs/baselines.yaml`. | Ejecuté los scripts, vi el coche con los dos agentes y comprobé los resultados: aleatorio -200 ± 0 (0 % de éxito) y heurístico -119.2 ± 3.6 (100 % de éxito). |
| 30 nov 2026 | Claude (Anthropic) | Localizar las prácticas de Q-learning de clase; explicación de la teoría de Q-learning (tabla Q, regla de actualización, ε-voraz, discretización). Escribió `qlearning.py` y `entrenar_qlearning.py` adaptando la clase `QLearningD` de la práctica 2A, y `configs/qlearning.yaml`. | Ejecuté el entrenamiento con 5 semillas (unos 70 s por semilla) y obtuve -136.2 ± 8.6 de retorno medio con 100 % de éxito. |
| 30 nov 2026 | Claude (Anthropic) | Escribió `graficas_qlearning.py` (curva de aprendizaje y mapas de la política y de V(s)) y me ayudó a interpretar las figuras. | Generé las figuras y comprobé en el mapa que la política aprendida coincide en gran parte con la regla heurística (empujar en el sentido de la velocidad). |
