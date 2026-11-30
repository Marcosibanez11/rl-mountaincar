"""
Paso 3 (§6.2 del enunciado): graficas de Q-learning.

Genera dos figuras en la carpeta figures/:
  1. qlearning_curva_aprendizaje.png: como mejora el agente durante el entrenamiento
     (media de las semillas +- desviacion), comparado con los dos baselines.
  2. qlearning_politica_valor.png: lo que ha aprendido el agente en cada casilla de la rejilla:
     la accion que elige (politica) y su valor V(s) = max_a Q(s, a)  (§6.2 punto 4).

Uso (desde la carpeta del proyecto, con el entorno activado, despues de entrenar):
    python src/graficas_qlearning.py
"""
import os

import matplotlib
matplotlib.use("Agg")  # dibuja directamente en archivos, sin abrir ventanas
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
from matplotlib.patches import Patch

# Colores: azul para Q-learning, grises para los baselines (son referencias, no metodos)
AZUL = "#257de0"
GRIS_OSCURO = "#666666"
GRIS_CLARO = "#9c9c9c"
TEXTO = "#191919"
REJILLA = "#e7e7e7"
NO_VISITADA = "#efefef"
# Colores de las 3 acciones (paleta comprobada para daltonismo)
COLORES_ACCIONES = ["#257de0", "#00b894", "#f47230"]  # izquierda, nada, derecha
NOMBRES_ACCIONES = ["Izquierda", "Nada", "Derecha"]
# Escala de un solo color (azul claro -> azul oscuro) para V(s)
ESCALA_AZUL = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": "#c2c2c2", "axes.labelcolor": TEXTO,
    "xtick.color": GRIS_OSCURO, "ytick.color": GRIS_OSCURO, "axes.titlesize": 11,
    "axes.spines.top": False, "axes.spines.right": False,
})

with open("configs/qlearning.yaml", encoding="utf-8") as f:
    config = yaml.safe_load(f)
semillas = config["semillas"]
os.makedirs("figures", exist_ok=True)

# Resultados de los baselines (paso 2), para dibujarlos como referencia
baselines = pd.read_csv("results/baselines.csv").groupby("agente")["retorno"].mean()


def dibujar_baselines(ax):
    """Dibuja los dos baselines como lineas horizontales con su nombre al lado."""
    ax.axhline(baselines["heuristico"], color=GRIS_OSCURO, linestyle="--", linewidth=1.2)
    ax.axhline(baselines["aleatorio"], color=GRIS_CLARO, linestyle=":", linewidth=1.2)
    ax.text(0.99, baselines["heuristico"] + 1.5, f"Heurístico ({baselines['heuristico']:.1f})",
            transform=ax.get_yaxis_transform(), ha="right", va="bottom", color=GRIS_OSCURO, fontsize=9)
    ax.text(0.99, baselines["aleatorio"] + 1.5, f"Aleatorio ({baselines['aleatorio']:.0f})",
            transform=ax.get_yaxis_transform(), ha="right", va="bottom", color=GRIS_OSCURO, fontsize=9)


# ---------------------------------------------------------------------------
# Figura 1: curva de aprendizaje
# ---------------------------------------------------------------------------
# a) Retorno de cada episodio de entrenamiento (con exploracion), suavizado con una
#    media movil de 100 episodios para que se vea la tendencia.
curvas = []
for s in semillas:
    curva = pd.read_csv(f"results/qlearning/curva_semilla{s}.csv")
    curvas.append(curva["retorno"].rolling(100).mean().to_numpy())
curvas = np.array(curvas)                     # una fila por semilla
media, std = curvas.mean(axis=0), curvas.std(axis=0)
episodios = np.arange(1, curvas.shape[1] + 1)

# b) Evaluacion rapida sin explorar (epsilon = 0) cada pocos episodios
evals = [pd.read_csv(f"results/qlearning/curva_eval_semilla{s}.csv") for s in semillas]
x_eval = evals[0]["episodio"].to_numpy()
y_eval = np.array([e["retorno_medio"].to_numpy() for e in evals])
media_eval, std_eval = y_eval.mean(axis=0), y_eval.std(axis=0)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
etiqueta = f"Q-learning (media de {len(semillas)} semillas ± desviación)"

ax1.plot(episodios, media, color=AZUL, linewidth=1.5, label=etiqueta)
ax1.fill_between(episodios, media - std, media + std, color=AZUL, alpha=0.2, linewidth=0)
ax1.set_title("Durante el entrenamiento (con exploración)")
ax1.set_xlabel("Episodio de entrenamiento")
ax1.set_ylabel("Retorno (media móvil de 100 episodios)")

ax2.plot(x_eval, media_eval, color=AZUL, linewidth=1.5, marker="o", markersize=3, label=etiqueta)
ax2.fill_between(x_eval, media_eval - std_eval, media_eval + std_eval, color=AZUL, alpha=0.2, linewidth=0)
ax2.set_title("Evaluación sin explorar (ε = 0, 10 episodios)")
ax2.set_xlabel("Episodio de entrenamiento")
ax2.set_ylabel("Retorno medio")
ax2.tick_params(labelleft=True)

for ax in (ax1, ax2):
    dibujar_baselines(ax)
    ax.set_ylim(-210, -95)
    ax.grid(axis="y", color=REJILLA, linewidth=0.8)
    ax.set_axisbelow(True)
ax1.legend(loc="upper left", frameon=False, fontsize=9)
fig.suptitle("Q-learning con discretización en MountainCar-v0: curva de aprendizaje", fontsize=12)
fig.tight_layout()
fig.savefig("figures/qlearning_curva_aprendizaje.png", dpi=150)
plt.close(fig)
print("Guardada figures/qlearning_curva_aprendizaje.png")

# ---------------------------------------------------------------------------
# Figura 2: politica aprendida y V(s) sobre la rejilla (§6.2 punto 4)
# ---------------------------------------------------------------------------
# Elegimos la semilla mediana (ni la mejor ni la peor), para ser honestos.
resumen = pd.read_csv("results/qlearning/resumen.csv").sort_values("retorno_medio")
semilla_mediana = int(resumen.iloc[len(resumen) // 2]["semilla"])
q = np.load(f"models/qlearning/qtabla_semilla{semilla_mediana}.npy")   # forma (N, N, 3)

no_visitada = np.all(q == 0, axis=2)          # casillas que el agente nunca actualizo
politica = np.argmax(q, axis=2).astype(float)  # accion con la nota mas alta en cada casilla
valor = np.max(q, axis=2)                       # V(s) = max_a Q(s, a)
politica[no_visitada] = np.nan
valor[no_visitada] = np.nan

# La tabla es [posicion, velocidad]; para dibujar, la posicion va en el eje x
# y la velocidad en el eje y, por eso se transpone (.T).
extension = [-1.2, 0.6, -0.07, 0.07]
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.8))

mapa_acciones = ListedColormap(COLORES_ACCIONES)
mapa_acciones.set_bad(NO_VISITADA)
ax1.imshow(politica.T, origin="lower", extent=extension, aspect="auto",
           cmap=mapa_acciones, vmin=-0.5, vmax=2.5, interpolation="nearest")
ax1.set_title("Política: acción elegida en cada casilla")
leyenda = [Patch(color=c, label=n) for c, n in zip(COLORES_ACCIONES, NOMBRES_ACCIONES)]
leyenda.append(Patch(facecolor=NO_VISITADA, edgecolor="#c2c2c2", label="No visitada"))
ax1.legend(handles=leyenda, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=4,
           fontsize=8, frameon=False)

mapa_valor = LinearSegmentedColormap.from_list("azules", ESCALA_AZUL[::-1])  # oscuro = mas pasos
mapa_valor.set_bad(NO_VISITADA)
im = ax2.imshow(valor.T, origin="lower", extent=extension, aspect="auto",
                cmap=mapa_valor, interpolation="nearest")
ax2.set_title("Valor V(s) = max Q(s, a)")
barra = fig.colorbar(im, ax=ax2)
barra.set_label("V(s): retorno descontado esperado\n(más negativo = más lejos de la meta)")

for ax in (ax1, ax2):
    ax.axvline(0.5, color=TEXTO, linestyle="--", linewidth=1)   # posicion de la bandera
    ax.text(0.49, 0.063, "Meta", ha="right", va="top", fontsize=8, color=TEXTO)
    ax.set_xticks([-1.2, -0.9, -0.6, -0.3, 0.0, 0.3, 0.6])
    ax.set_xlabel("Posición x")
    ax.set_ylabel("Velocidad v")
fig.suptitle(f"Q-learning ({q.shape[0]}×{q.shape[1]} casillas): lo que ha aprendido "
             f"(semilla {semilla_mediana}, la mediana de {len(semillas)})", fontsize=12)
fig.tight_layout()
fig.savefig("figures/qlearning_politica_valor.png", dpi=150)
plt.close(fig)
print("Guardada figures/qlearning_politica_valor.png")
