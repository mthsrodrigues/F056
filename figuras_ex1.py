#!/usr/bin/env python3
"""
Exercício 1: monta as figuras finais das trajetórias (com título, legenda de cores e
escala) a partir dos PNG exportados pelo Geant4 em figuras/trajetorias_brutas/.

Uso: python3 figuras_ex1.py
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

RAIZ = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(RAIZ, "figuras")
MATS = {"G4_Pb": "chumbo", "G4_WATER": "água"}
PARTS = [("eletron", "e-", "elétron"), ("proton", "proton", "próton"), ("alfa", "alpha", "partícula alfa")]

legenda = [Line2D([], [], color="red", label="carga negativa (e$^-$, $\\pi^-$, ...)"),
           Line2D([], [], color="blue", label="carga positiva (e$^+$, p, $\\alpha$, $\\pi^+$, ...)"),
           Line2D([], [], color="lime", label="neutra ($\\gamma$, n, ...)"),
           Line2D([], [], color="0.3", label="absorvedor (contorno)"),
           Line2D([], [], color=(0.4, 0.6, 1.0), label="gap de LAr (contorno)")]


def figura(nome, mat, rotulo):
    img = mpimg.imread(os.path.join(FIG, "trajetorias_brutas", f"{nome}_10GeV_{mat}.png"))
    img = img[120:800, 60:1140]   # recorta margens brancas
    fig, ax = plt.subplots(figsize=(9, 6.2))
    ax.imshow(img)
    ax.axis("off")
    ax.set_title(f"1 evento: {rotulo} de 10 GeV, absorvedor de {MATS[mat]}\n"
                 "feixe ao longo de +z; 10 camadas de 15 mm, seção 10 cm $\\times$ 10 cm; "
                 "eixos x (vermelho), y (verde), z (azul) de 2 cm", fontsize=10)
    ax.legend(handles=legenda, loc="lower left", fontsize=8, framealpha=0.9)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, f"ex1_{nome}_{'Pb' if mat == 'G4_Pb' else 'agua'}.png"), dpi=110)
    plt.close(fig)


def main():
    for mat in MATS:
        for nome, _, rot in PARTS:
            figura(nome, mat, rot)


if __name__ == "__main__":
    main()
