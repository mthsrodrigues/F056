#!/usr/bin/env python3
"""
Problemas 1 e 2 -- Gerador de números aleatórios por aceitação-rejeição.

A única fonte de aleatoriedade é um gerador UNIFORME (numpy.random.Generator.uniform).
Nenhuma função que sorteie diretamente outra distribuição (normal, exponencial, ...) é usada.

Uso:
    python3 problema1_2_aceita_rejeita.py
As figuras são salvas no diretório figuras/.
"""

import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.integrate import quad

DIR_FIGURAS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figuras")
os.makedirs(DIR_FIGURAS, exist_ok=True)

rng = np.random.default_rng(20261208)


# ============================================================
# Problema 1: gerador genérico
# ============================================================

def estimar_fmax(pdf, x_min, x_max, n_pontos=100001, margem=1.01):
    """Estimativa numérica de max PDF(x) em [x_min, x_max], com uma pequena margem."""
    x = np.linspace(x_min, x_max, n_pontos)
    return margem * np.max(pdf(x))


def random_pdf(pdf, N, x_min, x_max, f_max=None, tamanho_lote=None):
    """
    Gera N números distribuídos segundo pdf(x) em [x_min, x_max] pelo método
    de aceitação-rejeição.

    Parâmetros
    ----------
    pdf      : função vetorizável PDF(x) (não precisa estar normalizada)
    N        : número de amostras aceitas desejadas
    x_min, x_max : intervalo de geração
    f_max    : cota superior de PDF(x) no intervalo; se None, é estimada numericamente

    Retorna
    -------
    amostras : np.ndarray com N valores aceitos
    n_pares  : número total de pares (x, y) sorteados
    """
    if f_max is None:
        f_max = estimar_fmax(pdf, x_min, x_max)
    if tamanho_lote is None:
        tamanho_lote = max(1000, N)

    aceitos = []
    n_aceitos = 0
    n_pares = 0
    while n_aceitos < N:
        x = rng.uniform(x_min, x_max, tamanho_lote)
        y = rng.uniform(0.0, f_max, tamanho_lote)
        passou = pdf(x) > y
        # Contamos os pares exatamente até o N-ésimo aceito,
        # como se o sorteio fosse feito um par por vez.
        idx = np.flatnonzero(passou)
        faltam = N - n_aceitos
        if len(idx) >= faltam:
            ultimo = idx[faltam - 1]
            aceitos.append(x[idx[:faltam]])
            n_pares += ultimo + 1
            n_aceitos = N
        else:
            aceitos.append(x[idx])
            n_pares += tamanho_lote
            n_aceitos += len(idx)
    return np.concatenate(aceitos), n_pares


# ============================================================
# PDFs usadas nos testes
# ============================================================

def gaussiana(x, mu=0.0, sigma=1.0):
    return np.exp(-0.5 * ((x - mu) / sigma) ** 2) / (np.sqrt(2.0 * np.pi) * sigma)


def pdf_1(x):
    return gaussiana(x, 0.0, 1.0)


def pdf_sin2(x):
    # PDF ∝ sin^2(x) em [0, pi]; normalizada: (2/pi) sin^2 x
    return (2.0 / np.pi) * np.sin(x) ** 2


def eficiencia_esperada(pdf, x_min, x_max, f_max):
    integral, _ = quad(pdf, x_min, x_max)
    return integral / ((x_max - x_min) * f_max)


def plotar_amostra(amostras, pdf, x_min, x_max, titulo, arquivo, n_bins=40):
    N = len(amostras)
    largura = (x_max - x_min) / n_bins
    x = np.linspace(x_min, x_max, 1000)
    contagens, bordas = np.histogram(amostras, bins=n_bins, range=(x_min, x_max))
    centros = 0.5 * (bordas[1:] + bordas[:-1])

    plt.figure(figsize=(7, 4.5))
    plt.hist(amostras, bins=n_bins, range=(x_min, x_max), histtype="stepfilled",
             alpha=0.4, label=f"MC toys (N = {N})")
    plt.errorbar(centros, contagens, yerr=np.sqrt(contagens), fmt="k.", ms=3)
    # PDF normalizada à amostra: N * largura_bin * PDF(x) / integral no intervalo
    integral, _ = quad(pdf, x_min, x_max)
    plt.plot(x, N * largura * pdf(x) / integral, "r-", lw=2, label="PDF (normalizada)")
    plt.xlabel("x")
    plt.ylabel("entradas por bin")
    plt.title(titulo)
    plt.legend(loc="upper right")
    plt.tight_layout()
    plt.savefig(os.path.join(DIR_FIGURAS, arquivo), dpi=130)
    plt.close()

    # teste de compatibilidade simples: chi2 entre histograma e PDF
    esperado = np.array([quad(pdf, a, b)[0] for a, b in zip(bordas[:-1], bordas[1:])]) * N / integral
    m = esperado > 5
    chi2 = np.sum((contagens[m] - esperado[m]) ** 2 / esperado[m])
    return chi2, int(m.sum()) - 1


def main():
    N = 10000

    # --------------------------------------------------------
    # Problema 1: testes com outras PDFs
    # --------------------------------------------------------
    print("=" * 70)
    print("Problema 1 -- teste do gerador com outra PDF")
    print("=" * 70)
    for nome, pdf, a, b, arq in [
        ("sin^2(x) em [0, pi]", pdf_sin2, 0.0, np.pi, "sin2_aceita_rejeita.png"),
    ]:
        f_max = estimar_fmax(pdf, a, b)
        amostras, n_pares = random_pdf(pdf, N, a, b, f_max)
        eps = N / n_pares
        eps_esp = eficiencia_esperada(pdf, a, b, f_max)
        chi2, ndof = plotar_amostra(amostras, pdf, a, b, f"Aceitação-rejeição: {nome}", arq)
        print(f"{nome:40s}: pares = {n_pares:6d}, eps = {eps:.4f}, "
              f"eps_esperada = {eps_esp:.4f}, chi2/ndof = {chi2:.1f}/{ndof}, "
              f"media = {amostras.mean():.4f}")

    # --------------------------------------------------------
    # Problema 2 (a): gaussiana em [-5, 5]
    # --------------------------------------------------------
    print()
    print("=" * 70)
    print("Problema 2 (a) -- Gauss(0, 1) em [-5, 5]")
    print("=" * 70)
    f_max = 1.0 / np.sqrt(2.0 * np.pi)  # máximo exato da gaussiana padrão
    amostras, n_pares = random_pdf(pdf_1, N, -5.0, 5.0, f_max)
    eps = N / n_pares
    eps_esp = eficiencia_esperada(pdf_1, -5.0, 5.0, f_max)
    chi2, ndof = plotar_amostra(amostras, pdf_1, -5.0, 5.0,
                                "Aceitação-rejeição: Gauss(0, 1) em [-5, 5]",
                                "gauss_aceita_rejeita.png")
    print(f"f_max = {f_max:.5f}")
    print(f"pares sorteados = {n_pares} ({2 * n_pares} números uniformes)")
    print(f"eps = {eps:.4f}, eps_esperada = {eps_esp:.4f}")
    print(f"media = {amostras.mean():.4f}, desvio padrao = {amostras.std(ddof=1):.4f}")
    print(f"chi2/ndof (histograma vs PDF) = {chi2:.1f}/{ndof}")

    # Esqueleto original: y uniforme em [0, 1] em vez de [0, f_max]
    _, n_pares_1 = random_pdf(pdf_1, N, -5.0, 5.0, 1.0)
    print(f"com y em [0, 1] (como no esqueleto): pares = {n_pares_1}, "
          f"eps = {N / n_pares_1:.4f} (esperada {eficiencia_esperada(pdf_1, -5, 5, 1.0):.4f})")

    # --------------------------------------------------------
    # Problema 2 (b): diferentes intervalos
    # --------------------------------------------------------
    print()
    print("=" * 70)
    print("Problema 2 (b) -- dependência com o intervalo")
    print("=" * 70)
    print(f"{'intervalo':>12s} {'pares':>8s} {'eps':>8s} {'eps_esp':>8s}")
    tabela = []
    for L in (3.0, 5.0, 10.0):
        _, n_p = random_pdf(pdf_1, N, -L, L, f_max)
        e_esp = eficiencia_esperada(pdf_1, -L, L, f_max)
        tabela.append((L, n_p, N / n_p, e_esp))
        print(f"{f'[-{L:g}, {L:g}]':>12s} {n_p:8d} {N / n_p:8.4f} {e_esp:8.4f}")

    # 100 repetições em [-5, 5]
    n_rep = 100
    lista_pares = np.array([random_pdf(pdf_1, N, -5.0, 5.0, f_max)[1] for _ in range(n_rep)])
    eps5 = eficiencia_esperada(pdf_1, -5.0, 5.0, f_max)
    # N_sorteios segue uma binomial negativa: media N/eps, variancia N(1-eps)/eps^2
    media_esp = N / eps5
    sd_esp = np.sqrt(N * (1.0 - eps5)) / eps5
    print()
    print(f"{n_rep} repetições em [-5, 5]: <N_sorteios> = {lista_pares.mean():.1f}, "
          f"desvio = {lista_pares.std(ddof=1):.1f}")
    print(f"esperado (binomial negativa): media = {media_esp:.1f}, desvio = {sd_esp:.1f}")

    plt.figure(figsize=(7, 4.5))
    plt.hist(lista_pares, bins=15, histtype="stepfilled", alpha=0.5,
             label=f"{n_rep} repetições")
    xs = np.linspace(lista_pares.min() - 100, lista_pares.max() + 100, 400)
    largura = (lista_pares.max() - lista_pares.min()) / 15
    plt.plot(xs, n_rep * largura * gaussiana(xs, media_esp, sd_esp), "r-", lw=2,
             label="esperado (aprox. gaussiana)")
    plt.axvline(media_esp, color="r", ls="--")
    plt.xlabel(r"$N_\mathrm{sorteios}$ (pares) para $10^4$ aceitos")
    plt.ylabel("repetições")
    plt.title(r"Distribuição de $N_\mathrm{sorteios}$, Gauss(0,1) em $[-5, 5]$")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(DIR_FIGURAS, "nsorteios_distribuicao.png"), dpi=130)
    plt.close()


if __name__ == "__main__":
    main()
