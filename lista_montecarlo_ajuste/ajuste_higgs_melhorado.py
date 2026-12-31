#!/usr/bin/env python3
"""
Problema 3 -- versão modificada de ajuste_higgs_v2.py.

Modelo (eventos por unidade de massa, em [MMIN, MMAX]):
    nu(m) = s f_s(m) + b_BW f_BW(m; Gamma [, m_BW]) + b_exp f_exp(m; tau)

Mudanças em relação ao original (detalhes e discussão no README.md):
  (1) qui-quadrado: além de sigma_i^2 = max(n_i, 1) (Neyman, como no original),
      foram implementadas a variância do modelo, sigma_i^2 = nu_i (Pearson), e a
      verossimilhança de Poisson binada (chi^2 de Baker-Cousins), que é a escolha
      padrão para bins com poucas contagens. A previsão em cada bin é a integral
      do modelo no bin (via CDFs analíticas), e não nu(centro) * largura.
  (2) valores iniciais iguais (mu0 = 125 GeV) em todos os ajustes, e um estudo
      da dependência com mu0.
  (3) chi^2/ndof e p-valor impressos para todos os ajustes; o programa é
      interrompido se o Minuit não convergir (fit.valid == False).
  (4) estudo da dependência com NBINS (tabela + figura).
  (5) posição do pico da Breit-Wigner (m_BW) como parâmetro livre.
  (6) outra forma para o sinal e o background: gaussianas assimétricas para o H e o Z
      e duas exponenciais (ttbar e QCD).

Uso:
    python3 ajuste_higgs_melhorado.py [caminho/para/pythia_higgs.root]

Leitura do arquivo: usa PyROOT (RDataFrame) se disponível; caso contrário, uproot.
Figuras são salvas em figuras/.
"""

import os
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from iminuit import Minuit
from scipy.special import erf, xlogy
from scipy.stats import chi2 as chi2_dist

# ============================================================
# Configurações
# ============================================================

ARQUIVO_ROOT = "pythia_higgs.root"
NOME_ARVORE = "events"
NOME_RAMO = "mH"

MMIN = 50.0
MMAX = 400.0

NBINS_ORIGINAL = 1000          # valor do programa original
NBINS = 175                    # bins de 2 GeV para o ajuste binado "melhorado"
LISTA_NBINS = [50, 100, 175, 350, 500, 700, 1000]

BW_MU = 91.0                   # pico fixo da Breit-Wigner (GeV)
MU0 = 125.0                    # valor inicial comum para mu

DIR_FIGURAS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figuras")
os.makedirs(DIR_FIGURAS, exist_ok=True)


# ============================================================
# Leitura dos dados
# ============================================================

def ler_dados(nome_arquivo):
    try:
        import ROOT  # noqa: F401
        df = ROOT.RDataFrame(NOME_ARVORE, nome_arquivo)
        m = np.asarray(df.AsNumpy([NOME_RAMO])[NOME_RAMO], dtype=float)
    except ImportError:
        import uproot
        with uproot.open(nome_arquivo) as f:
            m = np.asarray(f[NOME_ARVORE][NOME_RAMO].array(library="np"), dtype=float)
    m = m[(m >= MMIN) & (m <= MMAX)]
    if len(m) == 0:
        raise RuntimeError("Nenhum evento no intervalo selecionado.")
    return m


# ============================================================
# Componentes do modelo: PDFs e CDFs normalizadas em [MMIN, MMAX]
# ============================================================

def _phi(z):
    return 0.5 * (1.0 + erf(z / np.sqrt(2.0)))


def gauss_pdf(x, mu, sigma):
    norm = _phi((MMAX - mu) / sigma) - _phi((MMIN - mu) / sigma)
    return np.exp(-0.5 * ((x - mu) / sigma) ** 2) / (np.sqrt(2 * np.pi) * sigma) / norm


def gauss_cdf(x, mu, sigma):
    a = _phi((MMIN - mu) / sigma)
    norm = _phi((MMAX - mu) / sigma) - a
    return (_phi((x - mu) / sigma) - a) / norm


def bw_pdf(x, gamma, m0):
    norm = (np.arctan(2 * (MMAX - m0) / gamma) - np.arctan(2 * (MMIN - m0) / gamma)) / np.pi
    return gamma / (2 * np.pi) / ((x - m0) ** 2 + gamma ** 2 / 4) / norm


def bw_cdf(x, gamma, m0):
    a = np.arctan(2 * (MMIN - m0) / gamma)
    return (np.arctan(2 * (x - m0) / gamma) - a) / (np.arctan(2 * (MMAX - m0) / gamma) - a)


def exp_pdf(x, tau):
    return np.exp(-(x - MMIN) / tau) / (tau * (1 - np.exp(-(MMAX - MMIN) / tau)))


def exp_cdf(x, tau):
    return (1 - np.exp(-(x - MMIN) / tau)) / (1 - np.exp(-(MMAX - MMIN) / tau))


# ============================================================
# Modelo configurável
# ============================================================

class Modelo:
    """
    Modelo original: sinal gaussiano + Breit-Wigner + exponencial.
    bw_livre: se True, a posição do pico da Breit-Wigner (m_bw) é livre
    """

    def __init__(self, bw_livre=False):
        self.bw_livre = bw_livre
        nomes = ["mu", "sigma", "bw_gamma"]
        if bw_livre:
            nomes += ["m_bw"]
        nomes += ["tau", "s", "b_bw", "b_exp"]
        self.nomes = nomes

    def _p(self, par):
        return dict(zip(self.nomes, par))

    def _m_bw(self, p):
        return p["m_bw"] if self.bw_livre else BW_MU

    def componentes_pdf(self, x, par):
        p = self._p(par)
        fs = gauss_pdf(x, p["mu"], p["sigma"])
        return (p["s"] * fs,
                p["b_bw"] * bw_pdf(x, p["bw_gamma"], self._m_bw(p)),
                p["b_exp"] * exp_pdf(x, p["tau"]))

    def densidade(self, x, par):
        a, b, c = self.componentes_pdf(x, par)
        return a + b + c

    def cdf_total(self, x, par):
        """Número esperado de eventos em [MMIN, x]."""
        p = self._p(par)
        Fs = gauss_cdf(x, p["mu"], p["sigma"])
        return (p["s"] * Fs
                + p["b_bw"] * bw_cdf(x, p["bw_gamma"], self._m_bw(p))
                + p["b_exp"] * exp_cdf(x, p["tau"]))

    def _rendimento(self, p):
        return p["s"] + p["b_bw"] + p["b_exp"]

    def previsao_bins(self, bordas, par):
        return np.diff(self.cdf_total(bordas, par))

    def iniciais(self, n_total, mu0=MU0):
        v = {"mu": mu0, "sigma": 4.0, "bw_gamma": 5.0, "m_bw": BW_MU, "tau": 50.0,
             "s": 0.27 * n_total, "b_bw": 0.30 * n_total, "b_exp": 0.43 * n_total}
        return [v[k] for k in self.nomes]

    def limites(self, fit):
        lim = {"mu": (MMIN, MMAX), "sigma": (1e-4, 50.0),
               "bw_gamma": (1e-4, 100.0), "m_bw": (70.0, 110.0), "tau": (1e-3, 1000.0),
               "s": (0.0, None), "b_bw": (0.0, None), "b_exp": (0.0, None)}
        for k in self.nomes:
            fit.limits[k] = lim[k]


def _bg_int(x, mu, sl, sr):
    """Integral (de -inf até x) da gaussiana assimétrica não normalizada."""
    c = np.sqrt(2 * np.pi)
    return np.where(x < mu, sl * c * _phi((x - mu) / sl),
                    sl * c * 0.5 + sr * c * (_phi((x - mu) / sr) - 0.5))


def bgauss_pdf(x, mu, sl, sr):
    """Gaussiana assimétrica (largura sl à esquerda e sr à direita), normalizada em [MMIN, MMAX]."""
    s = np.where(x < mu, sl, sr)
    norm = _bg_int(MMAX, mu, sl, sr) - _bg_int(MMIN, mu, sl, sr)
    return np.exp(-0.5 * ((x - mu) / s) ** 2) / norm


def bgauss_cdf(x, mu, sl, sr):
    a = _bg_int(MMIN, mu, sl, sr)
    return (_bg_int(x, mu, sl, sr) - a) / (_bg_int(MMAX, mu, sl, sr) - a)


class ModeloFisico(Modelo):
    """
    Modelo motivado pela composição da amostra (H->bb, Z->bb, ttbar, QCD):
      sinal H   : gaussiana assimétrica (borda abrupta à direita, cauda à esquerda)
      Z         : gaussiana assimétrica (mesmo formato, substitui a Breit-Wigner)
      ttbar, QCD: duas exponenciais decrescentes
    """

    def __init__(self):
        self.bw_livre = False
        self.nomes = ["mu", "sigma_L", "sigma_R", "mu_z", "sigma_L_z", "sigma_R_z",
                      "tau", "tau2", "s", "b_z", "b_exp", "b_exp2"]

    def componentes_pdf(self, x, par):
        p = self._p(par)
        return (p["s"] * bgauss_pdf(x, p["mu"], p["sigma_L"], p["sigma_R"]),
                p["b_z"] * bgauss_pdf(x, p["mu_z"], p["sigma_L_z"], p["sigma_R_z"]),
                p["b_exp"] * exp_pdf(x, p["tau"]) + p["b_exp2"] * exp_pdf(x, p["tau2"]))

    def cdf_total(self, x, par):
        p = self._p(par)
        return (p["s"] * bgauss_cdf(x, p["mu"], p["sigma_L"], p["sigma_R"])
                + p["b_z"] * bgauss_cdf(x, p["mu_z"], p["sigma_L_z"], p["sigma_R_z"])
                + p["b_exp"] * exp_cdf(x, p["tau"]) + p["b_exp2"] * exp_cdf(x, p["tau2"]))

    def _rendimento(self, p):
        return p["s"] + p["b_z"] + p["b_exp"] + p["b_exp2"]

    def iniciais(self, n_total, mu0=120.0):
        return [mu0, 25.0, 3.0, 88.0, 15.0, 3.0, 100.0, 25.0,
                0.30 * n_total, 0.25 * n_total, 0.25 * n_total, 0.20 * n_total]

    def limites(self, fit):
        lim = [(100, 140), (0.5, 100), (0.2, 30), (70, 100), (0.5, 100), (0.2, 30),
               (30, 1000), (1, 100), (0, None), (0, None), (0, None), (0, None)]
        for k, l in zip(self.nomes, lim):
            fit.limits[k] = l


# ============================================================
# Funções de custo
# ============================================================

def custo_nll_estendida(modelo, dados):
    def nll(par):
        dens = np.maximum(modelo.densidade(dados, par), 1e-300)
        return modelo._rendimento(modelo._p(par)) - np.sum(np.log(dens))
    nll.errordef = Minuit.LIKELIHOOD
    return nll


def custo_chi2(modelo, contagens, bordas, tipo, original=False):
    """
    tipo = "neyman"  : sigma_i^2 = max(n_i, 1)   (programa original)
    tipo = "pearson" : sigma_i^2 = nu_i          (variância do modelo)
    tipo = "poisson" : chi^2 de Baker-Cousins = -2 ln(L/L_sat), Poisson binado
    original=True    : previsão = nu(centro) * largura (como no programa original)
    """
    centros = 0.5 * (bordas[1:] + bordas[:-1])
    largura = bordas[1] - bordas[0]
    n = contagens.astype(float)

    def previsao(par):
        if original:
            return modelo.densidade(centros, par) * largura
        return modelo.previsao_bins(bordas, par)

    if tipo == "neyman":
        def f(par):
            return np.sum((n - previsao(par)) ** 2 / np.maximum(n, 1.0))
    elif tipo == "pearson":
        def f(par):
            nu = np.maximum(previsao(par), 1e-10)
            return np.sum((n - nu) ** 2 / nu)
    elif tipo == "poisson":
        def f(par):
            nu = np.maximum(previsao(par), 1e-300)
            return 2.0 * np.sum(nu - n + xlogy(n, n / nu))
    else:
        raise ValueError(tipo)
    f.errordef = Minuit.LEAST_SQUARES
    return f


def ajustar(fcn, modelo, n_total, mu0=MU0, abortar=True, rotulo=""):
    fit = Minuit(fcn, modelo.iniciais(n_total, mu0), name=modelo.nomes)
    modelo.limites(fit)
    fit.strategy = 1
    fit.migrad(ncall=200000)
    if not fit.valid:
        fit.migrad(ncall=200000)  # uma segunda tentativa a partir do ponto atual
    fit.hesse()
    if not fit.valid and abortar:
        print(fit)
        sys.exit(f"ERRO: o ajuste '{rotulo}' não convergiu (fit.valid = False). Análise interrompida.")
    return fit


# ============================================================
# Qualidade do ajuste
# ============================================================

def qualidade(modelo, fit, contagens, bordas, tipo="poisson", original=False, n_min=None):
    """
    chi^2 de Pearson e de Baker-Cousins entre o modelo ajustado e o histograma.
    ndof = (número de bins) - (número de parâmetros livres).
    """
    par = np.array(fit.values)
    if original:
        centros = 0.5 * (bordas[1:] + bordas[:-1])
        nu = modelo.densidade(centros, par) * (bordas[1] - bordas[0])
    else:
        nu = modelo.previsao_bins(bordas, par)
    n = contagens.astype(float)
    nu = np.maximum(nu, 1e-300)
    if tipo == "neyman":
        q = np.sum((n - nu) ** 2 / np.maximum(n, 1.0))
    elif tipo == "pearson":
        q = np.sum((n - nu) ** 2 / nu)
    else:
        q = 2.0 * np.sum(nu - n + xlogy(n, n / nu))
    npar = sum(1 for k in modelo.nomes if not fit.fixed[k])
    ndof = len(n) - npar
    return q, ndof, chi2_dist.sf(q, ndof)


def imprimir(titulo, fit, q=None, ndof=None, pval=None):
    print()
    print("=" * 72)
    print(titulo)
    print("=" * 72)
    for k in fit.parameters:
        print(f"{k:>10s} = {fit.values[k]:14.5f} +/- {fit.errors[k]:.5f}")
    print(f"mínimo da função = {fit.fval:.3f}   válido = {fit.valid}")
    if q is not None:
        print(f"qualidade: chi2/ndof = {q:.1f}/{ndof} = {q / ndof:.3f}, p-valor = {pval:.3g}")


# ============================================================
# Gráficos
# ============================================================

def grafico_ajuste(dados, modelo, ajustes, nbins, arquivo, titulo, componentes_de=0,
                   rotulos=("sinal", "background Breit-Wigner", "background exponencial")):
    contagens, bordas = np.histogram(dados, bins=nbins, range=(MMIN, MMAX))
    centros = 0.5 * (bordas[1:] + bordas[:-1])
    largura = bordas[1] - bordas[0]
    x = np.linspace(MMIN, MMAX, 2000)

    fig, (ax, axr) = plt.subplots(2, 1, figsize=(10, 7.5), sharex=True,
                                  gridspec_kw={"height_ratios": [3, 1]})
    ax.errorbar(centros, contagens, yerr=np.sqrt(np.maximum(contagens, 1)), fmt="ko",
                ms=2.5, lw=0.8, label="dados")
    estilos = ["b-", "r--", "g-.", "m:"]
    for i, (rot, mod, fit) in enumerate(ajustes):
        par = np.array(fit.values)
        ax.plot(x, mod.densidade(x, par) * largura, estilos[i % 4], lw=2, label=rot)
    rot, mod, fit = ajustes[componentes_de]
    par = np.array(fit.values)
    sig, bw, ex = mod.componentes_pdf(x, par)
    ax.fill_between(x, sig * largura, color="g", alpha=0.25, label=rotulos[0])
    ax.plot(x, bw * largura, color="orange", lw=1.5, label=rotulos[1])
    ax.plot(x, ex * largura, color="c", lw=1.5, label=rotulos[2])
    ax.set_ylabel(f"eventos / {largura:.2f} GeV")
    ax.set_title(titulo)
    ax.legend(fontsize=9)
    ax.grid(alpha=0.25)

    nu = mod.previsao_bins(bordas, par)
    axr.axhline(0, color="k", lw=0.8)
    axr.plot(centros, (contagens - nu) / np.sqrt(np.maximum(nu, 1e-9)), "k.", ms=3)
    axr.set_ylabel(r"$(n-\nu)/\sqrt{\nu}$")
    axr.set_xlabel(r"$m$ (GeV)")
    axr.set_ylim(-6, 6)
    axr.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(DIR_FIGURAS, arquivo), dpi=130)
    plt.close(fig)


# ============================================================
# Programa principal
# ============================================================

def main():
    nome_arquivo = sys.argv[1] if len(sys.argv) > 1 else ARQUIVO_ROOT
    dados = ler_dados(nome_arquivo)
    N = len(dados)
    print(f"Arquivo: {nome_arquivo}")
    print(f"Eventos em [{MMIN}, {MMAX}] GeV: {N}")

    gauss = Modelo()

    # --------------------------------------------------------
    # 0) Reprodução do programa original
    # --------------------------------------------------------
    cont_o, bord_o = np.histogram(dados, bins=NBINS_ORIGINAL, range=(MMIN, MMAX))
    fit_ml_o = ajustar(custo_nll_estendida(gauss, dados), gauss, N, mu0=125.0, abortar=False)
    fit_chi_o = ajustar(custo_chi2(gauss, cont_o, bord_o, "neyman", original=True), gauss, N,
                        mu0=92.0, abortar=False)
    q, nd, pv = qualidade(gauss, fit_chi_o, cont_o, bord_o, "neyman", original=True)
    imprimir("ORIGINAL -- máxima verossimilhança (mu0 = 125)", fit_ml_o)
    imprimir("ORIGINAL -- chi2 Neyman, NBINS = 1000, mu0 = 92", fit_chi_o, q, nd, pv)
    q, nd, pv = qualidade(gauss, fit_chi_o, cont_o, bord_o, "poisson", original=True)
    print(f"  (mesmo ajuste avaliado com Baker-Cousins: {q:.1f}/{nd}, p = {pv:.3g})")
    grafico_ajuste(dados, gauss,
                   [("máxima verossimilhança (mu0=125)", gauss, fit_ml_o),
                    (r"$\chi^2$ Neyman, 1000 bins (mu0=92)", gauss, fit_chi_o)],
                   175, "ajuste_original.png",
                   "Programa original (dados exibidos em bins de 2 GeV)")

    # --------------------------------------------------------
    # (2) Dependência com o valor inicial de mu
    # --------------------------------------------------------
    print()
    print("=" * 72)
    print("(2) Dependência com o valor inicial mu0")
    print("=" * 72)
    print(f"{'mu0':>6s} | {'ML: mu':>16s} {'-lnL':>14s} | {'Neyman1000: mu':>18s} {'chi2':>10s}"
          f" | {'Poisson175: mu':>16s} {'chi2':>9s}")
    cont, bord = np.histogram(dados, bins=NBINS, range=(MMIN, MMAX))
    for mu0 in (92.0, 110.0, 125.0, 140.0, 200.0):
        f1 = ajustar(custo_nll_estendida(gauss, dados), gauss, N, mu0, abortar=False)
        f2 = ajustar(custo_chi2(gauss, cont_o, bord_o, "neyman", original=True), gauss, N, mu0,
                     abortar=False)
        f3 = ajustar(custo_chi2(gauss, cont, bord, "poisson"), gauss, N, mu0, abortar=False)
        print(f"{mu0:6.0f} | {f1.values['mu']:9.3f}{'' if f1.valid else '*':1s}      "
              f"{f1.fval:14.2f} | {f2.values['mu']:11.3f}{'' if f2.valid else '*':1s}      "
              f"{f2.fval:10.2f} | {f3.values['mu']:9.3f}{'' if f3.valid else '*':1s}      "
              f"{f3.fval:9.2f}")
    print("(* = ajuste não válido segundo o Minuit)")

    # --------------------------------------------------------
    # Ajustes "melhorados" com o modelo gaussiano
    # --------------------------------------------------------
    fit_ml = ajustar(custo_nll_estendida(gauss, dados), gauss, N, rotulo="ML gauss")
    q, nd, pv = qualidade(gauss, fit_ml, cont, bord, "poisson")
    imprimir(f"MELHORADO -- ML estendida não binada (GoF: Baker-Cousins, {NBINS} bins)",
             fit_ml, q, nd, pv)
    q2, nd2, pv2 = qualidade(gauss, fit_ml, cont, bord, "pearson")
    print(f"  (GoF Pearson: {q2:.1f}/{nd2}, p = {pv2:.3g})")

    fits_bin = {}
    for tipo in ("neyman", "pearson", "poisson"):
        f = ajustar(custo_chi2(gauss, cont, bord, tipo), gauss, N, rotulo=tipo)
        q, nd, pv = qualidade(gauss, f, cont, bord, tipo)
        imprimir(f"MELHORADO -- chi2 {tipo}, NBINS = {NBINS}", f, q, nd, pv)
        fits_bin[tipo] = f

    # --------------------------------------------------------
    # (4) Dependência com NBINS
    # --------------------------------------------------------
    print()
    print("=" * 72)
    print("(4) Dependência com NBINS (sinal gaussiano)")
    print("=" * 72)
    tabela = {t: [] for t in ("neyman_orig", "poisson")}
    for nb in LISTA_NBINS:
        c, b = np.histogram(dados, bins=nb, range=(MMIN, MMAX))
        for t in tabela:
            tipo = "neyman" if t.startswith("neyman") else t
            orig = t == "neyman_orig"
            f = ajustar(custo_chi2(gauss, c, b, tipo, original=orig), gauss, N, abortar=False)
            q, nd, pv = qualidade(gauss, f, c, b, tipo, original=orig)
            tabela[t].append((nb, f.values["mu"], f.errors["mu"], f.values["sigma"],
                              f.errors["sigma"], f.values["s"], f.errors["s"], q, nd, f.valid))
    ml = (fit_ml.values["mu"], fit_ml.errors["mu"], fit_ml.values["sigma"],
          fit_ml.errors["sigma"], fit_ml.values["s"], fit_ml.errors["s"])
    for t, linhas in tabela.items():
        print(f"\n-- {t}")
        print(f"{'NBINS':>6s} {'mu':>18s} {'sigma':>16s} {'s':>18s} {'chi2/ndof':>14s}")
        for (nb, mu, emu, sg, esg, s, es, q, nd, ok) in linhas:
            print(f"{nb:6d} {mu:9.3f}±{emu:6.3f} {sg:7.3f}±{esg:6.3f} {s:9.0f}±{es:6.0f} "
                  f"{q / nd:8.3f}{'' if ok else ' *'}")
    print(f"\n{'ML':>6s} {ml[0]:9.3f}±{ml[1]:6.3f} {ml[2]:7.3f}±{ml[3]:6.3f} "
          f"{ml[4]:9.0f}±{ml[5]:6.0f}")

    fig, axs = plt.subplots(1, 3, figsize=(15, 4.5))
    rot = {"neyman_orig": r"Neyman, $\nu$(centro) (original)", "neyman": "Neyman, integral no bin",
           "pearson": r"Pearson ($\sigma^2=\nu$)", "poisson": "Poisson (Baker-Cousins)"}
    marc = {"neyman_orig": "o", "neyman": "s", "pearson": "^", "poisson": "D"}
    for j, (idx, nome) in enumerate([(1, r"$\mu$ (GeV)"), (3, r"$\sigma$ (GeV)"), (5, r"$s$")]):
        ax = axs[j]
        for k, (t, linhas) in enumerate(tabela.items()):
            arr = np.array([l[:7] for l in linhas], dtype=float)
            xs = arr[:, 0] * (1 + 0.025 * (k - 1.5))
            ax.errorbar(xs, arr[:, idx], yerr=arr[:, idx + 1], fmt=marc[t], ms=4,
                        capsize=2, label=rot[t])
        v, e = ml[idx - 1], ml[idx]
        ax.axhspan(v - e, v + e, color="k", alpha=0.15)
        ax.axhline(v, color="k", lw=1, label="ML não binada")
        ax.set_xscale("log")
        ax.set_xlabel("NBINS")
        ax.set_ylabel(nome)
        ax.grid(alpha=0.3)
    axs[0].legend(fontsize=8)
    fig.suptitle("Dependência dos parâmetros do sinal com o número de bins")
    fig.tight_layout()
    fig.savefig(os.path.join(DIR_FIGURAS, "dependencia_nbins.png"), dpi=130)
    plt.close(fig)

    # --------------------------------------------------------
    # (5) Pico da Breit-Wigner livre
    # --------------------------------------------------------
    gauss_bw = Modelo(bw_livre=True)
    fit_bw = ajustar(custo_nll_estendida(gauss_bw, dados), gauss_bw, N, rotulo="ML BW livre")
    q, nd, pv = qualidade(gauss_bw, fit_bw, cont, bord, "poisson")
    imprimir("(5) ML com m_BW livre", fit_bw, q, nd, pv)
    d = 2 * (fit_ml.fval - fit_bw.fval)
    print(f"  -2 Delta lnL (fixo - livre) = {d:.2f}  (1 grau de liberdade, p = {chi2_dist.sf(d, 1):.3g})")
    print(f"  desvio de m_BW em relação a 91 GeV: "
          f"{(fit_bw.values['m_bw'] - BW_MU) / fit_bw.errors['m_bw']:.1f} sigma")

    # --------------------------------------------------------
    # (6) Outra forma para o sinal e o background
    # --------------------------------------------------------
    fisico = ModeloFisico()
    fit_fis = ajustar(custo_nll_estendida(fisico, dados), fisico, N, mu0=120.0,
                      rotulo="modelo alternativo")
    q, nd, pv = qualidade(fisico, fit_fis, cont, bord, "poisson")
    imprimir("(6) ML -- H e Z como gaussianas assimétricas + 2 exponenciais", fit_fis, q, nd, pv)
    d = 2 * (fit_ml.fval - fit_fis.fval)
    print(f"  -2 Delta lnL (original - alternativo) = {d:.1f}  "
          f"(Delta AIC = {-d + 2 * (len(fisico.nomes) - len(gauss.nomes)):.1f})")

    grafico_ajuste(dados, fisico,
                   [("ML: H e Z assimétricas + 2 exponenciais", fisico, fit_fis),
                    ("ML: modelo original (gaussiana + BW + exp)", gauss, fit_ml)],
                   NBINS, "ajuste_melhorado.png",
                   "Ajuste melhorado (ML estendida não binada; bins de 2 GeV só para exibição)",
                   rotulos=(r"sinal H$\to b\bar{b}$", r"Z$\to b\bar{b}$", r"$t\bar{t}$ + QCD (2 exp.)"))

if __name__ == "__main__":
    main()
