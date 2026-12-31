#!/usr/bin/env python3
"""
Exercício 2: perfil longitudinal do chuveiro eletromagnético no calorímetro B4a.

Lê os arquivos CSV gravados pelo B4a modificado (ntuple "CaloHits", um registro por
passo com deposição de energia; colunas Edep_MeV, Layer, x, y, z, EventID, Volume)
e produz:

  (a) o perfil do código-base (média por registro, 10 mm por camada / X0 do Pb);
  (b) o perfil corrigido: energia total por camada em cada evento, com média e
      desvio padrão entre os eventos;
  (c) a profundidade em unidades do X0 efetivo do calorímetro de amostragem;
  (d) o ajuste da parametrização gama, dE/dt = E0 b (bt)^(a-1) e^(-bt) / Gamma(a);
  (e) a contenção (fração da energia no calorímetro, no absorvedor e no gap).
  (f) com --comparar, a comparação entre os perfis de dois absorvedores.

Exemplos:
  python3 analise_perfil.py -i 'resultados/G4_Pb/perfil/calo_output_nt_CaloHits_t*.csv' \\
      -o figuras/perfil_Pb --material G4_Pb
  python3 analise_perfil.py -i 'resultados/G4_WATER/perfil/calo_output_nt_CaloHits_t*.csv' \\
      -o figuras/perfil_agua --material G4_WATER
  python3 analise_perfil.py --comparar figuras/perfil_Pb.json figuras/perfil_agua.json \\
      -o figuras/comparacao_Pb_agua
"""

import argparse
import glob
import json
import sys

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from scipy.special import gamma as gamma_fn, gammainc

# Geometria do B4a (DetectorConstruction.cc) e comprimentos de radiação
# (impressos pelo próprio Geant4 a partir das tabelas NIST)
N_CAMADAS = 10
ESP_ABS_MM = 10.0
ESP_GAP_MM = 5.0
X0_MM = {"G4_Pb": 5.61253, "G4_WATER": 360.83, "liquidArgon": 140.639}
EC_MEV = {"G4_Pb": 7.43, "G4_WATER": 78.33}   # energia crítica (PDG, def. de Rossi)
COLUNAS = ["Edep_MeV", "Layer", "x", "y", "z", "EventID", "Volume"]


def ler_hits(padrao):
    arquivos = sorted(glob.glob(padrao))
    if not arquivos:
        sys.exit(f"Nenhum arquivo encontrado para o padrão: {padrao}")
    frames = [pd.read_csv(f, comment="#", header=None, names=COLUNAS,
                          dtype={"Edep_MeV": "f8", "Layer": "i4", "x": "f4", "y": "f4",
                                 "z": "f4", "EventID": "i4", "Volume": "i1"})
              for f in arquivos]
    df = pd.concat(frames, ignore_index=True)
    print(f"{len(arquivos)} arquivo(s), {len(df)} registros, "
          f"camadas {df.Layer.min()}..{df.Layer.max()}, "
          f"{df.EventID.nunique()} eventos com depósito (EventID máx = {df.EventID.max()})")
    return df


def perfil_gama(t, E0, a, b):
    """Parametrização do perfil longitudinal médio, Eq. (2)."""
    return E0 * b * (b * t) ** (a - 1) * np.exp(-b * t) / gamma_fn(a)


def analisar(args):
    mat = args.material
    df = ler_hits(args.entrada)
    n_ev = args.neventos if args.neventos else int(df.EventID.max()) + 1
    E_feixe = args.energia_gev * 1000.0

    # ------------------------------------------------------------------
    # (a) código-base: média por REGISTRO em cada camada, 10 mm/X0(Pb) por camada
    # ------------------------------------------------------------------
    base = df.groupby("Layer")["Edep_MeV"].mean()
    t_base = base.index.values * 10 / 5.6

    # ------------------------------------------------------------------
    # (b) correção: soma por (evento, camada); camadas sem depósito contam como 0
    # ------------------------------------------------------------------
    soma = df.groupby(["EventID", "Layer"])["Edep_MeV"].sum().unstack(fill_value=0.0)
    soma = soma.reindex(index=range(n_ev), columns=range(N_CAMADAS), fill_value=0.0)
    E_camada = soma.values                       # (n_ev, 10), MeV
    media = E_camada.mean(axis=0)
    desvio = E_camada.std(axis=0, ddof=1)
    erro_media = desvio / np.sqrt(n_ev)
    n_reg = df.groupby("Layer").size().reindex(range(N_CAMADAS), fill_value=0).values

    # ------------------------------------------------------------------
    # (c) conversão para X0: espessura de uma camada em unidades de X0
    #     dt = d_abs/X0_abs + d_gap/X0_gap   (soma das espessuras em X0)
    #     X0_eff = (d_abs + d_gap) / dt     (média harmônica ponderada pela espessura)
    # ------------------------------------------------------------------
    dt = ESP_ABS_MM / X0_MM[mat] + ESP_GAP_MM / X0_MM["liquidArgon"]
    X0_eff = (ESP_ABS_MM + ESP_GAP_MM) / dt
    t_centro = (np.arange(N_CAMADAS) + 0.5) * dt
    dEdt = media / dt
    dEdt_err = erro_media / dt

    # ------------------------------------------------------------------
    # (e) contenção
    # ------------------------------------------------------------------
    por_vol = df.groupby(["EventID", "Volume"])["Edep_MeV"].sum().unstack(fill_value=0.0)
    por_vol = por_vol.reindex(index=range(n_ev), columns=[0, 1], fill_value=0.0)
    E_abs, E_gap = por_vol[0].values, por_vol[1].values
    E_tot = E_abs + E_gap

    res = {
        "material": mat, "n_eventos": n_ev, "E_feixe_MeV": E_feixe,
        "dt_X0_por_camada": dt, "X0_eff_mm": X0_eff,
        "t_centro": t_centro.tolist(), "dEdt": dEdt.tolist(), "dEdt_err": dEdt_err.tolist(),
        "media_camada_MeV": media.tolist(), "desvio_camada_MeV": desvio.tolist(),
        "media_por_registro_MeV": base.reindex(range(N_CAMADAS)).tolist(),
        "registros_por_camada": n_reg.tolist(),
        "E_tot_media_MeV": E_tot.mean(), "E_tot_desvio_MeV": E_tot.std(ddof=1),
        "E_abs_media_MeV": E_abs.mean(), "E_gap_media_MeV": E_gap.mean(),
        "frac_tot": E_tot.mean() / E_feixe, "frac_abs": E_abs.mean() / E_feixe,
        "frac_gap": E_gap.mean() / E_feixe,
        "fracao_amostragem": E_gap.mean() / E_tot.mean(),
        "frac_ultima_camada": media[-1] / media.sum(),
    }

    # ------------------------------------------------------------------
    # (d) ajuste da Eq. (2)
    # ------------------------------------------------------------------
    t_max_teo = np.log(E_feixe / EC_MEV[mat]) - 0.5
    res["t_max_teorico"] = t_max_teo
    ajuste_ok = False
    if t_centro[-1] > 3.0:     # só faz sentido se o calorímetro tiver vários X0
        popt, pcov = curve_fit(perfil_gama, t_centro, dEdt, p0=[E_feixe, 4.0, 0.5],
                               sigma=dEdt_err, absolute_sigma=True,
                               bounds=([0, 1.01, 0.01], [3 * E_feixe, 50, 5]), maxfev=20000)
        perr = np.sqrt(np.diag(pcov))
        E0, a, b = popt
        J = np.array([0.0, 1.0 / b, -(a - 1) / b ** 2])   # derivadas de tmax = (a-1)/b
        tmax, tmax_err = (a - 1) / b, float(np.sqrt(J @ pcov @ J))
        chi2 = float(np.sum(((dEdt - perfil_gama(t_centro, *popt)) / dEdt_err) ** 2))
        t_fim = N_CAMADAS * dt
        vaz = 1.0 - gammainc(a, b * t_fim)   # fração do perfil ajustado além do calorímetro
        res.update({"E0": E0, "E0_err": perr[0], "a": a, "a_err": perr[1], "b": b,
                    "b_err": perr[2], "t_max": tmax, "t_max_err": tmax_err,
                    "chi2": chi2, "ndof": N_CAMADAS - 3, "vazamento_ajuste": vaz})
        ajuste_ok = True

    # ------------------------------------------------------------------
    # Figuras
    # ------------------------------------------------------------------
    rot_mat = {"G4_Pb": "Pb", "G4_WATER": "água"}[mat]
    titulo = f"{n_ev} e$^-$ de {args.energia_gev:g} GeV, absorvedor de {rot_mat}"

    # (a) x (b)  (feito para o absorvedor de Pb, itens a e b)
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
    ax[0].plot(t_base, base.values, "o-", color="gray")
    ax[0].set_xlabel(r"Profundidade [$X_0$] (código-base: camada $\times$ 10 mm / 5,6 mm)")
    ax[0].set_ylabel(r"$\langle E_\mathrm{dep}\rangle$ por registro (MeV)")
    ax[0].set_title("(a) Código-base: média por registro (hit)")
    ax[0].grid(alpha=0.3)
    ax[1].errorbar(np.arange(N_CAMADAS), media, yerr=desvio, fmt="none", ecolor="lightsteelblue",
                   elinewidth=8, label="desvio padrão entre eventos")
    ax[1].errorbar(np.arange(N_CAMADAS), media, yerr=erro_media, fmt="o-", color="C0", capsize=3,
                   label="média $\\pm$ erro da média")
    ax[1].set_xlabel("Camada")
    ax[1].set_ylabel("Energia depositada por camada por evento (MeV)")
    ax[1].set_title("(b) Corrigido: soma por camada em cada evento")
    ax[1].legend()
    ax[1].grid(alpha=0.3)
    fig.suptitle(titulo)
    fig.tight_layout()
    if mat == "G4_Pb":
        fig.savefig(args.saida + "_codigo_base_vs_corrigido.png", dpi=130)
    plt.close(fig)

    # (c) + (d)
    fig, ax = plt.subplots(figsize=(8, 5.2))
    ax.errorbar(t_centro, dEdt, yerr=dEdt_err, xerr=dt / 2, fmt="o", color="k", capsize=2,
                label=f"Geant4 (camada = {dt:.3f} $X_0$)")
    if ajuste_ok:
        tt = np.linspace(1e-3, max(3 * res["t_max"], t_centro[-1] + dt), 400)
        ax.plot(tt, perfil_gama(tt, res["E0"], res["a"], res["b"]), "r-",
                label=(f"ajuste Eq. (2): a = {res['a']:.2f}, b = {res['b']:.3f}\n"
                       f"$t_\\max$ = {res['t_max']:.2f} $\\pm$ {res['t_max_err']:.2f} $X_0$, "
                       f"$\\chi^2$/ndof = {res['chi2']:.1f}/{res['ndof']}"))
        ax.axvline(res["t_max"], color="r", ls=":")
    ax.axvline(t_max_teo, color="b", ls="--", label=f"Eq. (1): $t_\\max$ = {t_max_teo:.2f} $X_0$")
    ax.axvspan(N_CAMADAS * dt, ax.get_xlim()[1] if ajuste_ok else N_CAMADAS * dt * 1.2,
               color="gray", alpha=0.15, label="fora do calorímetro")
    ax.set_xlabel(r"Profundidade $t = z/X_0^\mathrm{eff}$ [$X_0$]"
                  f"  ($X_0^\\mathrm{{eff}}$ = {X0_eff:.2f} mm)")
    ax.set_ylabel(r"$\langle dE/dt \rangle$ (MeV / $X_0$)")
    ax.set_title(f"Perfil longitudinal: {titulo}")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(args.saida + ".png", dpi=130)
    plt.close(fig)

    with open(args.saida + ".json", "w") as f:
        json.dump(res, f, indent=2, default=float)

    print(json.dumps({k: v for k, v in res.items() if not isinstance(v, list)}, indent=2,
                     default=float))


def comparar(args):
    r = [json.load(open(f)) for f in args.comparar]
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
    for res, cor in zip(r, ["C0", "C1"]):
        rot = {"G4_Pb": "Pb", "G4_WATER": "água"}[res["material"]]
        camadas = np.arange(len(res["media_camada_MeV"])) + 0.5
        ax[0].errorbar(camadas * 15.0, res["media_camada_MeV"],
                       yerr=np.array(res["dEdt_err"]) * res["dt_X0_por_camada"], fmt="o-",
                       color=cor, capsize=2, label=f"absorvedor de {rot}")
        ax[1].errorbar(res["t_centro"], res["dEdt"], yerr=res["dEdt_err"], fmt="o-", color=cor,
                       capsize=2,
                       label=f"{rot}: camada = {res['dt_X0_por_camada']:.3f} $X_0$, "
                             f"total = {10 * res['dt_X0_por_camada']:.2f} $X_0$")
    ax[0].set_yscale("log")
    ax[0].set_xlabel("Profundidade z (mm)")
    ax[0].set_ylabel("Energia por camada por evento (MeV)")
    ax[0].set_title("Em milímetros")
    ax[1].set_xscale("log")
    ax[1].set_yscale("log")
    ax[1].set_xlabel(r"Profundidade [$X_0^\mathrm{eff}$ de cada calorímetro]")
    ax[1].set_ylabel(r"$\langle dE/dt\rangle$ (MeV / $X_0$)")
    ax[1].set_title("Em unidades de $X_0$")
    for a in ax:
        a.legend(fontsize=9)
        a.grid(alpha=0.3, which="both")
    fig.suptitle("Elétrons de 10 GeV: comparação entre absorvedores de Pb e de água")
    fig.tight_layout()
    fig.savefig(args.saida + ".png", dpi=130)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("-i", "--entrada", help="padrão (glob) dos CSV da ntuple CaloHits")
    p.add_argument("-o", "--saida", required=True, help="prefixo dos arquivos de saída")
    p.add_argument("--material", default="G4_Pb", choices=["G4_Pb", "G4_WATER"])
    p.add_argument("--energia-gev", type=float, default=10.0, help="energia do feixe (GeV)")
    p.add_argument("--neventos", type=int, default=None,
                   help="número de eventos simulados (padrão: maior EventID + 1)")
    p.add_argument("--comparar", nargs=2, metavar="JSON",
                   help="compara dois resultados (.json) já produzidos")
    args = p.parse_args()
    if args.comparar:
        comparar(args)
    else:
        if not args.entrada:
            p.error("--entrada é obrigatório")
        analisar(args)


if __name__ == "__main__":
    main()
