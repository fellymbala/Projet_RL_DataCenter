"""
Graphiques du memoire. Tout est ecrit dans plots/.

Cinq figures :
  1. calibration_dataset.png  ce que le jeu de donnees reel apporte
  2. comparaison_energie.png  energie et violations par methode
  3. trajectoires.png         temperature et consignes sur 24 h
  4. compromis.png            front energie / securite
  5. apprentissage.png        courbes d'entrainement (si disponibles)
"""

from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")           # pas d'affichage : ecriture directe en PNG
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config

plt.rcParams.update({
    "figure.dpi": 130,
    "savefig.dpi": 160,
    "savefig.bbox": "tight",
    "font.size": 9,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

COULEURS = {
    "consigne_fixe": "#9aa0a6",
    "ashrae": "#4c8dae",
    "pid": "#e8a33d",
    "oracle": "#2f9e44",
    "non_contraint": "#d64545",
    "lagrangien": "#5b4ec7",
}


def _couleur(nom: str) -> str:
    n = nom.lower()
    for cle, c in COULEURS.items():
        if cle in n:
            return c
    return "#777777"


# ----------------------------------------------------------------------
def figure_calibration():
    """Ce que le jeu de donnees reel apporte au simulateur."""
    chemin = config.DOSSIER_RESULTS / "dataset_nettoye.csv"
    if not chemin.exists():
        print("  (figure_calibration ignoree : lancez data_prep.py)")
        return
    d = pd.read_csv(chemin, parse_dates=["horodatage"])

    fig, ax = plt.subplots(1, 3, figsize=(12, 3.4))

    h = d.groupby(d.horodatage.dt.hour)["charge_rt"].mean()
    ax[0].plot(h.index, h.values, color="#4c8dae", lw=2)
    ax[0].fill_between(h.index, h.values, alpha=0.15, color="#4c8dae")
    ax[0].set(xlabel="Heure locale", ylabel="Charge (RT)",
              title="Profil journalier mesure")

    plr = d.charge_rt / d.charge_rt.max()
    ax[1].scatter(plr, d.cop, s=2, alpha=0.08, color="#4c8dae")
    xs = np.linspace(plr.min(), plr.max(), 100)
    cal = json.loads((config.DOSSIER_RESULTS / "calibration.json")
                     .read_text(encoding="utf-8"))["cop"]
    ys = cal["cop_c0"] + cal["cop_c1"] * xs + cal["cop_c2"] * xs ** 2
    ax[1].plot(xs, ys, color="#d64545", lw=2,
               label=f"ajustement (R2 = {cal['cop_r2_plr']:.2f})")
    ax[1].set(xlabel="Taux de charge partielle", ylabel="COP",
              title="COP calibre sur les mesures", ylim=(0, 12))
    ax[1].legend(fontsize=7)

    ax[2].hist(d.t_ext_c, bins=40, color="#2f9e44", alpha=0.75)
    ax[2].set(xlabel="Temperature exterieure (C)", ylabel="Occurrences",
              title="Climat tropical GMT+8")

    fig.suptitle("Apport du jeu de donnees reel au simulateur", y=1.04)
    fig.savefig(config.DOSSIER_PLOTS / "calibration_dataset.png")
    plt.close(fig)
    print("  plots/calibration_dataset.png")


# ----------------------------------------------------------------------
def figure_comparaison(df: pd.DataFrame):
    """Energie et taux de violation, par methode."""
    if df is None or df.empty:
        return
    d = df.sort_values("energie_totale_kwh_moyenne")
    noms = d["methode"].tolist()
    e = d["energie_totale_kwh_moyenne"].to_numpy()
    err = d.get("energie_totale_kwh_ecart_type",
                pd.Series(np.zeros(len(d)))).to_numpy()
    v = d["taux_violation_moyenne"].to_numpy() * 100
    cols = [_couleur(n) for n in noms]
    y = np.arange(len(d))

    fig, ax = plt.subplots(1, 2, figsize=(11, 0.45 * len(d) + 2.4))

    ax[0].barh(y, e, xerr=err, color=cols, alpha=0.85,
               error_kw=dict(lw=1, capsize=3))
    ax[0].set_yticks(y, noms)
    ax[0].invert_yaxis()
    ax[0].set(xlabel="Energie de refroidissement (kWh / 24 h)",
              title="Consommation")

    ax[1].barh(y, v, color=cols, alpha=0.85)
    ax[1].set_yticks(y, [])
    ax[1].invert_yaxis()
    ax[1].set(xlabel="Pas de temps au-dessus de 27 C (%)",
              title="Violations de la contrainte")
    ax[1].axvline(0, color="#2f9e44", lw=1.5, ls="--")

    fig.suptitle("Energie contre securite thermique — "
                 f"moyennes sur {int(d.get('n_graines', pd.Series([5])).iloc[0])} graines",
                 y=1.02)
    fig.savefig(config.DOSSIER_PLOTS / "comparaison_energie.png")
    plt.close(fig)
    print("  plots/comparaison_energie.png")


# ----------------------------------------------------------------------
def figure_trajectoires(traces: dict[str, list[dict]]):
    """Temperature, consignes et puissance sur 24 h.

    C'est LA figure qui permet de detecter un agent qui exploite le
    simulateur. Ne jamais conclure sans l'avoir regardee.
    """
    if not traces:
        return
    fig, ax = plt.subplots(3, 1, figsize=(10, 7.5), sharex=True)

    for nom, j in traces.items():
        t = [p["heure"] for p in j]
        c = _couleur(nom)
        ax[0].plot(t, [p["t_entree_max"] for p in j], label=nom, lw=1.5,
                   color=c)
        ax[1].plot(t, [p["t_soufflage"] for p in j], lw=1.5, color=c)
        ax[2].plot(t, [p["p_refroidissement_kw"] for p in j], lw=1.5, color=c)

    ax[0].axhline(config.T_LIMITE, color="#d64545", ls="--", lw=1.5,
                  label=f"limite ASHRAE {config.T_LIMITE:.0f} C")
    ax[0].axhspan(config.T_LIMITE, ax[0].get_ylim()[1], color="#d64545",
                  alpha=0.06)
    ax[0].set(ylabel="T entree max (C)",
              title="Trajectoires sur un episode de 24 h")
    ax[0].legend(fontsize=7, ncol=2)

    ax[1].set(ylabel="Consigne de soufflage (C)")
    ax[2].set(ylabel="Puissance refroidissement (kW)",
              xlabel="Heure de l'episode")

    fig.savefig(config.DOSSIER_PLOTS / "trajectoires.png")
    plt.close(fig)
    print("  plots/trajectoires.png")


# ----------------------------------------------------------------------
def figure_compromis(df: pd.DataFrame):
    """Front energie / securite : chaque methode est un point."""
    if df is None or df.empty:
        return
    fig, ax = plt.subplots(figsize=(7, 5))
    for _, r in df.iterrows():
        x = r["taux_violation_moyenne"] * 100
        y = r["energie_totale_kwh_moyenne"]
        ax.scatter(x, y, s=120, color=_couleur(r["methode"]),
                   edgecolor="white", lw=1.5, zorder=3)
        ax.annotate(r["methode"], (x, y), textcoords="offset points",
                    xytext=(8, 5), fontsize=7.5)

    ax.set(xlabel="Taux de violation (%)",
           ylabel="Energie de refroidissement (kWh / 24 h)",
           title="Compromis energie / securite")
    ax.axvline(0, color="#2f9e44", ls="--", lw=1.5, alpha=0.7)
    ax.text(0.3, ax.get_ylim()[1] * 0.98, "zone sure",
            fontsize=7.5, color="#2f9e44", va="top")
    fig.savefig(config.DOSSIER_PLOTS / "compromis.png")
    plt.close(fig)
    print("  plots/compromis.png")


# ----------------------------------------------------------------------
def figure_apprentissage():
    """Courbes d'entrainement lues depuis les journaux Monitor."""
    racine = config.DOSSIER_RESULTS / "runs"
    if not racine.exists():
        return
    fichiers = sorted(racine.glob("*/*monitor.csv"))
    if not fichiers:
        return

    fig, ax = plt.subplots(figsize=(9, 4.5))
    for f in fichiers:
        try:
            d = pd.read_csv(f, skiprows=1)
        except Exception:
            continue
        if "r" not in d or len(d) < 3:
            continue
        nom = f.parent.name
        lissee = d["r"].rolling(max(3, len(d) // 20), min_periods=1).mean()
        ax.plot(np.arange(len(lissee)), lissee, lw=1.3, label=nom,
                color=_couleur(nom), alpha=0.85)

    ax.set(xlabel="Episode", ylabel="Recompense par episode (lissee)",
           title="Courbes d'apprentissage")
    ax.legend(fontsize=7, ncol=2)
    fig.savefig(config.DOSSIER_PLOTS / "apprentissage.png")
    plt.close(fig)
    print("  plots/apprentissage.png")


# ----------------------------------------------------------------------
def tout_tracer(df=None, traces=None):
    print("Graphiques :")
    figure_calibration()
    if df is None:
        chemin = config.DOSSIER_RESULTS / "comparaison.csv"
        df = pd.read_csv(chemin) if chemin.exists() else None
    figure_comparaison(df)
    figure_trajectoires(traces or {})
    figure_compromis(df)
    figure_apprentissage()


if __name__ == "__main__":
    tout_tracer()
