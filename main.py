"""
Point d'entree : execute la chaine complete du projet.

    python main.py --rapide     verification en ~10 min (budget reduit)
    python main.py              campagne complete (plusieurs heures)
    python main.py --etape 3    une seule etape

ETAPES
  1. Preparation et calibration du jeu de donnees reel
  2. Verifications physiques du simulateur
  3. Reglage et evaluation des controleurs de reference
  4. Entrainement des agents PPO et SAC (contraint et non contraint)
  5. Comparaison, trajectoires et graphiques

LANCEZ TOUJOURS --rapide EN PREMIER. Si la chaine ne tient pas sur un
budget reduit, elle ne tiendra pas davantage sur le budget complet, et
vous l'aurez su en dix minutes au lieu de six heures.
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd

import config


SEPARATEUR = "=" * 72


def titre(n: int, texte: str) -> None:
    print(f"\n{SEPARATEUR}\nETAPE {n} — {texte}\n{SEPARATEUR}")


# ----------------------------------------------------------------------
def etape_1_donnees() -> dict:
    titre(1, "Preparation et calibration du jeu de donnees")
    import data_prep
    return data_prep.preparer()


def etape_2_verifications() -> bool:
    """Sanity checks physiques. Un agent apprend a exploiter les bugs."""
    titre(2, "Verifications physiques du simulateur")
    from environment import creer_env

    ok = True

    # 1. Au regime etabli, la temperature d'entree reste au-dessus du
    #    soufflage. Pendant un transitoire elle peut passer dessous :
    #    c'est l'inertie, pas un bug.
    env = creer_env("stationnaire", seed=0)
    env.reset(seed=0)
    for _ in range(300):
        _, _, _, _, info = env.step(np.array([0.0, 0.0]))
    ecart = env.unwrapped.t_in.min() - info["t_soufflage"]
    if ecart < -1e-6:
        ok = False
        print(f"  ECHEC  T_entree < T_soufflage au regime etabli")
    else:
        print(f"  OK     T_entree >= T_soufflage (ecart min {ecart:.2f} K)")

    # 2. Plus de debit refroidit davantage
    temps = {}
    for f in (-1.0, 1.0):
        env = creer_env("stationnaire", seed=1)
        env.reset(seed=1)
        for _ in range(200):
            env.step(np.array([0.0, f]))
        temps[f] = float(env.unwrapped.t_in.max())
    if temps[1.0] < temps[-1.0]:
        print(f"  OK     debit fort {temps[1.0]:.1f} C < "
              f"debit faible {temps[-1.0]:.1f} C")
    else:
        ok = False
        print("  ECHEC  monotonie du debit violee")

    # 3. Souffler plus chaud coute moins cher (effet COP)
    couts = []
    for a0 in np.linspace(-1, 1, 5):
        env = creer_env("stationnaire", seed=2)
        env.reset(seed=2)
        tot = 0.0
        for _ in range(200):
            _, _, _, _, info = env.step(np.array([a0, 0.2]))
            tot += info["energie"]
        couts.append(tot / 200)
    if couts[0] > couts[-1]:
        print("  OK     P_refroidissement decroit avec T_soufflage : "
              + " ".join(f"{c/1000:.1f}" for c in couts) + " kW")
    else:
        ok = False
        print("  ECHEC  modele COP incoherent")

    # 4. Le compromis existe : l'optimum energetique doit violer
    env = creer_env("diurne", seed=3)
    env.reset(seed=3)
    viol = n = 0
    while True:
        _, _, te, tr, info = env.step(np.array([1.0, -1.0]))
        viol += info["violation"]
        n += 1
        if te or tr:
            break
    taux = viol / n
    if taux > 0.5:
        print(f"  OK     l'optimum energetique viole {taux*100:.0f} % "
              "du temps : il y a bien un probleme a resoudre")
    else:
        ok = False
        print(f"  ECHEC  l'optimum energetique ne viole que "
              f"{taux*100:.0f} % du temps. Scenario trop facile : "
              "durcissez-le (seuil plus bas ou charge plus forte).")

    return ok


def etape_3_references(rapide: bool) -> pd.DataFrame:
    titre(3, "Controleurs de reference")
    from baselines import regler_pid
    from evaluate import evaluer_controleur, sauver_tableau

    graines = config.GRAINES_EVALUATION[:2] if rapide \
        else config.GRAINES_EVALUATION

    print("  Reglage du PID par balayage des gains ...")
    reglage = regler_pid(graines=graines[:2])
    gains = reglage["meilleurs_gains"] or {}
    with open(config.DOSSIER_RESULTS / "reglage_pid.json", "w",
              encoding="utf-8") as f:
        json.dump(reglage, f, indent=2)

    noms = ["consigne_fixe", "ashrae", "pid", "oracle"]
    etiquettes = {
        "consigne_fixe": "Consigne fixe (18 C)",
        "ashrae": "Regles ASHRAE TC9.9",
        "pid": "PID regle",
        "oracle": "Oracle (borne sup.)",
    }
    lignes = []
    for nom in noms:
        t0 = time.perf_counter()
        r = evaluer_controleur(nom, graines=graines,
                               gains_pid=gains if nom == "pid" else None)
        r["methode"] = etiquettes[nom]
        r["categorie"] = "reference"
        lignes.append(r)
        print(f"  {etiquettes[nom]:24s} "
              f"E = {r['energie_totale_kwh_moyenne']:6.1f} kWh | "
              f"viol = {r['taux_violation_moyenne']*100:5.1f} % | "
              f"T max = {r['t_entree_max_moyenne']:5.1f} C "
              f"({time.perf_counter()-t0:.0f} s)")

    return sauver_tableau(lignes, "references.csv")


def etape_4_agents(rapide: bool) -> pd.DataFrame | None:
    titre(4, "Entrainement des agents PPO et SAC")
    try:
        from train import entrainer_tout, resumer
    except ImportError as e:
        print(f"  Stable-Baselines3 indisponible ({e}).")
        print("  Installez-le : pip install stable-baselines3[extra]")
        return None

    from evaluate import sauver_tableau

    if rapide:
        graines, pas_sac, pas_ppo = [0], 3_000, 6_000
        print("  Mode rapide : 1 graine, budget reduit. "
              "Les resultats ne sont PAS exploitables, "
              "c'est une verification de chaine.")
    else:
        graines, pas_sac, pas_ppo = config.GRAINES, None, None

    lignes = entrainer_tout(graines=graines, pas_sac=pas_sac,
                            pas_ppo=pas_ppo)
    sauver_tableau(lignes, "agents_detail.csv")
    resume = resumer(lignes)
    for r in resume:
        r["categorie"] = "agent"
    return sauver_tableau(resume, "agents_resume.csv")


def etape_5_synthese(df_ref, df_agents, rapide: bool) -> None:
    titre(5, "Comparaison et graphiques")
    from evaluate import sauver_tableau, afficher_tableau, derouler, \
        derouler_agent, _derouler_oracle
    from baselines import PID, ConsigneFixeFroide
    import plots

    parties = [d for d in (df_ref, df_agents) if d is not None
               and not d.empty]
    df = pd.concat(parties, ignore_index=True) if parties else pd.DataFrame()
    if not df.empty:
        df = df.sort_values("energie_totale_kwh_moyenne")
        sauver_tableau(df.to_dict("records"), "comparaison.csv")
        print()
        afficher_tableau(df)

    # Trajectoires sur un episode, pour la figure de controle
    print("\n  Trajectoires sur 24 h ...")
    traces = {}
    g = config.GRAINES_EVALUATION[0]
    traces["Consigne fixe"] = derouler(ConsigneFixeFroide(), graine=g,
                                       trace=True)["journal"]
    gains = {}
    chemin = config.DOSSIER_RESULTS / "reglage_pid.json"
    if chemin.exists():
        gains = json.loads(chemin.read_text()).get("meilleurs_gains") or {}
    traces["PID"] = derouler(PID(**gains), graine=g, trace=True)["journal"]

    for algo in ("sac", "ppo"):
        for mode in ("non_contraint", "lagrangien"):
            d = config.DOSSIER_RESULTS / "runs" / f"{algo}_{mode}_graine0"
            fichier = d / "modele.zip"
            if not fichier.exists():
                continue
            try:
                from stable_baselines3 import PPO, SAC
                cls = SAC if algo == "sac" else PPO
                m = cls.load(str(d / "modele"))
                traces[f"{algo.upper()} {mode}"] = derouler_agent(
                    m, graine=g, trace=True)["journal"]
            except Exception as e:
                print(f"    ({algo} {mode} non charge : {e})")

    plots.tout_tracer(df if not df.empty else None, traces)

    print(f"\n{SEPARATEUR}")
    print("TERMINE")
    print(SEPARATEUR)
    print("  results/comparaison.csv   tableau principal du memoire")
    print("  results/references.csv    controleurs classiques")
    print("  results/agents_*.csv      agents, detail et resume")
    print("  results/calibration.json  parametres issus du dataset reel")
    print("  plots/*.png               figures")
    print("\n  AVANT DE CONCLURE : ouvrez plots/trajectoires.png.")
    print("  Un agent dont la courbe de temperature est absurde exploite")
    print("  le simulateur, meme si sa recompense est excellente.")
    if rapide:
        print("\n  Mode rapide : ces chiffres ne sont pas exploitables.")
        print("  Relancez sans --rapide pour la campagne reelle.")


# ----------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(
        description="Controle thermique adaptatif d'un centre de donnees "
                    "par apprentissage par renforcement profond sous "
                    "contraintes.")
    ap.add_argument("--rapide", action="store_true",
                    help="budget reduit, pour verifier la chaine")
    ap.add_argument("--etape", type=int, choices=[1, 2, 3, 4, 5],
                    help="n'executer qu'une etape")
    args = ap.parse_args()

    t0 = time.perf_counter()
    df_ref = df_agents = None

    faire = (lambda n: args.etape is None or args.etape == n)

    if faire(1):
        etape_1_donnees()
    if faire(2):
        if not etape_2_verifications() and args.etape is None:
            print("\n  Une verification a echoue. Corrigez le simulateur "
                  "avant d'entrainer quoi que ce soit.")
            return
    if faire(3):
        df_ref = etape_3_references(args.rapide)
    if faire(4):
        df_agents = etape_4_agents(args.rapide)
    if faire(5):
        if df_ref is None:
            c = config.DOSSIER_RESULTS / "references.csv"
            df_ref = pd.read_csv(c) if c.exists() else None
        if df_agents is None:
            c = config.DOSSIER_RESULTS / "agents_resume.csv"
            df_agents = pd.read_csv(c) if c.exists() else None
        etape_5_synthese(df_ref, df_agents, args.rapide)

    print(f"\n  Duree totale : {(time.perf_counter()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()
