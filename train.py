"""
Entrainement des agents PPO et SAC, en version contrainte et non contrainte.

QUATRE CONFIGURATIONS, ET LA COMPARAISON EST LE MEMOIRE

    sac + non_contraint   economise l'energie MAIS viole la contrainte
    sac + lagrangien      economie comparable, violations proches de zero
    ppo + non_contraint   idem, algorithme de reference
    ppo + lagrangien      idem

POURQUOI SAC EN PRINCIPAL
-------------------------
SAC est hors-politique : il stocke chaque transition dans un tampon de
rejeu et la reutilise des dizaines de fois. PPO est sur-politique : il
jette ses donnees apres chaque mise a jour. A qualite egale, SAC demande
environ trois a quatre fois moins de pas d'environnement.
PPO reste obligatoire comme point de comparaison : c'est la reference
de la litterature.

Usage :
    python train.py --algo sac --mode non_contraint --graine 0
    python train.py --algo sac --mode lagrangien    --graine 0
    python train.py --tout                 # les 4 configs x 5 graines
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor

import config
from environment import creer_env

ALGOS = {"ppo": PPO, "sac": SAC}
HYPERPARAMS = {"ppo": config.HYPERPARAMS_PPO, "sac": config.HYPERPARAMS_SAC}
PAS_DEFAUT = {"ppo": config.PAS_PPO, "sac": config.PAS_SAC}
MODES = ["non_contraint", "lagrangien"]


# ----------------------------------------------------------------------
class JournalSecurite(BaseCallback):
    """Journalise le cout BRUT pendant l'entrainement.

    Sans cela, un agent lagrangien qui triche passe inapercu : sa
    recompense penalisee a l'air excellente alors qu'il surchauffe.
    """

    def __init__(self):
        super().__init__()
        self.t0 = None
        self.historique = []

    def _on_training_start(self):
        self.t0 = time.perf_counter()

    def _on_step(self) -> bool:
        for info in self.locals.get("infos", []):
            if "cost" in info:
                self.logger.record_mean("securite/cout", info["cost"])
                self.logger.record_mean("securite/taux_violation",
                                        info["violation"])
                self.logger.record_mean("securite/t_entree_max",
                                        info["t_entree_max"])
                self.logger.record_mean("energie/puissance", info["energie"])
                self.logger.record_mean("energie/pue", info["pue"])
                if "lambda" in info:
                    self.logger.record("securite/lambda", info["lambda"])
        if self.num_timesteps % 2000 == 0 and self.t0:
            ecoule = time.perf_counter() - self.t0
            self.logger.record("perf/pas_par_seconde",
                               self.num_timesteps / max(ecoule, 1e-6))
        return True


# ----------------------------------------------------------------------
def entrainer(algo: str, mode: str, graine: int = 0, pas: int | None = None,
              regime: str = "diurne", verbeux: int = 0) -> dict:
    """Entraine une configuration et renvoie ses metriques d'evaluation."""
    from evaluate import evaluer_agent

    if algo not in ALGOS:
        raise ValueError(f"algo inconnu : {algo}")
    if mode not in MODES:
        raise ValueError(f"mode inconnu : {mode}")

    pas = pas or PAS_DEFAUT[algo]
    etiquette = f"{algo}_{mode}_graine{graine}"
    dossier = config.DOSSIER_RESULTS / "runs" / etiquette
    dossier.mkdir(parents=True, exist_ok=True)

    env = Monitor(creer_env(regime=regime, mode=mode, seed=graine))
    env.reset(seed=graine)

    modele = ALGOS[algo]("MlpPolicy", env, seed=graine, verbose=verbeux,
                         tensorboard_log=str(dossier),
                         **HYPERPARAMS[algo])

    print(f"  {etiquette} : {pas:,} pas ...", flush=True)
    t0 = time.perf_counter()
    modele.learn(total_timesteps=pas, callback=JournalSecurite())
    duree = time.perf_counter() - t0
    modele.save(str(dossier / "modele"))
    env.close()

    # Evaluation SUR L'ENVIRONNEMENT NON CONTRAINT, politique deterministe
    metriques = evaluer_agent(modele, regime=regime)
    metriques.update({
        "methode": etiquette,
        "algo": algo,
        "mode": mode,
        "graine": graine,
        "pas_entrainement": pas,
        "duree_entrainement_s": duree,
        "pas_par_seconde": pas / duree,
    })

    with open(dossier / "evaluation.json", "w", encoding="utf-8") as f:
        json.dump(metriques, f, indent=2, ensure_ascii=False)

    print(f"    -> {duree/60:.1f} min | "
          f"E = {metriques['energie_totale_kwh_moyenne']:.1f} kWh | "
          f"violations = {metriques['taux_violation_moyenne']*100:.1f} % | "
          f"T max = {metriques['t_entree_max_moyenne']:.1f} C")
    return metriques


def entrainer_tout(graines=None, pas_sac=None, pas_ppo=None,
                   regime="diurne") -> list[dict]:
    """Les quatre configurations sur toutes les graines."""
    graines = graines or config.GRAINES
    pas = {"sac": pas_sac, "ppo": pas_ppo}
    lignes = []
    for algo in ("sac", "ppo"):
        for mode in MODES:
            for g in graines:
                lignes.append(entrainer(algo, mode, graine=g,
                                        pas=pas[algo], regime=regime))
    return lignes


def resumer(lignes: list[dict]) -> list[dict]:
    """Agrege les graines par configuration (algo, mode)."""
    import pandas as pd

    df = pd.DataFrame(lignes)
    resume = []
    for (algo, mode), grp in df.groupby(["algo", "mode"]):
        ligne = {"methode": f"{algo.upper()} {mode}", "algo": algo,
                 "mode": mode, "n_graines": len(grp)}
        for col in ("energie_totale_kwh_moyenne", "taux_violation_moyenne",
                    "t_entree_max_moyenne", "pue_moyen_moyenne",
                    "cout_moyen_moyenne"):
            if col in grp:
                base = col.replace("_moyenne", "")
                ligne[f"{base}_moyenne"] = float(grp[col].mean())
                ligne[f"{base}_ecart_type"] = float(grp[col].std(ddof=0))
        resume.append(ligne)
    return resume


# ----------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", choices=list(ALGOS))
    ap.add_argument("--mode", choices=MODES)
    ap.add_argument("--graine", type=int, default=0)
    ap.add_argument("--pas", type=int, default=None)
    ap.add_argument("--regime", default="diurne", choices=config.REGIMES)
    ap.add_argument("--tout", action="store_true",
                    help="les 4 configurations sur les 5 graines")
    args = ap.parse_args()

    if args.tout:
        lignes = entrainer_tout(regime=args.regime)
        from evaluate import sauver_tableau, afficher_tableau
        sauver_tableau(lignes, "agents_detail.csv")
        df = sauver_tableau(resumer(lignes), "agents_resume.csv")
        print()
        afficher_tableau(df)
    else:
        if not (args.algo and args.mode):
            ap.error("precisez --algo et --mode, ou utilisez --tout")
        entrainer(args.algo, args.mode, graine=args.graine, pas=args.pas,
                  regime=args.regime, verbeux=1)


if __name__ == "__main__":
    main()
