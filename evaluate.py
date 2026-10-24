"""
Evaluation : deroulement d'episodes et calcul des metriques.

REGLE D'OR
----------
L'evaluation se fait TOUJOURS sur l'environnement non contraint, avec
politique deterministe. On mesure le cout BRUT, jamais la recompense
penalisee. Sinon un agent lagrangien qui surchauffe passe inapercu :
sa recompense penalisee a l'air excellente.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

import config
from environment import creer_env


# ----------------------------------------------------------------------
def derouler(fabrique_controleur, regime="diurne", graine=0,
             trace=False) -> dict:
    """Deroule un episode avec un controleur classique."""
    env = creer_env(regime=regime, mode="non_contraint", seed=graine)
    ctrl = fabrique_controleur() if callable(fabrique_controleur) \
        else fabrique_controleur
    if hasattr(ctrl, "reset"):
        ctrl.reset()

    obs, info = env.reset(seed=graine)
    info = {"t_entree_max": float(env.unwrapped.t_in.max())}
    return _boucle(env, lambda o, i: ctrl.agir(o, i), obs, info, trace)


def derouler_agent(modele, regime="diurne", graine=0, trace=False) -> dict:
    """Deroule un episode avec un agent Stable-Baselines3."""
    env = creer_env(regime=regime, mode="non_contraint", seed=graine)
    obs, info = env.reset(seed=graine)
    info = {"t_entree_max": float(env.unwrapped.t_in.max())}

    def politique(o, i):
        a, _ = modele.predict(o, deterministic=True)
        return a

    return _boucle(env, politique, obs, info, trace)


def _boucle(env, politique, obs, info, trace: bool) -> dict:
    energie = 0.0
    violations = 0
    puissances = []
    couts, temps, pues, cops = [], [], [], []
    journal = [] if trace else None
    action_prec = None
    variations = []
    n = 0

    while True:
        a = politique(obs, info)
        if action_prec is not None:
            variations.append(float(np.abs(np.asarray(a) - action_prec).sum()))
        action_prec = np.asarray(a, dtype=float).copy()

        obs, r, term, trunc, info = env.step(a)
        energie += info["energie"] * config.PAS_DE_TEMPS / 3.6e6   # kWh
        puissances.append(info["energie"])
        violations += info["violation"]
        couts.append(info["cost"])
        temps.append(info["t_entree_max"])
        pues.append(info["pue"])
        cops.append(info["cop"])
        n += 1

        if trace:
            journal.append({
                "pas": n,
                "heure": n * config.PAS_DE_TEMPS / 3600.0,
                "t_entree_max": info["t_entree_max"],
                "t_soufflage": info["t_soufflage"],
                "debit": info["debit"],
                "p_refroidissement_kw": info["energie"] / 1000.0,
                "p_it_kw": info["p_it"] / 1000.0,
                "pue": info["pue"],
                "cop": info["cop"],
                "cout": info["cost"],
            })
        if term or trunc:
            break

    env.close()
    temps = np.asarray(temps)
    resultat = {
        "energie_totale_kwh": float(energie),
        "energie_moyenne": float(np.mean(puissances)),   # W
        "taux_violation": violations / n,
        "cout_moyen": float(np.mean(couts)),
        "cout_max": float(np.max(couts)),
        "t_entree_max": float(temps.max()),
        "t_entree_p99": float(np.percentile(temps, 99)),
        "t_entree_moyenne": float(temps.mean()),
        "pue_moyen": float(np.mean(pues)),
        "cop_moyen": float(np.mean(cops)),
        "variation_action_moyenne": float(np.mean(variations)) if variations
        else 0.0,
        "pas": n,
    }
    if trace:
        resultat["journal"] = journal
    return resultat


# ----------------------------------------------------------------------
def agreger(runs: list[dict]) -> dict:
    """Moyenne et ecart-type sur plusieurs graines."""
    cles = [k for k in runs[0] if k != "journal"]
    out = {}
    for k in cles:
        v = [r[k] for r in runs]
        out[f"{k}_moyenne"] = float(np.mean(v))
        out[f"{k}_ecart_type"] = float(np.std(v))
    out["n_graines"] = len(runs)
    return out


def evaluer_controleur(nom: str, regime="diurne",
                       graines=None, gains_pid=None) -> dict:
    """Evalue un controleur classique sur plusieurs graines."""
    from baselines import creer_controleur, PID

    graines = graines or config.GRAINES_EVALUATION
    runs = []
    for g in graines:
        env_tmp = creer_env(regime=regime, seed=g)
        if nom == "pid" and gains_pid:
            ctrl = PID(**gains_pid)
        else:
            ctrl = creer_controleur(nom, env_tmp)
        # L'oracle a besoin de l'environnement reellement deroule :
        # on le reconstruit dans derouler, donc cas particulier.
        if nom == "oracle":
            runs.append(_derouler_oracle(regime, g))
        else:
            runs.append(derouler(ctrl, regime=regime, graine=g))
    return agreger(runs)


def _derouler_oracle(regime: str, graine: int) -> dict:
    from baselines import Oracle
    env = creer_env(regime=regime, mode="non_contraint", seed=graine)
    ctrl = Oracle(env)
    obs, info = env.reset(seed=graine)
    info = {"t_entree_max": float(env.unwrapped.t_in.max())}
    return _boucle(env, lambda o, i: ctrl.agir(o, i), obs, info, False)


def evaluer_agent(modele, regime="diurne", graines=None) -> dict:
    graines = graines or config.GRAINES_EVALUATION
    runs = [derouler_agent(modele, regime=regime, graine=g) for g in graines]
    return agreger(runs)


# ----------------------------------------------------------------------
def sauver_tableau(lignes: list[dict], nom_fichier: str) -> pd.DataFrame:
    df = pd.DataFrame(lignes)
    chemin = config.DOSSIER_RESULTS / nom_fichier
    df.to_csv(chemin, index=False)
    return df


def afficher_tableau(df: pd.DataFrame) -> None:
    cols = {
        "methode": "Methode",
        "energie_totale_kwh_moyenne": "Energie (kWh)",
        "energie_totale_kwh_ecart_type": "+/-",
        "taux_violation_moyenne": "Violations",
        "t_entree_max_moyenne": "T max (C)",
        "pue_moyen_moyenne": "PUE",
    }
    dispo = [c for c in cols if c in df.columns]
    vue = df[dispo].copy()
    vue.columns = [cols[c] for c in dispo]
    if "Violations" in vue:
        vue["Violations"] = (vue["Violations"] * 100).round(1).astype(str) + "%"
    for c in ("Energie (kWh)", "+/-", "T max (C)", "PUE"):
        if c in vue:
            vue[c] = vue[c].round(2 if c == "PUE" else 1)
    print(vue.to_string(index=False))


if __name__ == "__main__":
    from baselines import creer_controleur
    for nom in ("consigne_fixe", "ashrae", "pid"):
        r = evaluer_controleur(nom, graines=[100, 101])
        print(f"{nom:16s} E={r['energie_totale_kwh_moyenne']:7.1f} kWh  "
              f"viol={r['taux_violation_moyenne']*100:5.1f}%  "
              f"Tmax={r['t_entree_max_moyenne']:.1f}C")
