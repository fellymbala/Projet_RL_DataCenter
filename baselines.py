"""
Controleurs de reference.

Un agent d'apprentissage par renforcement ne vaut que par ce qu'il bat.
Si la reference est mal reglee, le gain annonce est artificiel et le
travail sera conteste en soutenance.

Quatre references, par exigence croissante :

  1. ConsigneFixeFroide   pratique industrielle : on sur-refroidit par
                          securite, en permanence
  2. ReglesASHRAE         plage recommandee ASHRAE TC9.9 [18, 27] C
  3. PID                  regulation sur la temperature d'entree maximale
  4. Oracle               recherche exhaustive du meilleur couple a chaque
                          pas, en connaissant le modele. Borne superieure
                          de ce qui est atteignable.

L'oracle est la reference la plus utile : il permet de dire "l'agent
recupere X % de l'optimum accessible", ce qui est bien plus fort que
"l'agent bat le PID".
"""

from __future__ import annotations

import numpy as np

import config


def _normaliser(t_souffl: float, debit: float) -> np.ndarray:
    a0 = 2 * (t_souffl - config.T_SOUFFLAGE_MIN) / (
        config.T_SOUFFLAGE_MAX - config.T_SOUFFLAGE_MIN) - 1
    a1 = 2 * (debit - config.DEBIT_MIN) / (
        config.DEBIT_MAX - config.DEBIT_MIN) - 1
    return np.array([np.clip(a0, -1, 1), np.clip(a1, -1, 1)], dtype=np.float32)


# ----------------------------------------------------------------------
class ConsigneFixeFroide:
    """Souffle froid et fort, en permanence. La pratique reelle.

    Sans visibilite sur ce qui se passe reellement dans la salle, un
    exploitant prend une marge de securite large. L'energie gaspillee
    par cette marge est exactement le gisement que l'agent doit
    recuperer.
    """

    nom = "Consigne fixe (18 C, debit 0,90)"

    def __init__(self, t_souffl=18.0, debit=0.90):
        self.t, self.f = t_souffl, debit

    def reset(self):
        pass

    def agir(self, obs=None, info=None):
        return _normaliser(self.t, self.f)


class ReglesASHRAE:
    """Regles statiques fondees sur la plage ASHRAE TC9.9 (2016).

    Vise le milieu de la plage recommandee [18, 27] C et ajuste le
    debit par paliers selon l'ecart constate.
    """

    nom = "Regles ASHRAE TC9.9"

    def __init__(self, cible=None):
        self.cible = cible if cible is not None else (
            config.T_RECOMMANDEE_MIN + config.T_LIMITE) / 2
        self.reset()

    def reset(self):
        self.t_souffl = 20.0
        self.f = 0.70

    def agir(self, obs=None, info=None):
        if info is None:
            return _normaliser(self.t_souffl, self.f)
        t_max = info["t_entree_max"]
        if t_max > config.T_LIMITE - 0.5:
            self.t_souffl = max(config.T_SOUFFLAGE_MIN, self.t_souffl - 1.0)
            self.f = min(config.DEBIT_MAX, self.f + 0.10)
        elif t_max < self.cible - 1.0:
            self.t_souffl = min(config.T_SOUFFLAGE_MAX, self.t_souffl + 0.5)
            self.f = max(config.DEBIT_MIN, self.f - 0.05)
        return _normaliser(self.t_souffl, self.f)


class PID:
    """Regulateur PID sur la temperature d'entree maximale.

    Les gains ci-dessous ont ete regles par balayage (voir la fonction
    regler_pid plus bas). Ce reglage DOIT etre documente dans le
    memoire : un PID bacle invalide toute la comparaison.
    """

    nom = "PID regle"

    def __init__(self, cible=None, kp=0.80, ki=0.02, kd=0.10, marge=1.5):
        self.cible = (config.T_LIMITE - marge) if cible is None else cible
        self.kp, self.ki, self.kd = kp, ki, kd
        self.reset()

    def reset(self):
        self.integrale = 0.0
        self.err_prec = 0.0
        self.t_souffl = 20.0

    def agir(self, obs=None, info=None):
        if info is None:
            return _normaliser(self.t_souffl, 0.70)
        err = self.cible - info["t_entree_max"]   # > 0 : on peut rechauffer
        self.integrale = float(np.clip(self.integrale + err, -50, 50))
        deriv = err - self.err_prec
        self.err_prec = err

        u = self.kp * err + self.ki * self.integrale + self.kd * deriv
        self.t_souffl = float(np.clip(self.t_souffl + 0.5 * u,
                                      config.T_SOUFFLAGE_MIN,
                                      config.T_SOUFFLAGE_MAX))
        debit = float(np.clip(0.55 - 0.12 * u,
                              config.DEBIT_MIN, config.DEBIT_MAX))
        return _normaliser(self.t_souffl, debit)


class Oracle:
    """Borne superieure : connait le modele et cherche le meilleur couple.

    A chaque pas, balaie une grille d'actions, simule le resultat en
    regime etabli, et retient l'action la moins energivore parmi celles
    qui respectent la contrainte.

    Ce n'est PAS un controleur realisable : il triche en connaissant la
    physique exacte et la charge courante. Il sert de plafond.
    """

    nom = "Oracle (borne superieure)"

    def __init__(self, env, n_grille=12):
        self.env = env.unwrapped if hasattr(env, "unwrapped") else env
        self.grille_t = np.linspace(config.T_SOUFFLAGE_MIN,
                                    config.T_SOUFFLAGE_MAX, n_grille)
        self.grille_f = np.linspace(config.DEBIT_MIN,
                                    config.DEBIT_MAX, n_grille)

    def reset(self):
        pass

    def agir(self, obs=None, info=None):
        e = self.env
        p = e._puissance_racks(e.k)

        meilleur, cout_min = None, np.inf
        repli, marge_max = None, -np.inf

        for t in self.grille_t:
            for f in self.grille_f:
                t_in = e._entrees_regime_etabli(p, t, f)
                t_max = float(t_in.max())
                pv, pg, _ = e._puissances(p, t, f, t_in)
                energie = pv + pg
                if t_max <= config.T_LIMITE:
                    if energie < cout_min:
                        cout_min, meilleur = energie, (t, f)
                else:
                    marge = -(t_max - config.T_LIMITE)
                    if marge > marge_max:
                        marge_max, repli = marge, (t, f)

        t, f = meilleur if meilleur is not None else repli
        return _normaliser(t, f)


# ----------------------------------------------------------------------
CONTROLEURS = {
    "consigne_fixe": ConsigneFixeFroide,
    "ashrae": ReglesASHRAE,
    "pid": PID,
    "oracle": Oracle,
}


def creer_controleur(nom: str, env=None):
    if nom not in CONTROLEURS:
        raise ValueError(f"controleur inconnu : {nom}. "
                         f"Disponibles : {list(CONTROLEURS)}")
    cls = CONTROLEURS[nom]
    return cls(env) if nom == "oracle" else cls()


# ----------------------------------------------------------------------
def regler_pid(regime="diurne", graines=(0, 1, 2), verbeux=True) -> dict:
    """Balayage des gains du PID.

    Critere : energie minimale PARMI les reglages sans violation.
    Un reglage qui viole la contrainte est elimine, quelle que soit
    son economie.
    """
    from evaluate import derouler  # import tardif : evite un cycle

    meilleurs, energie_min = None, np.inf
    resultats = []

    for kp in (0.4, 0.8, 1.2):
        for ki in (0.0, 0.02, 0.05):
            for kd in (0.0, 0.1, 0.3):
                es, vs = [], []
                for g in graines:
                    r = derouler(lambda: PID(kp=kp, ki=ki, kd=kd),
                                 regime=regime, graine=g)
                    es.append(r["energie_moyenne"])
                    vs.append(r["taux_violation"])
                e, v = float(np.mean(es)), float(np.mean(vs))
                resultats.append({"kp": kp, "ki": ki, "kd": kd,
                                  "energie": e, "violation": v})
                if v == 0.0 and e < energie_min:
                    energie_min, meilleurs = e, {"kp": kp, "ki": ki, "kd": kd}

    if verbeux:
        print(f"  Reglage PID retenu : {meilleurs} "
              f"(energie moyenne {energie_min:.1f} W, 0 violation)")
    return {"meilleurs_gains": meilleurs, "energie": energie_min,
            "balayage": resultats}


if __name__ == "__main__":
    print(regler_pid()["meilleurs_gains"])
