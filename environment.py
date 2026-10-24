"""
Environnement Gymnasium : salle informatique refroidie par air.

FORMULATION EN CMDP (processus de decision markovien sous contraintes)

    recompense  r = - energie_refroidissement / echelle
    cout        c = max(0, T_entree_max - 27 C)

Le cout n'est JAMAIS additionne a la recompense. Il est renvoye dans
info["cost"]. C'est ce qui permet de comparer une formulation contrainte
a une formulation non contrainte, et c'est la contribution du memoire.

MODELE PHYSIQUE
---------------
1. Recirculation d'air. La temperature d'entree d'un rack ne depend pas
   seulement de sa propre puissance : une partie de l'air chaud sortant
   des racks voisins revient a son entree. On modelise cela par une
   matrice d'interference D et on resout le systeme lineaire
       x = D (x + p)   =>   x = (I - D)^-1 D p
   ou x est l'elevation de temperature au-dessus du soufflage et p la
   montee de temperature a travers chaque rack.

2. Inertie thermique du premier ordre, constante de temps TAU.

3. Energie. Ventilateur en cube du debit (lois de similitude), groupe
   froid dont le COP vient de deux sources distinctes :
     - la dependance au taux de charge partielle, CALIBREE sur les
       mesures reelles (voir data_prep.py) ;
     - la dependance a la temperature de soufflage, issue du facteur de
       Carnot, car le dataset ne contient aucune consigne et ne peut
       donc pas calibrer cette relation.
   Cette distinction doit figurer telle quelle dans le memoire.
"""

from __future__ import annotations

import json

import numpy as np
import gymnasium as gym
from gymnasium import spaces

import config

CP_AIR = 1005.0        # J/(kg.K)
ZERO_C = 273.15        # K


# ----------------------------------------------------------------------
def charger_calibration() -> dict:
    """Lit results/calibration.json, ou renvoie des valeurs de repli."""
    chemin = config.DOSSIER_RESULTS / "calibration.json"
    if chemin.exists():
        with open(chemin, encoding="utf-8") as f:
            return json.load(f)
    return {
        "cop": {"cop_c0": 0.017, "cop_c1": 31.44, "cop_c2": -32.73,
                "cop_moyen": 7.31},
        "charge": {"charge_horaire_normalisee": None},
        "meteo": {"t_ext_moyenne_c": 28.4, "t_ext_ecart_type_c": 2.0,
                  "t_ext_min_c": 22.8, "t_ext_max_c": 33.9},
    }


def matrice_recirculation(n: int) -> np.ndarray:
    """Couplage avec soi-meme et les racks adjacents.

    VALEURS PROVISOIRES. Pour les remplacer par une identification
    rigoureuse : simuler en CFD l'injection de puissance sur un seul
    rack a la fois, mesurer l'elevation de temperature d'entree sur
    tous les racks, et remplir la colonne correspondante.
    """
    d = np.zeros((n, n))
    for i in range(n):
        d[i, i] = config.RECIRC_PROPRE
        if i > 0:
            d[i, i - 1] = config.RECIRC_VOISIN
        if i < n - 1:
            d[i, i + 1] = config.RECIRC_VOISIN
    return d


# ----------------------------------------------------------------------
class DataCenterEnv(gym.Env):
    """Salle informatique a N racks, une unite de traitement d'air.

    Observation : historique empile de (temperatures d'entree, charges
    par rack), plus encodage cyclique de l'heure, temperature
    exterieure, et consignes courantes.

    Action continue, 2 dimensions, normalisee dans [-1, 1] :
        a[0] -> temperature de soufflage     [16, 28] C
        a[1] -> fraction de debit d'air      [0.25, 1.0]
    """

    metadata = {"render_modes": []}

    def __init__(self, regime: str = "diurne", seed: int | None = None,
                 calibration: dict | None = None):
        super().__init__()
        self.regime = regime
        self.n = config.N_RACKS
        self.cal = calibration or charger_calibration()

        D = matrice_recirculation(self.n)
        self.M = np.linalg.inv(np.eye(self.n) - D) @ D

        self.n_pas = int(config.DUREE_EPISODE_H * 3600 / config.PAS_DE_TEMPS)
        self._rng = np.random.default_rng(seed)

        self.action_space = spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)
        dim = config.LONGUEUR_HISTORIQUE * (2 * self.n) + 2 + 1 + 2
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(dim,),
                                            dtype=np.float32)
        self.dim_obs = dim

        # Echelle de normalisation de la recompense : puissance de
        # refroidissement typique a pleine charge.
        self.p_ref = 0.5 * self.n * config.P_RACK_MAX

    # ------------------------------------------------------------------
    # Physique
    # ------------------------------------------------------------------
    def _denormaliser(self, a: np.ndarray) -> tuple[float, float]:
        a = np.clip(np.asarray(a, dtype=float).ravel(), -1.0, 1.0)
        t = config.T_SOUFFLAGE_MIN + (a[0] + 1) / 2 * (
            config.T_SOUFFLAGE_MAX - config.T_SOUFFLAGE_MIN)
        f = config.DEBIT_MIN + (a[1] + 1) / 2 * (
            config.DEBIT_MAX - config.DEBIT_MIN)
        return float(t), float(f)

    def _entrees_regime_etabli(self, p: np.ndarray, t_souffl: float,
                               f: float) -> np.ndarray:
        """x = (I - D)^-1 D p, avec p_i = P_i / (m_i cp)."""
        m_i = config.DEBIT_NOMINAL * f / self.n
        return t_souffl + self.M @ (p / (m_i * CP_AIR))

    def cop(self, t_souffl: float, plr: float) -> float:
        """COP du groupe froid.

        Deux contributions, de natures differentes :

        1. Dependance au taux de charge partielle : CALIBREE sur les
           mesures reelles (polynome du second degre, R2 = 0,25).

        2. Dependance a la temperature de soufflage : issue du facteur
           de Carnot. Souffler plus chaud eleve la temperature
           d'evaporation, donc le rendement. Le dataset ne contenant
           aucune consigne, cette relation NE PEUT PAS etre calibree
           sur les donnees ; elle vient de la thermodynamique.
        """
        c = self.cal["cop"]
        base = c["cop_c0"] + c["cop_c1"] * plr + c["cop_c2"] * plr ** 2
        base = float(np.clip(base, 1.5, 12.0))

        # Facteur de Carnot, normalise sur la temperature de reference
        t_cond = ZERO_C + 35.0            # condensation, supposee constante
        t_evap = ZERO_C + t_souffl - 5.0  # pincement de 5 K a l'evaporateur
        t_evap_ref = ZERO_C + 22.0 - 5.0
        carnot = t_evap / max(t_cond - t_evap, 1.0)
        carnot_ref = t_evap_ref / max(t_cond - t_evap_ref, 1.0)

        return float(np.clip(base * carnot / carnot_ref, 1.5, 14.0))

    def _puissances(self, p: np.ndarray, t_souffl: float, f: float,
                    t_in: np.ndarray) -> tuple[float, float, float]:
        m_i = config.DEBIT_NOMINAL * f / self.n
        t_out = t_in + p / (m_i * CP_AIR)
        t_reprise = float(np.mean(t_out))

        q = config.DEBIT_NOMINAL * f * CP_AIR * max(t_reprise - t_souffl, 0.0)
        plr = float(np.clip(q / (self.n * config.P_RACK_MAX), 0.0, 1.0))
        cop = self.cop(t_souffl, plr)

        p_groupe = q / cop
        p_ventil = config.P_VENTILATEUR_NOMINAL * f ** 3
        return p_ventil, p_groupe, cop

    # ------------------------------------------------------------------
    # Charge informatique
    # ------------------------------------------------------------------
    def _generer_charge(self) -> np.ndarray:
        """Profils d'utilisation CPU dans [0, 1], forme (n_pas, n_racks).

        Le regime 'diurne' reprend la FORME du profil journalier mesure
        dans data/dataset.csv, ce qui ancre le scenario dans des
        donnees reelles plutot que dans une sinusoide inventee.
        """
        t = np.arange(self.n_pas) * config.PAS_DE_TEMPS / 3600.0
        base = np.zeros((self.n_pas, self.n))

        if self.regime == "stationnaire":
            base += self._rng.uniform(0.45, 0.75, size=self.n)[None, :]

        elif self.regime == "diurne":
            profil = self.cal["charge"].get("charge_horaire_normalisee")
            if profil:
                p24 = np.asarray(profil, dtype=float)
                forme = np.interp(t % 24, np.arange(24), p24, period=24)
            else:
                forme = 0.5 + 0.5 * np.sin(2 * np.pi * (t / 24 - 0.25))
            # 0.40 au creux, 0.85 en pointe
            forme = 0.40 + 0.45 * forme
            decal = self._rng.uniform(-1.5, 1.5, size=self.n)
            for j in range(self.n):
                base[:, j] = np.interp((t + decal[j]) % 24,
                                       t % 24, forme, period=24)

        elif self.regime == "rafales":
            base += self._rng.uniform(0.30, 0.50, size=self.n)[None, :]
            n_raf = max(2, int(self.n_pas / 40))
            for _ in range(n_raf):
                i0 = int(self._rng.integers(0, self.n_pas))
                duree = int(self._rng.integers(4, 20))
                rack = int(self._rng.integers(0, self.n))
                base[i0:i0 + duree, rack] += 0.45
        else:
            raise ValueError(f"regime inconnu : {self.regime}")

        base += 0.03 * self._rng.standard_normal(base.shape)
        return np.clip(base, 0.0, 1.0)

    def _puissance_racks(self, k: int) -> np.ndarray:
        u = self.util[min(k, self.n_pas - 1)]
        return config.P_RACK_MAX * (config.P_RACK_IDLE
                                    + (1 - config.P_RACK_IDLE) * u)

    def _t_exterieure(self, k: int) -> float:
        """Temperature exterieure, statistiques du climat tropical reel."""
        m = self.cal["meteo"]
        h = (k * config.PAS_DE_TEMPS / 3600.0) % 24
        amplitude = (m["t_ext_max_c"] - m["t_ext_min_c"]) / 4.0
        return (m["t_ext_moyenne_c"]
                + amplitude * np.sin(2 * np.pi * (h - 9) / 24)
                + self._t_ext_biais)

    # ------------------------------------------------------------------
    # API Gymnasium
    # ------------------------------------------------------------------
    def _observation(self) -> np.ndarray:
        h = (self.k * config.PAS_DE_TEMPS / 3600.0) % 24
        temps = [np.sin(2 * np.pi * h / 24), np.cos(2 * np.pi * h / 24)]
        ext = [(self._t_exterieure(self.k) - 28.0) / 5.0]
        consignes = [
            (self.t_souffl - config.T_SOUFFLAGE_MIN)
            / (config.T_SOUFFLAGE_MAX - config.T_SOUFFLAGE_MIN),
            self.f,
        ]
        hist = np.concatenate(self._hist[-config.LONGUEUR_HISTORIQUE:])
        return np.concatenate([hist, temps, ext, consignes]).astype(np.float32)

    def reset(self, *, seed: int | None = None, options=None):
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self.k = 0
        self.util = self._generer_charge()
        m = self.cal["meteo"]
        self._t_ext_biais = float(self._rng.normal(
            0.0, 0.4 * m.get("t_ext_ecart_type_c", 2.0)))

        self.t_souffl = 20.0
        self.f = 0.70
        p0 = self._puissance_racks(0)
        self.t_in = self._entrees_regime_etabli(p0, self.t_souffl, self.f)

        element = np.concatenate([(self.t_in - 22.0) / 10.0,
                                  p0 / config.P_RACK_MAX])
        self._hist = [element.copy() for _ in range(config.LONGUEUR_HISTORIQUE)]
        return self._observation(), {"cost": 0.0}

    def step(self, action):
        t_new, f_new = self._denormaliser(action)
        variation = (abs(t_new - self.t_souffl)
                     / (config.T_SOUFFLAGE_MAX - config.T_SOUFFLAGE_MIN)
                     + abs(f_new - self.f)
                     / (config.DEBIT_MAX - config.DEBIT_MIN))
        self.t_souffl, self.f = t_new, f_new

        p = self._puissance_racks(self.k)
        cible = self._entrees_regime_etabli(p, self.t_souffl, self.f)
        alpha = 1.0 - np.exp(-config.PAS_DE_TEMPS / config.TAU_THERMIQUE)
        self.t_in = self.t_in + alpha * (cible - self.t_in)

        p_ventil, p_groupe, cop = self._puissances(p, self.t_souffl, self.f,
                                                   self.t_in)
        p_refroid = p_ventil + p_groupe
        p_it = float(p.sum())
        pue = (p_it + p_refroid) / p_it

        # --- CMDP : recompense et cout separes ---
        recompense = -p_refroid / self.p_ref - config.POIDS_LISSAGE * variation
        t_max = float(self.t_in.max())
        cout = max(0.0, t_max - config.T_LIMITE)

        element = np.concatenate([(self.t_in - 22.0) / 10.0,
                                  p / config.P_RACK_MAX])
        self._hist.append(element)
        self.k += 1
        tronque = self.k >= self.n_pas

        info = {
            "cost": float(cout),
            "violation": float(t_max > config.T_LIMITE),
            "t_entree_max": t_max,
            "t_entree_min": float(self.t_in.min()),
            "energie": float(p_refroid),
            "p_ventilateur": float(p_ventil),
            "p_groupe_froid": float(p_groupe),
            "p_it": p_it,
            "pue": float(pue),
            "cop": float(cop),
            "t_soufflage": self.t_souffl,
            "debit": self.f,
        }
        return self._observation(), float(recompense), False, tronque, info


# ----------------------------------------------------------------------
# Wrappers CMDP
# ----------------------------------------------------------------------
class PenaliteLagrangienne(gym.Wrapper):
    """Multiplicateur de Lagrange adaptatif.

        r_penalise = r - lambda * cout
        lambda <- clip(lambda + eta * (cout_moyen - budget), 0, lambda_max)

    Le cout brut reste disponible dans info["cost"] : c'est lui qu'il
    faut journaliser et evaluer, jamais la recompense penalisee.
    """

    def __init__(self, env, budget=None, lr=None, lam_init=None,
                 lam_max=None, fenetre=None):
        super().__init__(env)
        self.budget = config.BUDGET_COUT if budget is None else budget
        self.lr = config.LAGRANGIEN_LR if lr is None else lr
        self.lam = (config.LAGRANGIEN_LAMBDA_INIT if lam_init is None
                    else lam_init)
        self.lam_max = (config.LAGRANGIEN_LAMBDA_MAX if lam_max is None
                        else lam_max)
        self.fenetre = (config.LAGRANGIEN_FENETRE if fenetre is None
                        else fenetre)
        self._tampon = []

    def step(self, action):
        obs, r, term, trunc, info = self.env.step(action)
        cout = info.get("cost", 0.0)
        self._tampon.append(cout)
        if len(self._tampon) >= self.fenetre:
            exces = float(np.mean(self._tampon)) - self.budget
            self.lam = float(np.clip(self.lam + self.lr * exces,
                                     0.0, self.lam_max))
            self._tampon.clear()
        info["lambda"] = self.lam
        return obs, float(r - self.lam * cout), term, trunc, info


def creer_env(regime: str = "diurne", mode: str = "non_contraint",
              seed: int | None = None):
    """Fabrique l'environnement dans le mode voulu.

    mode = "non_contraint" : aucune penalite. Demontre le probleme.
    mode = "lagrangien"    : contrainte appliquee. Demontre la solution.
    """
    env = DataCenterEnv(regime=regime, seed=seed)
    if mode == "lagrangien":
        env = PenaliteLagrangienne(env)
    elif mode != "non_contraint":
        raise ValueError(f"mode inconnu : {mode}")
    return env
