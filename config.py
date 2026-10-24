"""
Parametres du projet. Tout ce qui se regle est ici, nulle part ailleurs.

Projet : Agent d'apprentissage par renforcement profond pour le controle
thermique adaptatif du refroidissement des centres de donnees.
"""

from pathlib import Path

# ----------------------------------------------------------------------
# Chemins
# ----------------------------------------------------------------------
RACINE = Path(__file__).parent
DOSSIER_DATA = RACINE / "data"
DOSSIER_PLOTS = RACINE / "plots"
DOSSIER_RESULTS = RACINE / "results"
FICHIER_DATASET = DOSSIER_DATA / "dataset.csv"

for d in (DOSSIER_DATA, DOSSIER_PLOTS, DOSSIER_RESULTS):
    d.mkdir(exist_ok=True)


# ----------------------------------------------------------------------
# Salle informatique simulee
# ----------------------------------------------------------------------
N_RACKS = 5                    # nombre de racks
P_RACK_MAX = 8000.0            # W dissipes par rack a 100 % d'utilisation
P_RACK_IDLE = 0.35             # fraction de P_RACK_MAX au repos

# Recirculation d'air : valeurs provisoires, a remplacer par une
# identification CFD si le projet va jusque-la. Voir environment.py.
RECIRC_PROPRE = 0.06           # part de l'air chaud d'un rack revenant a lui
RECIRC_VOISIN = 0.035          # part revenant aux racks adjacents

TAU_THERMIQUE = 120.0          # constante de temps du 1er ordre, en secondes


# ----------------------------------------------------------------------
# Systeme de refroidissement (actionneurs)
# ----------------------------------------------------------------------
T_SOUFFLAGE_MIN = 16.0         # C
T_SOUFFLAGE_MAX = 28.0         # C
DEBIT_MIN = 0.25               # fraction du debit nominal
DEBIT_MAX = 1.00
DEBIT_NOMINAL = 4.0            # kg/s d'air au total
P_VENTILATEUR_NOMINAL = 3500.0  # W a debit nominal (loi en cube)


# ----------------------------------------------------------------------
# Contrainte thermique — ASHRAE TC9.9 (2016)
# ----------------------------------------------------------------------
# Plage recommandee en entree d'equipement : 18 a 27 C.
# C'est la borne haute qui fait office de contrainte de securite.
T_LIMITE = 27.0                # C
T_RECOMMANDEE_MIN = 18.0       # C


# ----------------------------------------------------------------------
# Simulation
# ----------------------------------------------------------------------
PAS_DE_TEMPS = 300.0           # secondes entre deux decisions (5 min)
DUREE_EPISODE_H = 24.0         # heures par episode
LONGUEUR_HISTORIQUE = 3        # observations empilees (inertie thermique)
POIDS_LISSAGE = 0.02           # penalite sur la variation d'action


# ----------------------------------------------------------------------
# Entrainement
# ----------------------------------------------------------------------
GRAINES = [0, 1, 2, 3, 4]      # 5 graines : minimum pour un resultat valide
PAS_SAC = 60_000               # SAC est hors-politique : il lui en faut moins
PAS_PPO = 200_000              # PPO est sur-politique : il lui en faut plus

HYPERPARAMS_SAC = dict(
    buffer_size=200_000,
    batch_size=256,
    learning_starts=2_000,
    tau=0.005,
    gamma=0.99,
    train_freq=1,
    gradient_steps=1,
    learning_rate=3e-4,
    ent_coef="auto",
    policy_kwargs=dict(net_arch=[256, 256]),
)

HYPERPARAMS_PPO = dict(
    n_steps=2048,
    batch_size=256,
    n_epochs=10,
    gamma=0.99,
    gae_lambda=0.95,
    learning_rate=3e-4,
    clip_range=0.2,
    ent_coef=0.005,
    policy_kwargs=dict(net_arch=[256, 256]),
)


# ----------------------------------------------------------------------
# Formulation CMDP (processus de decision markovien sous contraintes)
# ----------------------------------------------------------------------
# recompense = - energie            (objectif seul)
# cout       = max(0, T - T_LIMITE) (contrainte, JAMAIS dans la recompense)
#
# Mode "lagrangien" : un multiplicateur adaptatif applique la contrainte.
# Mode "non_contraint" : aucune penalite. Sert a demontrer le probleme.
BUDGET_COUT = 0.0              # cout moyen tolere, en K au-dessus du seuil
LAGRANGIEN_LR = 1e-3           # pas de montee du multiplicateur
LAGRANGIEN_LAMBDA_INIT = 1.0
LAGRANGIEN_LAMBDA_MAX = 100.0
LAGRANGIEN_FENETRE = 2000      # pas entre deux mises a jour de lambda


# ----------------------------------------------------------------------
# Evaluation
# ----------------------------------------------------------------------
GRAINES_EVALUATION = [100, 101, 102, 103, 104]  # disjointes de GRAINES
REGIMES = ["stationnaire", "diurne", "rafales"]
