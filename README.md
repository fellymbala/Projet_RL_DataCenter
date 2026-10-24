# Contrôle thermique adaptatif d'un centre de données par apprentissage par renforcement profond sous contraintes

Agent d'apprentissage par renforcement profond (PPO et SAC) qui règle le refroidissement d'une salle informatique simulée : il minimise l'énergie consommée tout en respectant la limite thermique ASHRAE TC9.9 de 27 °C.

---

## Ce que le projet démontre

La sécurité thermique est habituellement traitée en ajoutant un terme de pénalité à la récompense, avec un poids réglé à la main. Cette approche n'offre aucune garantie et ne se transfère pas d'un scénario à l'autre.

Ce projet formule le problème en **processus de décision markovien sous contraintes (CMDP)** :

```
récompense  r = − énergie_refroidissement        (objectif seul)
coût        c = max(0, T_entrée_max − 27 °C)     (contrainte, séparée)
```

Le coût n'est jamais additionné à la récompense. Un multiplicateur de Lagrange adaptatif applique la contrainte.

**Résultat attendu :** l'agent non contraint économise l'énergie mais viole la contrainte (cela démontre le problème) ; l'agent lagrangien atteint une économie comparable avec un taux de violation proche de zéro (cela démontre la solution).

---

## Installation (Windows 11 + Visual Studio Code)

### 1. Python

Python 3.11 ou supérieur.

```powershell
winget install Python.Python.3.11
```

### 2. Environnement virtuel

Depuis le dossier `Projet` :

```powershell
py -3.11 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Si PowerShell refuse l'activation :

```powershell
Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
```

### 3. Visual Studio Code

1. Extensions à installer : **Python** (ms-python.python).
2. `Ctrl+Shift+P` → **Python: Select Interpreter** → choisir `.venv`.
3. Ouvrir un terminal intégré (`Ctrl+ö`) : le préfixe `(.venv)` doit apparaître.

---

## Utilisation

### Vérification de la chaîne (environ 2 minutes)

```powershell
python main.py --rapide
```

À lancer **en premier, toujours**. Budget d'entraînement réduit : les chiffres ne sont pas exploitables, mais si la chaîne casse, vous le savez en deux minutes au lieu de six heures.

### Campagne complète

```powershell
python main.py
```

Quatre configurations (PPO et SAC, contraint et non contraint) sur cinq graines, plus les quatre contrôleurs de référence. Comptez plusieurs heures.

### Étape par étape

```powershell
python main.py --etape 1    # préparation et calibration du dataset
python main.py --etape 2    # vérifications physiques du simulateur
python main.py --etape 3    # contrôleurs de référence
python main.py --etape 4    # entraînement des agents
python main.py --etape 5    # comparaison et graphiques
```

### Un entraînement isolé

```powershell
python train.py --algo sac --mode non_contraint --graine 0
python train.py --algo sac --mode lagrangien    --graine 0
python train.py --algo ppo --mode non_contraint --graine 0
python train.py --algo ppo --mode lagrangien    --graine 0
```

### Suivi en direct

```powershell
tensorboard --logdir results/runs
```

Puis ouvrir `http://localhost:6006`. Surveiller en priorité `securite/taux_violation` et `securite/lambda`.

---

## Arborescence

```
Projet/
├── config.py        tous les paramètres réglables
├── data_prep.py     nettoyage et calibration sur le jeu de données réel
├── environment.py   simulateur Gymnasium + wrapper lagrangien
├── baselines.py     consigne fixe, règles ASHRAE, PID, oracle
├── train.py         entraînement PPO et SAC
├── evaluate.py      déroulement d'épisodes et métriques
├── plots.py         figures du mémoire
├── main.py          point d'entrée, chaîne complète
├── data/
│   └── dataset.csv  mesures réelles d'une centrale frigorifique
├── plots/           figures générées
├── results/         tableaux, modèles, journaux TensorBoard
├── requirements.txt
├── README.md
└── .gitignore
```

---

## Rôle exact du jeu de données

`data/dataset.csv` contient 13 615 mesures semi-horaires d'une centrale frigorifique en climat tropical (GMT+8), d'août 2019 à mai 2020.

**Un fichier historique ne peut pas entraîner un agent d'apprentissage par renforcement.** L'agent a besoin de contrefactuels : il doit savoir ce qui se serait passé avec une autre consigne. Le CSV ne contient qu'une seule trajectoire, celle du régulateur déjà en place, et aucune consigne.

Le dataset sert donc à trois choses, toutes légitimes :

| Usage | Ce que cela apporte |
|---|---|
| Calibration du COP | COP = f(taux de charge partielle), R² = 0,25 |
| Profil de charge | forme journalière réelle, amplitude ×1,46 |
| Conditions extérieures | climat tropical, 22,8 à 33,9 °C |

C'est ce qui distingue ce travail d'un modèle inventé : la physique du simulateur est ajustée sur des mesures de terrain.

### Deux résultats de calibration à citer dans le mémoire

1. **Le modèle attendu est rejeté.** `COP = a + b × T_eau_refroidissement` n'explique rien (R² = 0,000, corrélation 0,009). La température d'eau de refroidissement varie trop peu pour être explicative.
2. **Le facteur réel est le taux de charge partielle.** Un polynôme du second degré atteint R² = 0,25.

### Limite à assumer explicitement

Le dataset ne contient **aucune consigne**. Il ne peut donc pas calibrer la relation entre consigne de soufflage et COP, qui est pourtant le cœur du compromis énergie/sécurité. Cette relation vient du facteur de Carnot, c'est-à-dire de la thermodynamique, pas des données. Voir `environment.py`, fonction `cop()`.

---

## Modèle physique du simulateur

**Recirculation d'air.** La température d'entrée d'un rack ne dépend pas seulement de sa propre puissance : une partie de l'air chaud sortant des racks voisins revient à son entrée. Modélisé par une matrice d'interférence `D`, avec le système résolu en `x = (I − D)⁻¹ D p`.

**Inertie thermique** du premier ordre, constante de temps 120 s.

**Énergie.** Ventilateur en cube du débit (lois de similitude), groupe froid dont le COP combine la dépendance au taux de charge (calibrée) et la dépendance à la consigne (Carnot).

Les valeurs de la matrice de recirculation sont **provisoires**. Pour les remplacer rigoureusement : simuler en CFD l'injection de puissance sur un seul rack à la fois, mesurer l'élévation de température d'entrée sur tous les racks, remplir la colonne correspondante.

---

## Contrôleurs de référence

Un agent ne vaut que par ce qu'il bat. Une référence mal réglée invalide toute la comparaison.

| Référence | Rôle |
|---|---|
| Consigne fixe 18 °C | la pratique industrielle réelle, conservatrice |
| Règles ASHRAE TC9.9 | ajustement par paliers dans la plage [18, 27] °C |
| PID réglé | gains obtenus par balayage, voir `results/reglage_pid.json` |
| Oracle | connaît le modèle, cherche l'optimum sûr à chaque pas |

L'oracle est la référence la plus utile : il permet d'écrire « l'agent récupère X % de l'optimum accessible », ce qui est bien plus fort que « l'agent bat le PID ».

---

## Résultats produits

| Fichier | Contenu |
|---|---|
| `results/comparaison.csv` | tableau principal du mémoire |
| `results/references.csv` | contrôleurs classiques |
| `results/agents_detail.csv` | une ligne par entraînement |
| `results/agents_resume.csv` | agrégé par configuration |
| `results/calibration.json` | paramètres issus du dataset |
| `results/reglage_pid.json` | balayage des gains du PID |
| `plots/calibration_dataset.png` | apport du dataset réel |
| `plots/comparaison_energie.png` | énergie et violations par méthode |
| `plots/trajectoires.png` | température et consignes sur 24 h |
| `plots/compromis.png` | front énergie / sécurité |
| `plots/apprentissage.png` | courbes d'entraînement |

---

## Trois pièges à surveiller

**Ne jamais conclure sans ouvrir `plots/trajectoires.png`.** Un agent dont la courbe de température est absurde exploite le simulateur, même si sa récompense est excellente.

**Si l'agent non contraint ne viole jamais après entraînement complet**, le scénario est trop facile : il n'y a pas de problème à résoudre, donc pas de mémoire. Durcir le scénario en abaissant `T_LIMITE` ou en augmentant `P_RACK_MAX` dans `config.py`.

**Un résultat sur une seule graine n'est pas un résultat.** Cinq graines minimum, moyenne et écart-type systématiques.

---

## Pourquoi SAC en principal et PPO en comparaison

SAC est hors-politique : il stocke chaque transition dans un tampon de rejeu et la réutilise des dizaines de fois. PPO est sur-politique : il jette ses données après chaque mise à jour. À qualité de politique égale, SAC demande environ trois à quatre fois moins de pas d'environnement.

PPO reste obligatoire comme point de comparaison : c'est la référence de la littérature.

---

## Extension possible : Sinergym

Ce simulateur Python tourne nativement sous Windows et ne demande aucune installation lourde. Pour une validation sur un moteur de simulation thermique reconnu, [Sinergym](https://github.com/ugr-sail/sinergym) propose une interface Gymnasium sur EnergyPlus avec un modèle de data center déjà construit (`Eplus-datacenter-mixed-continuous-stochastic-v1`). Il demande Python 3.12 et passe par Docker sous Windows.

La formulation CMDP, les contrôleurs de référence et le protocole d'évaluation de ce dépôt se transposent sans modification : seul `environment.py` change.

---

## Références

- Campoy-Nieves, A. *et al.* « Sinergym – A virtual testbed for building energy optimization with Reinforcement Learning ». *Energy and Buildings*, 327:115075, 2025.
- ASHRAE TC9.9, *Data Center Power Equipment Thermal Guidelines and Best Practices*, 2016.
- Lazic, N. *et al.* « Data center cooling using model-predictive control ». NeurIPS, 2018.
- Achiam, J., Held, D., Tamar, A., Abbeel, P. « Constrained Policy Optimization ». ICML, 2017.
- Haarnoja, T. *et al.* « Soft Actor-Critic: Off-Policy Maximum Entropy Deep Reinforcement Learning ». ICML, 2018.
- Schulman, J. *et al.* « Proximal Policy Optimization Algorithms ». arXiv:1707.06347, 2017.
