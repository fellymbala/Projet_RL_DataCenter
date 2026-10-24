"""
Preparation du jeu de donnees reel (data/dataset.csv).

ROLE EXACT DU DATASET DANS CE PROJET
------------------------------------
Un fichier historique ne peut PAS entrainer un agent d'apprentissage par
renforcement. L'agent a besoin de contrefactuels : il doit pouvoir savoir
ce qui se serait passe avec une autre consigne. Le CSV ne contient qu'une
seule trajectoire, celle du regulateur deja en place. De plus il ne
contient aucune consigne, seulement des mesures.

Le dataset sert donc a trois choses, toutes legitimes :

  1. Calibrer la courbe de COP du groupe froid utilisee par le simulateur.
  2. Fournir des conditions exterieures reelles (climat tropical GMT+8).
  3. Fournir des profils de charge realistes, normalises.

C'est ce qui distingue ce travail d'un modele invente : la physique du
simulateur est ajustee sur des mesures de terrain.

Usage :
    python data_prep.py
"""

import json

import numpy as np
import pandas as pd

import config

# Conversions
RT_EN_KW = 3.51685          # 1 tonne de refrigeration -> kW
MPH_EN_MS = 0.44704
POUCE_HG_EN_PA = 3386.389

COLONNES = {
    "Local Time (Timezone : GMT+8h)": "horodatage",
    "Chilled Water Rate (L/sec)": "debit_eau_l_s",
    "Cooling Water Temperature (C)": "t_eau_refroid_c",
    "Building Load (RT)": "charge_rt",
    "Chiller Energy Consumption (kWh)": "energie_kwh",
    "Outside Temperature (F)": "t_ext_f",
    "Dew Point (F)": "t_rosee_f",
    "Humidity (%)": "humidite_pct",
    "Wind Speed (mph)": "vent_mph",
    "Pressure (in)": "pression_inhg",
}


def f_vers_c(f):
    return (f - 32.0) * 5.0 / 9.0


def charger() -> pd.DataFrame:
    """Charge le CSV, renomme, convertit en unites SI."""
    df = pd.read_csv(config.FICHIER_DATASET)
    manquantes = set(COLONNES) - set(df.columns)
    if manquantes:
        raise ValueError(
            f"Colonnes absentes de {config.FICHIER_DATASET.name} : {manquantes}\n"
            f"Colonnes trouvees : {list(df.columns)}")
    df = df.rename(columns=COLONNES)

    df["horodatage"] = pd.to_datetime(df["horodatage"])
    df["t_ext_c"] = f_vers_c(df["t_ext_f"])
    df["t_rosee_c"] = f_vers_c(df["t_rosee_f"])
    df["vent_ms"] = df["vent_mph"] * MPH_EN_MS
    df["pression_pa"] = df["pression_inhg"] * POUCE_HG_EN_PA

    # Puissance : l'energie est donnee par pas de 30 min -> kW = kWh / 0.5 h
    df["p_groupe_froid_kw"] = df["energie_kwh"] / 0.5
    df["charge_kw"] = df["charge_rt"] * RT_EN_KW
    df["cop"] = df["charge_kw"] / df["p_groupe_froid_kw"]

    return df.sort_values("horodatage").reset_index(drop=True)


def nettoyer(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Retire les points aberrants et documente ce qui a ete retire."""
    n0 = len(df)
    rapport = {"lignes_initiales": n0}

    # Trous temporels : on les signale sans les combler artificiellement.
    attendus = pd.date_range(df.horodatage.min(), df.horodatage.max(),
                             freq="30min")
    rapport["pas_attendus"] = len(attendus)
    rapport["pas_manquants"] = len(attendus) - n0
    ecarts = df.horodatage.diff().dt.total_seconds()
    rapport["trous_sup_1h"] = int((ecarts > 3600).sum())
    rapport["plus_grand_trou_h"] = round(float(ecarts.max()) / 3600, 2)

    # COP physiquement impossible -> capteur en defaut ou arret machine
    masque = df.cop.between(1.0, 12.0) & (df.charge_rt > 0)
    rapport["lignes_cop_aberrant"] = int((~masque).sum())
    df = df[masque].copy()

    # Juin 2020 : 27 lignes seulement, periode tronquee
    avant = len(df)
    df = df[df.horodatage < "2020-06-01"].copy()
    rapport["lignes_juin_2020_retirees"] = avant - len(df)

    rapport["lignes_finales"] = len(df)
    return df.reset_index(drop=True), rapport


def calibrer_cop(df: pd.DataFrame) -> dict:
    """Ajuste le COP du groupe froid sur les mesures reelles.

    RESULTAT IMPORTANT, A CITER DANS LE MEMOIRE
    -------------------------------------------
    On teste d'abord COP = a + b * T_eau_refroidissement, qui est le
    modele attendu : le COP devrait se degrader quand la temperature de
    condensation monte. Sur ces donnees, ce modele n'explique RIEN
    (R2 proche de zero, correlation 0,01). La temperature d'eau de
    refroidissement varie trop peu (coefficient de variation 4 %) pour
    etre un facteur explicatif.

    Le facteur reel est le TAUX DE CHARGE PARTIELLE (part load ratio) :
    un groupe froid a son meilleur rendement vers 60-80 % de charge, et
    se degrade aux faibles charges. On ajuste donc un polynome du second
    degre en PLR, qui atteint R2 ~ 0,25.

    LIMITE A ASSUMER EXPLICITEMENT
    ------------------------------
    Le dataset ne contient AUCUNE consigne (ni temperature de depart
    d'eau glacee, ni consigne de soufflage). Il ne peut donc pas
    calibrer la relation entre la consigne et le COP, qui est pourtant
    le coeur du compromis energie / securite.
    Cette relation vient de la thermodynamique (facteur de Carnot), pas
    des donnees. Voir environment.py, fonction cop().
    """
    y = df["cop"].to_numpy()

    # Modele 1 (rejete) : dependance a la temperature d'eau
    x_eau = df["t_eau_refroid_c"].to_numpy()
    b_eau, a_eau = np.polyfit(x_eau, y, 1)
    r2_eau = 1.0 - (np.sum((y - (a_eau + b_eau * x_eau)) ** 2)
                    / np.sum((y - y.mean()) ** 2))

    # Modele 2 (retenu) : dependance au taux de charge partielle
    plr = (df["charge_rt"] / df["charge_rt"].max()).to_numpy()
    X = np.column_stack([np.ones(len(plr)), plr, plr ** 2])
    coeffs, *_ = np.linalg.lstsq(X, y, rcond=None)
    pred = X @ coeffs
    r2_plr = 1.0 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2)

    return {
        "modele_retenu": "COP = c0 + c1*PLR + c2*PLR^2",
        "cop_c0": float(coeffs[0]),
        "cop_c1": float(coeffs[1]),
        "cop_c2": float(coeffs[2]),
        "cop_r2_plr": float(r2_plr),
        "modele_rejete": "COP = a + b*T_eau_refroidissement",
        "cop_r2_t_eau": float(r2_eau),
        "correlation_cop_t_eau": float(np.corrcoef(x_eau, y)[0, 1]),
        "cop_moyen": float(y.mean()),
        "cop_min": float(y.min()),
        "cop_max": float(y.max()),
        "plr_min": float(plr.min()),
        "plr_max": float(plr.max()),
        "kw_par_rt_moyen": float((df.p_groupe_froid_kw / df.charge_rt).mean()),
    }


def profil_horaire(df: pd.DataFrame) -> dict:
    """Profil journalier moyen de charge, normalise entre 0 et 1.

    Sert de forme de reference pour le regime 'diurne' du simulateur.
    """
    h = df.groupby(df.horodatage.dt.hour)["charge_rt"].mean()
    h = h.reindex(range(24)).interpolate().bfill().ffill()
    norm = (h - h.min()) / (h.max() - h.min())
    return {
        "charge_horaire_normalisee": [round(float(v), 4) for v in norm],
        "charge_rt_min": float(h.min()),
        "charge_rt_max": float(h.max()),
        "amplitude_relative": float(h.max() / h.min()),
    }


def statistiques_meteo(df: pd.DataFrame) -> dict:
    return {
        "t_ext_moyenne_c": float(df.t_ext_c.mean()),
        "t_ext_min_c": float(df.t_ext_c.min()),
        "t_ext_max_c": float(df.t_ext_c.max()),
        "t_ext_ecart_type_c": float(df.t_ext_c.std()),
        "humidite_moyenne_pct": float(df.humidite_pct.mean()),
        "debut": str(df.horodatage.min()),
        "fin": str(df.horodatage.max()),
    }


def preparer(verbeux: bool = True) -> dict:
    """Chaine complete. Ecrit results/calibration.json et renvoie le dict."""
    df = charger()
    df, rapport = nettoyer(df)

    params = {
        "nettoyage": rapport,
        "cop": calibrer_cop(df),
        "charge": profil_horaire(df),
        "meteo": statistiques_meteo(df),
    }

    chemin = config.DOSSIER_RESULTS / "calibration.json"
    with open(chemin, "w", encoding="utf-8") as f:
        json.dump(params, f, indent=2, ensure_ascii=False)

    # Serie nettoyee, utile pour les graphiques
    df.to_csv(config.DOSSIER_RESULTS / "dataset_nettoye.csv", index=False)

    if verbeux:
        afficher(params)
    return params


def afficher(p: dict) -> None:
    n, c, ch, m = p["nettoyage"], p["cop"], p["charge"], p["meteo"]
    print("=" * 66)
    print("PREPARATION DU JEU DE DONNEES")
    print("=" * 66)
    print(f"  Periode            : {m['debut'][:10]} -> {m['fin'][:10]}")
    print(f"  Lignes             : {n['lignes_initiales']} -> "
          f"{n['lignes_finales']}")
    print(f"  Pas manquants      : {n['pas_manquants']} "
          f"({n['trous_sup_1h']} trous > 1 h, max "
          f"{n['plus_grand_trou_h']} h)")
    print(f"  COP aberrants      : {n['lignes_cop_aberrant']}")
    print()
    print(f"  COP moyen          : {c['cop_moyen']:.2f} "
          f"(de {c['cop_min']:.2f} a {c['cop_max']:.2f})")
    print(f"  kW/RT moyen        : {c['kw_par_rt_moyen']:.3f}")
    print(f"  Modele REJETE      : COP ~ T_eau_refroidissement  "
          f"(R2 = {c['cop_r2_t_eau']:.3f}, correlation "
          f"{c['correlation_cop_t_eau']:+.3f})")
    print(f"  Modele RETENU      : COP = {c['cop_c0']:.3f} "
          f"{c['cop_c1']:+.3f}*PLR {c['cop_c2']:+.3f}*PLR^2   "
          f"(R2 = {c['cop_r2_plr']:.3f})")
    print()
    print(f"  T exterieure       : {m['t_ext_min_c']:.1f} a "
          f"{m['t_ext_max_c']:.1f} C (moyenne {m['t_ext_moyenne_c']:.1f} C)")
    print(f"  Amplitude de charge: x{ch['amplitude_relative']:.2f} "
          f"entre creux et pointe")
    print()
    print(f"  Ecrit : results/calibration.json, results/dataset_nettoye.csv")
    print("=" * 66)


if __name__ == "__main__":
    preparer()
