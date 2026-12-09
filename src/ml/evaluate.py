"""Evaluation du comptage sur l'ensemble de TEST et comparaison des methodes.

Methodes comparees :
  - HOG + SVM (nouveau modele entraine)
  - Hough seul (detecteur de cercles existant, reglages par defaut de l'interface)
  - AUTO (moteur existant du projet)

Metriques de comptage (par rapport au CSV de verite terrain) :
  - MAE  : erreur absolue moyenne |n_predit - n_vrai|
  - RMSE : racine de l'erreur quadratique moyenne
  - % exact : images ou le comptage est parfait
  - % a +-1 : images ou l'erreur est d'au plus une piece
"""

import csv
import json
import os
from collections import defaultdict

import cv2
import numpy as np

from .hog_svm import CACHE_DEFAUT, candidats_image


def _methode_hog_svm(modele, cache_dir):
    def f(bgr, ligne):
        cercles = candidats_image(ligne["chemin"], bgr, cache_dir)
        return len(modele.compter(bgr, cercles)[0])
    return f


def _reduire(bgr, dim_max=800):
    """Les methodes existantes travaillent a pleine resolution : sur les photos
    4032x3024 du dataset, Hough prend plusieurs minutes. Pour la comparaison,
    on les applique sur l'image reduite a 800 px max (comme le fait AUTO)."""
    h, w = bgr.shape[:2]
    k = dim_max / max(h, w)
    if k >= 1.0:
        return bgr
    return cv2.resize(bgr, (int(w * k), int(h * k)), interpolation=cv2.INTER_AREA)


def _methode_hough():
    from ..detectors import detect_cercles

    def f(bgr, _ligne):
        return detect_cercles(_reduire(bgr), 28, 70, 40)["n"]
    return f


def _methode_auto():
    from ..auto_engine import recherche_auto

    def f(bgr, _ligne):
        r = recherche_auto(_reduire(bgr))
        return 0 if r is None else int(r["n"])
    return f


def metriques(vrais, preds):
    vrais, preds = np.asarray(vrais), np.asarray(preds)
    err = preds - vrais
    return dict(
        n_images=int(len(vrais)),
        mae=round(float(np.mean(np.abs(err))), 3),
        rmse=round(float(np.sqrt(np.mean(err ** 2))), 3),
        exact_pct=round(100.0 * float(np.mean(err == 0)), 1),
        a_un_pres_pct=round(100.0 * float(np.mean(np.abs(err) <= 1)), 1),
        biais=round(float(np.mean(err)), 3),
    )


def evaluer(modele, lignes_test, avec_auto=True, avec_hough=True,
            cache_dir=CACHE_DEFAUT, log=print, progress=None):
    """Retourne (resume, predictions).

    resume = {methode: {global: metriques, par_dossier: {dossier: metriques}}}
    predictions = [{dossier, image, n_vrai, <methode>: n_predit, ...}, ...]
    """
    methodes = {"HOG+SVM": _methode_hog_svm(modele, cache_dir)}
    if avec_hough:
        methodes["Hough seul"] = _methode_hough()
    if avec_auto:
        methodes["AUTO (existant)"] = _methode_auto()

    predictions = []
    for i, l in enumerate(lignes_test):
        bgr = cv2.imread(l["chemin"])
        p = dict(dossier=l["dossier"], image=l["image"], n_vrai=l["n_vrai"])
        for nom, f in methodes.items():
            try:
                p[nom] = int(f(bgr, l))
            except Exception:
                p[nom] = 0
        predictions.append(p)
        if progress:
            progress(i + 1, len(lignes_test))

    resume = {}
    for nom in methodes:
        par = defaultdict(lambda: ([], []))
        for p in predictions:
            par[p["dossier"]][0].append(p["n_vrai"])
            par[p["dossier"]][1].append(p[nom])
        resume[nom] = dict(
            global_=metriques([p["n_vrai"] for p in predictions], [p[nom] for p in predictions]),
            par_dossier={d: metriques(*par[d]) for d in sorted(par)},
        )
        g = resume[nom]["global_"]
        log(f"{nom:<16} MAE={g['mae']:.2f}  RMSE={g['rmse']:.2f}  "
            f"exact={g['exact_pct']:.1f}%  +-1={g['a_un_pres_pct']:.1f}%")
    return resume, predictions


def sauver_resultats(resume, predictions, rapport_entrainement, dossier_sortie):
    """Ecrit metrics.json, predictions_test.csv, comparaison.csv et un graphique."""
    os.makedirs(dossier_sortie, exist_ok=True)
    methodes = list(resume)

    with open(os.path.join(dossier_sortie, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(dict(entrainement=rapport_entrainement, test=resume), f, indent=2, ensure_ascii=False)

    with open(os.path.join(dossier_sortie, "predictions_test.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["dossier", "image", "n_vrai"] + methodes)
        for p in predictions:
            w.writerow([p["dossier"], p["image"], p["n_vrai"]] + [p[m] for m in methodes])

    dossiers = list(next(iter(resume.values()))["par_dossier"])
    with open(os.path.join(dossier_sortie, "comparaison.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["methode", "dossier", "n_images", "mae", "rmse", "exact_pct", "a_un_pres_pct", "biais"])
        for m in methodes:
            for d in ["TOUT"] + dossiers:
                g = resume[m]["global_"] if d == "TOUT" else resume[m]["par_dossier"][d]
                w.writerow([m, d, g["n_images"], g["mae"], g["rmse"], g["exact_pct"],
                            g["a_un_pres_pct"], g["biais"]])

    _graphique(resume, os.path.join(dossier_sortie, "comparaison_mae.png"))
    return dossier_sortie


def _graphique(resume, chemin):
    figure_comparaison(resume).savefig(chemin)


def figure_comparaison(resume):
    """Figure matplotlib : MAE par pays et par methode."""
    from matplotlib.figure import Figure

    methodes = list(resume)
    dossiers = list(next(iter(resume.values()))["par_dossier"])
    etiquettes = ["TOUT"] + [d.replace("_coins", "") for d in dossiers]
    couleurs = ["#2a78d6", "#9aa3ad", "#d68a2a", "#5a9e5a"]
    # mise en page "constrained" : les axes se recalent si la fenetre change de taille
    fig = Figure(figsize=(9, 4.2), dpi=120, layout="constrained")
    ax = fig.add_subplot(1, 1, 1)
    largeur = 0.8 / len(methodes)
    x = np.arange(len(etiquettes))
    for i, m in enumerate(methodes):
        vals = [resume[m]["global_"]["mae"]] + [resume[m]["par_dossier"][d]["mae"] for d in dossiers]
        ax.bar(x + (i - (len(methodes) - 1) / 2) * largeur, vals, largeur * 0.92,
               label=m, color=couleurs[i % len(couleurs)])
    ax.set_xticks(x)
    ax.set_xticklabels(etiquettes)
    ax.set_ylabel("MAE (pieces)")
    ax.set_title("Comptage sur l'ensemble de test : plus bas = meilleur")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False)
    return fig
