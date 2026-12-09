"""Lecture du dataset de pieces et pseudo-annotation.

Le dataset (datasete/coins_count_values.csv) ne donne que le NOMBRE de pieces
par image, pas leur position. Or un SVM a besoin d'exemples "piece" et
"pas piece". On les fabrique par pseudo-annotation :

  1. On genere les cercles candidats (Hough tres sensible).
  2. On classe les candidats selon leur "support de contour" (part du
     perimetre qui tombe sur un vrai bord Canny) et on applique une NMS.
  3. On garde les N premiers, ou N est le nombre VRAI de pieces donne par
     le CSV. Si ces N cercles sont nets (support moyen suffisant), l'image
     est acceptee : ces cercles deviennent les exemples positifs.
  4. Tous les autres candidats qui ne chevauchent pas un positif deviennent
     des exemples negatifs "difficiles" (bords interieurs, reflets, motifs...).
"""

import csv
import os
import random
from collections import defaultdict

import numpy as np

from .candidates import _pretraiter, generer_candidats, gradients, support_contour, nms_cercles, chevauchent

RACINE_PROJET = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CSV_DEFAUT = os.path.join(RACINE_PROJET, "datasete", "coins_count_values.csv")
IMAGES_DEFAUT = os.path.join(RACINE_PROJET, "datasete", "coins_images", "coins_images")


def lire_dataset(csv_path=CSV_DEFAUT, dossier_images=IMAGES_DEFAUT):
    """Retourne [{chemin, dossier, image, n_vrai}, ...] pour les images presentes sur le disque."""
    lignes = []
    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            chemin = os.path.join(dossier_images, row["folder"], row["image_name"])
            if os.path.isfile(chemin):
                lignes.append(dict(chemin=chemin, dossier=row["folder"],
                                   image=row["image_name"], n_vrai=int(row["coins_count"])))
    return lignes


def decouper_train_val_test(lignes, p_val=0.15, p_test=0.15, graine=42):
    """Split stratifie par dossier (pays) : chaque pays est present dans les 3 ensembles."""
    par_dossier = defaultdict(list)
    for l in lignes:
        par_dossier[l["dossier"]].append(l)
    rng = random.Random(graine)
    train, val, test = [], [], []
    for d in sorted(par_dossier):
        items = sorted(par_dossier[d], key=lambda l: l["image"])
        rng.shuffle(items)
        n = len(items)
        n_test, n_val = int(round(n * p_test)), int(round(n * p_val))
        test += items[:n_test]
        val += items[n_test:n_test + n_val]
        train += items[n_test + n_val:]
    return train, val, test


def score_contour(bgr, cercles):
    """Support de contour de chaque candidat (calcule a l'echelle de travail)."""
    flou, _canny, k = _pretraiter(bgr)
    grad = gradients(flou)
    return [support_contour(grad, x * k, y * k, r * k) for x, y, r in cercles]


def pseudo_annoter(bgr, n_vrai, cercles=None, support_min=0.75):
    """Retourne (positifs, negatifs, accepte).

    positifs : les n_vrai cercles les plus nets (apres NMS)
    negatifs : candidats ne chevauchant aucun positif
    accepte  : False si l'image est trop ambigue pour servir a l'entrainement
    """
    if cercles is None:
        cercles = generer_candidats(bgr)
    if not cercles:
        return [], [], False
    supports = np.array(score_contour(bgr, cercles))
    rayons = np.array([c[2] for c in cercles])
    # leger bonus aux grands rayons : prefere le bord exterieur d'une piece
    # a son anneau interieur (pieces bimetalliques, euro...)
    score = supports * (1.0 + 0.25 * rayons / rayons.max())
    gardes, _ = nms_cercles(cercles, score)
    positifs = gardes[:n_vrai]

    accepte = len(positifs) == n_vrai
    if accepte:
        sup_pos = [supports[cercles.index(c)] for c in positifs]
        accepte = float(np.mean(sup_pos)) >= support_min and min(sup_pos) >= support_min * 0.7
        # tailles coherentes : pas un cercle minuscule au milieu de grosses pieces
        r_pos = np.array([c[2] for c in positifs])
        if len(r_pos) >= 2 and r_pos.min() < 0.25 * np.median(r_pos):
            accepte = False

    negatifs = [c for c in cercles
                if not any(chevauchent(c, p, 0.35) and 0.7 < c[2] / p[2] < 1.4 for p in positifs)]
    return positifs, negatifs, accepte
