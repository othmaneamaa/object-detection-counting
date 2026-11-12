"""Entraînement / calibration des critères géométriques nominaux (Sujet 10, étape 3).

Analyse un dossier d'images de référence pour déduire automatiquement les seuils
de validation de forme (aire min/max, circularité min/max, distance min entre
objets) à appliquer lors de la détection. Les seuils sont enregistrés dans un
fichier JSON utilisable par l'interface.
"""

import os
import json
import cv2
import numpy as np
from .detectors import detect_watershed


def analyser_base_de_donnees(dossier, extensions=(".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"),
                             methode="otsu", inverser=True, separer=True):
    """Parcourt toutes les images du dossier et collecte les statistiques des objets détectés.

    Retourne un dict avec :
      - aires : liste des aires détectées (px)
      - circularites : liste des circularités détectées
      - distances : distances entre centroïdes d'objets voisins (px)
      - n_images : nombre d'images traitées
      - n_objets : nombre total d'objets détectés
    """
    aires = []
    circularites = []
    distances = []
    n_images = 0

    fichiers = sorted(
        f for f in os.listdir(dossier)
        if f.lower().endswith(extensions)
    )

    for nom in fichiers:
        chemin = os.path.join(dossier, nom)
        img = cv2.imread(chemin)
        if img is None:
            continue
        n_images += 1

        # Détection watershed pour extraire objets et contours
        r = detect_watershed(img, methode, inverser, separer,
                             aire_min=50, aire_max=500000)
        for (x, y, w, h, aire) in r["objets"]:
            aires.append(aire)

        # Recalcul des circularités depuis les contours pour les stats
        gris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        flou = cv2.GaussianBlur(gris, (5, 5), 0)
        if methode == "adaptatif":
            mode = cv2.THRESH_BINARY_INV if inverser else cv2.THRESH_BINARY
            seuillee = cv2.adaptiveThreshold(flou, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                             mode, 51, 5)
        else:
            mode = cv2.THRESH_BINARY_INV if inverser else cv2.THRESH_BINARY
            _, seuillee = cv2.threshold(flou, 0, 255, mode + cv2.THRESH_OTSU)
        noyau = np.ones((5, 5), np.uint8)
        morpho = cv2.morphologyEx(cv2.morphologyEx(seuillee, cv2.MORPH_OPEN, noyau),
                                  cv2.MORPH_CLOSE, noyau)
        contours, _ = cv2.findContours(morpho, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in contours:
            if len(c) == 0:
                continue
            a = cv2.contourArea(c)
            if a < 50 or a > 500000:
                continue
            perimetre = cv2.arcLength(c, True)
            circ = 4.0 * np.pi * a / (perimetre * perimetre) if perimetre > 0 else 0.0
            circularites.append(circ)

    # Distances inter-objets (centroïdes) pour déduire la distance min
    # On utilise les boîtes détectées sur chaque image
    centroides_par_image = []
    for nom in fichiers:
        chemin = os.path.join(dossier, nom)
        img = cv2.imread(chemin)
        if img is None:
            continue
        r = detect_watershed(img, methode, inverser, separer,
                             aire_min=50, aire_max=500000)
        cents = [(x + w / 2.0, y + h / 2.0) for (x, y, w, h, _) in r["objets"]]
        centroides_par_image.append(cents)

    for cents in centroides_par_image:
        for i in range(len(cents)):
            for j in range(i + 1, len(cents)):
                d = np.hypot(cents[i][0] - cents[j][0], cents[i][1] - cents[j][1])
                distances.append(d)

    return dict(
        aires=aires,
        circularites=circularites,
        distances=distances,
        n_images=n_images,
        n_objets=len(aires),
    )


def seuils_nominaux(stats, coef_aire=0.5, coef_circ=0.8, pct_distance=10):
    """Déduit les seuils nominaux à partir des statistiques collectées.

    - aire_min / aire_max : percentiles 5 et 95 des aires, avec marge.
    - circ_min / circ_max : percentiles 5 et 95 des circularités.
    - dist_min : percentile `pct_distance` des distances inter-objets.
    """
    aires = np.array(stats["aires"], dtype=float) if stats["aires"] else np.array([100.0])
    circs = np.array(stats["circularites"], dtype=float) if stats["circularites"] else np.array([0.7])
    dists = np.array(stats["distances"], dtype=float) if stats["distances"] else np.array([50.0])

    aire_min = max(10, float(np.percentile(aires, 5)) * coef_aire)
    aire_max = float(np.percentile(aires, 95)) / max(coef_aire, 0.1)
    circ_min = max(0.0, float(np.percentile(circs, 5)) * coef_circ)
    circ_max = min(1.0, float(np.percentile(circs, 95)) / max(coef_circ, 0.1))
    dist_min = float(np.percentile(dists, pct_distance))

    return dict(
        aire_min=int(round(aire_min)),
        aire_max=int(round(aire_max)),
        circ_min=round(circ_min, 3),
        circ_max=round(circ_max, 3),
        dist_min=int(round(dist_min)),
    )


def entrainer(dossier, fichier_sortie="seuils_entrainement.json",
              methode="otsu", inverser=True, separer=True,
              coef_aire=0.5, coef_circ=0.8, pct_distance=10):
    """Entraîne les seuils sur une base de données et les enregistre dans un JSON.

    Retourne le dict des seuils nominaux.
    """
    stats = analyser_base_de_donnees(dossier,
                                     methode=methode, inverser=inverser, separer=separer)
    seuils = seuils_nominaux(stats, coef_aire=coef_aire, coef_circ=coef_circ,
                             pct_distance=pct_distance)
    seuils["n_images"] = stats["n_images"]
    seuils["n_objets"] = stats["n_objets"]
    seuils["source_dossier"] = os.path.abspath(dossier)

    with open(fichier_sortie, "w", encoding="utf-8") as f:
        json.dump(seuils, f, indent=2, ensure_ascii=False)

    return seuils


def charger_seuils(chemin="seuils_entrainement.json"):
    """Charge les seuils depuis un fichier JSON."""
    with open(chemin, "r", encoding="utf-8") as f:
        return json.load(f)