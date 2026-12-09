"""Generation de cercles candidats (propositions de regions) pour le modele HOG + SVM.

Idee : la transformee de Hough est lancee en mode TRES sensible sur plusieurs
bandes de rayons. Elle propose beaucoup de cercles (vraies pieces, bords
interieurs, reflets, motifs...). C'est ensuite le classifieur HOG + SVM qui
decide quels candidats sont de vraies pieces.

Un cercle est represente par un tuple (x, y, r) en pixels de l'image d'origine.
"""

import cv2
import numpy as np

# Taille max utilisee pour chercher les candidats (vitesse)
DIM_TRAVAIL = 400


def _pretraiter(bgr):
    """Retourne (gris_flou, canny, facteur_echelle) sur une version reduite."""
    h, w = bgr.shape[:2]
    k = min(1.0, DIM_TRAVAIL / max(h, w))
    if k < 1.0:
        bgr = cv2.resize(bgr, (int(round(w * k)), int(round(h * k))),
                         interpolation=cv2.INTER_AREA)
    gris = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    gris = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gris)
    flou = cv2.medianBlur(gris, 5)
    flou = cv2.GaussianBlur(flou, (5, 5), 1.5)
    canny = cv2.Canny(flou, 40, 100)
    return flou, canny, k


def gradients(flou):
    """Gradients de Sobel (gx, gy, magnitude) d'une image en niveaux de gris."""
    gx = cv2.Sobel(flou, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(flou, cv2.CV_32F, 0, 1, ksize=3)
    return gx, gy, cv2.magnitude(gx, gy)


def support_contour(grad, x, y, r, n_points=72, mag_min=40.0, align_min=0.8):
    """Fraction du perimetre ou le gradient est fort ET radial (0..1).

    Sur le vrai bord d'une piece, le gradient est perpendiculaire au cercle
    (il pointe vers le centre ou vers l'exterieur). Sur un motif ou une
    texture, il part dans tous les sens : le score reste faible.
    On tolere +-1 px sur le rayon. Les points hors image comptent comme absents.
    """
    gx, gy, mag = grad
    h, w = mag.shape
    angles = np.linspace(0, 2 * np.pi, n_points, endpoint=False)
    ca, sa = np.cos(angles), np.sin(angles)
    bon = np.zeros(n_points, bool)
    for dr in (-1.0, 0.0, 1.0):
        xs = np.round(x + (r + dr) * ca).astype(int)
        ys = np.round(y + (r + dr) * sa).astype(int)
        ok = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
        xs_c, ys_c = np.clip(xs, 0, w - 1), np.clip(ys, 0, h - 1)
        m = mag[ys_c, xs_c]
        align = np.abs(gx[ys_c, xs_c] * ca + gy[ys_c, xs_c] * sa) / (m + 1e-6)
        bon |= ok & (m > mag_min) & (align > align_min)
    return float(bon.sum()) / n_points


def _dedoublonner(cercles):
    """Fusionne les cercles quasi identiques (meme centre, meme rayon)."""
    gardes = []
    for x, y, r in sorted(cercles, key=lambda c: -c[2]):
        doublon = False
        for gx, gy, gr in gardes:
            if (np.hypot(x - gx, y - gy) < 0.15 * max(r, gr)
                    and abs(r - gr) < 0.15 * max(r, gr)):
                doublon = True
                break
        if not doublon:
            gardes.append((x, y, r))
    return gardes


def generer_candidats(bgr, max_candidats=400):
    """Retourne la liste des cercles candidats [(x, y, r), ...] en coordonnees d'origine.

    Plusieurs bandes de rayons x plusieurs sensibilites de Hough, puis
    dedoublonnage. Volontairement sur-generateur : le SVM fait le tri.
    """
    flou, _canny, k = _pretraiter(bgr)
    h, w = flou.shape
    petit = min(h, w)
    r_min = max(6, petit // 30)
    r_max = max(r_min + 4, int(petit * 0.56))

    # bandes de rayons geometriques (Hough marche mal sur une plage trop large)
    bornes = np.unique(np.geomspace(r_min, r_max, 5).astype(int))
    cercles = []
    for a, b in zip(bornes[:-1], bornes[1:]):
        lo, hi = int(a * 0.9), int(b * 1.1)
        for param2 in (16, 24, 34):
            res = cv2.HoughCircles(flou, cv2.HOUGH_GRADIENT, dp=1.2,
                                   minDist=max(6, lo * 0.8), param1=100,
                                   param2=param2, minRadius=lo, maxRadius=hi)
            if res is not None:
                for x, y, r in res[0][:60]:
                    cercles.append((float(x), float(y), float(r)))

    cercles = _dedoublonner(cercles)[:max_candidats]
    # retour a l'echelle d'origine
    return [(x / k, y / k, r / k) for x, y, r in cercles]


def chevauchent(c1, c2, ratio=0.75):
    """Deux cercles designent le meme objet si le centre de l'un est
    (presque) dans l'autre : coins concentriques, doublons decales..."""
    x1, y1, r1 = c1
    x2, y2, r2 = c2
    d = np.hypot(x1 - x2, y1 - y2)
    # une piece ne contient jamais une autre piece : un cercle inclus dans
    # un autre est un detail (anneau, motif) du meme objet
    return d < ratio * max(r1, r2) or d + min(r1, r2) < 1.05 * max(r1, r2)


def nms_cercles(cercles, scores, seuil=None, ratio=0.75):
    """Suppression des non-maxima : garde le meilleur score, retire ceux qui chevauchent."""
    ordre = np.argsort(-np.asarray(scores))
    gardes, gardes_scores = [], []
    for i in ordre:
        s = scores[i]
        if seuil is not None and s < seuil:
            break
        c = cercles[i]
        if any(chevauchent(c, g, ratio) for g in gardes):
            continue
        gardes.append(c)
        gardes_scores.append(float(s))
    return gardes, gardes_scores
