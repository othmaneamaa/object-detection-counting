"""Extraction des caracteristiques HOG (Histogram of Oriented Gradients).

Chaque cercle candidat (x, y, r) est decoupe dans un carre de cote
2 * MARGE * r (un peu plus grand que la piece pour voir son bord), converti en
niveaux de gris, redimensionne en 64 x 64, puis decrit par HOG :
  - cellules 8x8 px, blocs 16x16 px (2x2 cellules), pas de 8 px, 9 orientations
  - 7 x 7 blocs x 4 cellules x 9 orientations = 1764 valeurs
"""

import cv2
import numpy as np
from skimage.feature import hog as _hog_skimage

TAILLE = 64        # fenetre HOG (pixels)
MARGE = 1.15       # le carre decoupe fait 2 * MARGE * r de cote

PARAMS_HOG = dict(orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2),
                  block_norm="L2-Hys", transform_sqrt=True, feature_vector=True)
DIM_HOG = 7 * 7 * 2 * 2 * 9   # = 1764


def decouper(gris, x, y, r, marge=MARGE):
    """Decoupe le carre centre sur (x, y) de demi-cote marge*r ; bords completes par replication."""
    demi = max(4.0, marge * r)
    x0, y0 = int(round(x - demi)), int(round(y - demi))
    cote = int(round(2 * demi))
    h, w = gris.shape[:2]
    pad = max(0, -x0, -y0, x0 + cote - w, y0 + cote - h)
    if pad > 0:
        gris = cv2.copyMakeBorder(gris, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
        x0 += pad
        y0 += pad
    patch = gris[y0:y0 + cote, x0:x0 + cote]
    interp = cv2.INTER_AREA if cote > TAILLE else cv2.INTER_LINEAR
    return cv2.resize(patch, (TAILLE, TAILLE), interpolation=interp)


def hog_patch(patch):
    """Vecteur HOG (1764,) d'un patch 64x64 en niveaux de gris (scikit-image)."""
    return _hog_skimage(patch, **PARAMS_HOG).astype(np.float32)


def image_hog(gris, taille_max=320):
    """Visualisation HOG d'une image entiere (pour l'affichage dans l'interface)."""
    h, w = gris.shape[:2]
    k = min(1.0, taille_max / max(h, w))
    if k < 1.0:
        gris = cv2.resize(gris, (int(w * k), int(h * k)), interpolation=cv2.INTER_AREA)
    _f, vis = _hog_skimage(gris, orientations=9, pixels_per_cell=(8, 8),
                           cells_per_block=(2, 2), visualize=True, feature_vector=True)
    vis = vis / (vis.max() + 1e-9)
    return (np.clip(vis * 2.0, 0, 1) * 255).astype(np.uint8)


def gris_de(bgr):
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)


def hog_cercles(bgr_ou_gris, cercles):
    """Matrice (n, 1764) des HOG de tous les cercles d'une image."""
    gris = bgr_ou_gris if bgr_ou_gris.ndim == 2 else gris_de(bgr_ou_gris)
    if not cercles:
        return np.zeros((0, DIM_HOG), np.float32)
    return np.vstack([hog_patch(decouper(gris, x, y, r)) for x, y, r in cercles])


def augmenter(patch):
    """Augmentation des exemples positifs : une piece reste une piece si on la tourne ou la retourne."""
    sorties = [patch, cv2.flip(patch, 1)]
    for code in (cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_180):
        sorties.append(cv2.rotate(patch, code))
    return sorties
