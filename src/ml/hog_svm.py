"""Modele HOG + SVM pour detecter et compter les pieces de monnaie.

Pipeline de comptage (type "propositions + classifieur", comme R-CNN mais
avec des caracteristiques HOG et un SVM lineaire) :

    image -> cercles candidats (Hough sensible)
          -> pour chaque candidat : decoupe 64x64 -> vecteur HOG (1764)
          -> SVM lineaire -> score (distance a l'hyperplan)
          -> on garde les scores >= seuil, puis NMS (pas de doublons)
          -> nombre de pieces = nombre de cercles gardes

Entrainement :
    - exemples positifs / negatifs fabriques par pseudo-annotation (dataset.py)
    - StandardScaler + LinearSVC (class_weight="balanced")
    - C et le seuil de decision sont choisis sur l'ensemble de VALIDATION
      en minimisant l'erreur de comptage (MAE)
"""

import hashlib
import os
import time

import cv2
import joblib
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from .candidates import chevauchent, generer_candidats, nms_cercles
from .dataset import RACINE_PROJET, pseudo_annoter
from .features import augmenter, decouper, gris_de, hog_cercles, hog_patch

MODELE_DEFAUT = os.path.join(RACINE_PROJET, "models", "hog_svm_coins.joblib")
CACHE_DEFAUT = os.path.join(RACINE_PROJET, ".cache_candidats")

NEG_PAR_IMAGE = 40   # negatifs tires au hasard par image d'entrainement

# Deuxieme passe "coherence de taille" (reglee sur la validation) :
# les pieces d'une meme image ont des tailles proches. Apres la 1re passe,
# on accepte aussi les candidats un peu sous le seuil (jusqu'a seuil - DELTA)
# si leur rayon est a +-TOL du rayon median des pieces deja trouvees.
PASSE2_DELTA = 0.6
PASSE2_TOL = 0.15


def selectionner(cercles, scores, seuil, delta=PASSE2_DELTA, tol=PASSE2_TOL):
    """Seuil + NMS, puis deuxieme passe de coherence de taille.

    Retourne (cercles_gardes, scores_gardes, n_passe1).
    """
    gardes, sc = nms_cercles(cercles, scores, seuil=seuil)
    n1 = len(gardes)
    if delta <= 0 or n1 < 2:
        return gardes, sc, n1
    r_med = float(np.median([c[2] for c in gardes]))
    for i in np.argsort(-np.asarray(scores)):
        si = scores[i]
        if si >= seuil:
            continue
        if si < seuil - delta:
            break
        c = cercles[i]
        if abs(c[2] / r_med - 1.0) > tol or any(chevauchent(c, g) for g in gardes):
            continue
        gardes.append(c)
        sc.append(float(si))
    return gardes, sc, n1


# ---------------------------------------------------------------- cache
def candidats_image(chemin, bgr=None, cache_dir=CACHE_DEFAUT):
    """Candidats d'une image, mis en cache sur disque (la generation coute ~0.4 s)."""
    cle = None
    if cache_dir:
        st = os.stat(chemin)
        cle = hashlib.md5(f"{os.path.abspath(chemin)}|{st.st_size}|{st.st_mtime}".encode()).hexdigest()
        f = os.path.join(cache_dir, cle + ".npy")
        if os.path.isfile(f):
            return [tuple(map(float, c)) for c in np.load(f)]
    if bgr is None:
        bgr = cv2.imread(chemin)
    cercles = generer_candidats(bgr)
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
        np.save(os.path.join(cache_dir, cle + ".npy"), np.array(cercles, np.float32).reshape(-1, 3))
    return cercles


# --------------------------------------------------------------- modele
class CompteurHogSvm:
    """Modele entraine : pipeline sklearn + seuil de decision + infos d'entrainement."""

    def __init__(self, pipeline, seuil=0.0, infos=None, passe2=None):
        self.pipeline = pipeline
        self.seuil = float(seuil)
        self.infos = infos or {}
        # (delta, tol) de la 2e passe ; (0, 0) = desactivee
        self.passe2 = tuple(passe2) if passe2 is not None else (0.0, 0.0)

    # -- persistance
    def sauver(self, chemin=MODELE_DEFAUT):
        os.makedirs(os.path.dirname(chemin), exist_ok=True)
        joblib.dump(dict(pipeline=self.pipeline, seuil=self.seuil, infos=self.infos,
                         passe2=self.passe2), chemin)
        return chemin

    @classmethod
    def charger(cls, chemin=MODELE_DEFAUT):
        d = joblib.load(chemin)
        return cls(d["pipeline"], d["seuil"], d.get("infos"), d.get("passe2"))

    # -- prediction
    def scores(self, bgr, cercles):
        if not cercles:
            return np.zeros(0)
        return self.pipeline.decision_function(hog_cercles(bgr, cercles))

    def compter(self, bgr, cercles=None, seuil=None):
        """Retourne (cercles_gardes, scores_gardes)."""
        if cercles is None:
            cercles = generer_candidats(bgr)
        s = self.scores(bgr, cercles)
        gardes, sc, _n1 = selectionner(cercles, s, self.seuil if seuil is None else seuil, *self.passe2)
        return gardes, sc

    def detecter(self, bgr, seuil=None, cercles=None):
        """Interface identique aux autres detecteurs du projet.

        Retourne dict {n, objets, cercles, scores, n_candidats, egalisee, candidats, finale_brute}
        avec objets = [(x, y, w, h, aire), ...] compatible histogramme / export.
        """
        if cercles is None:
            cercles = generer_candidats(bgr)
        s = self.scores(bgr, cercles)
        seuil = self.seuil if seuil is None else seuil
        gardes, sc, n1 = selectionner(cercles, s, seuil, *self.passe2)

        h, w = bgr.shape[:2]
        ep = max(2, w // 350)
        # image 2 : tous les candidats proposes par Hough
        vue_cand = bgr.copy()
        for x, y, r in cercles:
            cv2.circle(vue_cand, (int(x), int(y)), int(r), (0, 0, 255), 1)
        # image finale : pieces retenues par le SVM + score
        finale = bgr.copy()
        objets = []
        for i, ((x, y, r), si) in enumerate(zip(gardes, sc), start=1):
            xi, yi, ri = int(round(x)), int(round(y)), int(round(r))
            # vert = 1re passe (SVM sur), bleu clair = ajoute par la 2e passe (taille)
            cv2.circle(finale, (xi, yi), ri, (0, 200, 0) if i <= n1 else (255, 160, 0), ep)
            cv2.circle(finale, (xi, yi), 3, (0, 0, 255), -1)
            txt = f"{i}"
            cv2.putText(finale, txt, (xi - 8, yi - 6), cv2.FONT_HERSHEY_SIMPLEX,
                        max(0.5, w / 1200), (255, 255, 255), 3)
            cv2.putText(finale, txt, (xi - 8, yi - 6), cv2.FONT_HERSHEY_SIMPLEX,
                        max(0.5, w / 1200), (20, 20, 20), 1)
            objets.append((xi - ri, yi - ri, 2 * ri, 2 * ri, int(np.pi * r * r)))

        egalisee = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gris_de(bgr))
        return dict(n=len(gardes), objets=objets, cercles=gardes, scores=sc,
                    n_candidats=len(cercles), tous_cercles=cercles, tous_scores=s, n_passe1=n1, egalisee=egalisee,
                    candidats=vue_cand, finale_brute=finale)


# ---------------------------------------------------------- entrainement
def extraire_exemples(lignes, cache_dir=CACHE_DEFAUT, graine=0, log=print, progress=None):
    """Construit (X, y) a partir des images d'entrainement par pseudo-annotation."""
    rng = np.random.default_rng(graine)
    X, y = [], []
    n_ok = 0
    for i, l in enumerate(lignes):
        bgr = cv2.imread(l["chemin"])
        if bgr is None:
            continue
        cercles = candidats_image(l["chemin"], bgr, cache_dir)
        pos, neg, accepte = pseudo_annoter(bgr, l["n_vrai"], cercles)
        if progress:
            progress(i + 1, len(lignes))
        if not accepte:
            continue
        n_ok += 1
        gris = gris_de(bgr)
        for (x, yy, r) in pos:
            for p in augmenter(decouper(gris, x, yy, r)):
                X.append(hog_patch(p))
                y.append(1)
        if len(neg) > NEG_PAR_IMAGE:
            idx = rng.choice(len(neg), NEG_PAR_IMAGE, replace=False)
            neg = [neg[j] for j in idx]
        for (x, yy, r) in neg:
            X.append(hog_patch(decouper(gris, x, yy, r)))
            y.append(0)
    log(f"Pseudo-annotation : {n_ok}/{len(lignes)} images acceptees, "
        f"{int(np.sum(y))} positifs (avec augmentation), {len(y) - int(np.sum(y))} negatifs")
    return np.asarray(X, np.float32), np.asarray(y, np.int32), n_ok


def _scores_images(pipeline, lignes, cache_dir):
    """Pre-calcule (candidats, scores) pour chaque image : permet de tester beaucoup de seuils vite."""
    res = []
    for l in lignes:
        bgr = cv2.imread(l["chemin"])
        cercles = candidats_image(l["chemin"], bgr, cache_dir)
        s = pipeline.decision_function(hog_cercles(bgr, cercles)) if cercles else np.zeros(0)
        res.append((cercles, s))
    return res


def mae_pour_seuil(scores_images, lignes, seuil, passe2=(PASSE2_DELTA, PASSE2_TOL)):
    erreurs = [abs(len(selectionner(c, s, seuil, *passe2)[0]) - l["n_vrai"])
               for (c, s), l in zip(scores_images, lignes)]
    return float(np.mean(erreurs))


def choisir_seuil(scores_images, lignes, grille=None, passe2=(PASSE2_DELTA, PASSE2_TOL)):
    grille = np.round(np.arange(-1.5, 2.01, 0.1), 2) if grille is None else grille
    maes = [mae_pour_seuil(scores_images, lignes, t, passe2) for t in grille]
    i = int(np.argmin(maes))
    return float(grille[i]), float(maes[i]), list(zip(map(float, grille), maes))


def entrainer(train, val, cache_dir=CACHE_DEFAUT, valeurs_C=(0.001, 0.01, 0.1),
              log=print, progress=None):
    """Entraine le modele HOG + SVM. Retourne (CompteurHogSvm, rapport dict)."""
    t0 = time.time()
    log(f"Extraction des exemples sur {len(train)} images d'entrainement ...")
    X, y, n_ok = extraire_exemples(train, cache_dir, log=log, progress=progress)

    log(f"Exemples de validation ({len(val)} images) ...")
    Xv, yv, _ = extraire_exemples(val, cache_dir, graine=1, log=log)

    meilleur = None
    for C in valeurs_C:
        pipe = make_pipeline(StandardScaler(),
                             LinearSVC(C=C, class_weight="balanced", max_iter=20000))
        pipe.fit(X, y)
        sc_val = _scores_images(pipe, val, cache_dir)
        seuil, mae, _ = choisir_seuil(sc_val, val)
        f1 = f1_score(yv, pipe.predict(Xv)) if len(yv) else 0.0
        log(f"  C={C:<6} -> F1 patchs val = {f1:.3f} | MAE comptage val = {mae:.3f} (seuil {seuil:+.1f})")
        if meilleur is None or mae < meilleur[0]:
            meilleur = (mae, C, seuil, pipe, sc_val)

    mae_val, C, seuil, pipe, sc_val = meilleur
    _, _, courbe = choisir_seuil(sc_val, val)
    yv_pred = pipe.predict(Xv)
    rapport = dict(
        C=C, seuil=seuil, mae_val=mae_val,
        n_images_train=len(train), n_images_train_acceptees=n_ok,
        n_exemples=int(len(y)), n_positifs=int(y.sum()), n_negatifs=int(len(y) - y.sum()),
        dim_hog=int(X.shape[1]),
        patchs_val=dict(
            accuracy=float(accuracy_score(yv, yv_pred)),
            precision=float(precision_score(yv, yv_pred, zero_division=0)),
            recall=float(recall_score(yv, yv_pred, zero_division=0)),
            f1=float(f1_score(yv, yv_pred, zero_division=0)),
            matrice_confusion=confusion_matrix(yv, yv_pred).tolist()),
        courbe_seuil_val=courbe,
        duree_s=round(time.time() - t0, 1),
    )
    log(f"Meilleur : C={C}, seuil={seuil:+.1f}, MAE val={mae_val:.3f}  ({rapport['duree_s']} s)")
    rapport["passe2"] = dict(delta=PASSE2_DELTA, tol=PASSE2_TOL)
    return (CompteurHogSvm(pipe, seuil, dict(rapport, courbe_seuil_val=None),
                           passe2=(PASSE2_DELTA, PASSE2_TOL)), rapport)
