"""Entrainement + evaluation du modele HOG + SVM en ligne de commande.

Usage :
    python train_hog_svm.py               # entraine, evalue, compare a Hough et AUTO
    python train_hog_svm.py --sans-auto   # plus rapide : ne compare pas a AUTO

Sorties :
    models/hog_svm_coins.joblib          modele entraine (utilise par l'interface)
    resultats_hog_svm/metrics.json       toutes les metriques
    resultats_hog_svm/comparaison.csv    tableau comparatif par methode et par pays
    resultats_hog_svm/predictions_test.csv  comptage de chaque image de test
    resultats_hog_svm/comparaison_mae.png   graphique pour le rapport
    resultats_hog_svm/exemples_test.png     exemples de detections
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import cv2
import numpy as np

from src.ml.dataset import lire_dataset, decouper_train_val_test
from src.ml.hog_svm import entrainer, MODELE_DEFAUT, candidats_image, CompteurHogSvm
from src.ml.evaluate import evaluer, sauver_resultats


def planche_exemples(modele, lignes, chemin, n=12, graine=3):
    """Grille d'exemples : vert = pieces trouvees par HOG+SVM ; titre = predit / vrai."""
    rng = np.random.default_rng(graine)
    choix = rng.choice(len(lignes), min(n, len(lignes)), replace=False)
    tuiles = []
    for i in choix:
        l = lignes[i]
        bgr = cv2.imread(l["chemin"])
        r = modele.detecter(bgr, cercles=candidats_image(l["chemin"], bgr))
        t = r["finale_brute"]
        h, w = t.shape[:2]
        k = 300 / max(h, w)
        t = cv2.resize(t, (int(w * k), int(h * k)))
        tuile = np.full((330, 300, 3), 255, np.uint8)
        tuile[30:30 + t.shape[0], :t.shape[1]] = t
        coul = (0, 140, 0) if r["n"] == l["n_vrai"] else (0, 0, 200)
        cv2.putText(tuile, f"predit {r['n']} / vrai {l['n_vrai']}", (6, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, coul, 2)
        tuiles.append(tuile)
    while len(tuiles) % 4:
        tuiles.append(np.full((330, 300, 3), 255, np.uint8))
    grille = np.vstack([np.hstack(tuiles[j:j + 4]) for j in range(0, len(tuiles), 4)])
    cv2.imwrite(chemin, grille)


def main():
    ap = argparse.ArgumentParser(description="Entraine et evalue le compteur de pieces HOG + SVM")
    ap.add_argument("--sans-auto", action="store_true", help="ne pas comparer au moteur AUTO (plus rapide)")
    ap.add_argument("--eval-seulement", action="store_true",
                    help="ne pas reentrainer : evaluer le modele deja sauve")
    ap.add_argument("--sortie", default="resultats_hog_svm", help="dossier des resultats")
    args = ap.parse_args()

    lignes = lire_dataset()
    train, val, test = decouper_train_val_test(lignes)
    sys.stdout.reconfigure(line_buffering=True)
    print(f"Dataset : {len(lignes)} images -> train {len(train)} / val {len(val)} / test {len(test)}")

    if args.eval_seulement:
        modele = CompteurHogSvm.charger(MODELE_DEFAUT)
        rapport = modele.infos
    else:
        modele, rapport = entrainer(train, val)
        print("Modele sauve :", modele.sauver(MODELE_DEFAUT))

    print(f"\nEvaluation sur {len(test)} images de test (jamais vues) :")
    resume, preds = evaluer(modele, test, avec_auto=not args.sans_auto)
    sauver_resultats(resume, preds, rapport, args.sortie)
    planche_exemples(modele, test, os.path.join(args.sortie, "exemples_test.png"))
    print("Resultats dans :", os.path.abspath(args.sortie))


if __name__ == "__main__":
    main()
