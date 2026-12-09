# Mixt - Détection et comptage d'objets

Application Python avec interface graphique Tkinter pour détecter et compter des objets dans des images, des vidéos ou depuis une webcam.

Le projet combine plusieurs méthodes de vision par ordinateur :

- détection automatique (`AUTO`) ;
- détection de cercles avec OpenCV ;
- segmentation `watershed` ;
- détection basée sur les visages OpenCV ;
- détection YOLOv8 pour les vidéos et la webcam ;
- export des résultats en image annotée et en CSV ;
- analyse par lot d'un dossier d'images ;
- calibration de seuils géométriques à partir d'un dataset ;
- **nouveau : modèle appris HOG + SVM** entraîné sur le dataset de pièces pour détecter et compter les pièces de monnaie.

## Fonctionnement

### Images fixes

Les images sont traitées avec les méthodes classiques OpenCV :

- `AUTO` essaie plusieurs configurations et sélectionne le résultat le plus stable ;
- `Cercles` recherche les formes circulaires ;
- `Watershed` sépare les objets proches ;
- `Visages` utilise le classifieur en cascade OpenCV.

### Webcam et vidéos

La fenêtre vidéo permet de choisir :

- une webcam ;
- un fichier vidéo ;
- une méthode OpenCV classique ;
- YOLOv8 avec un seuil de confiance et un filtre de classes optionnel.

Les poids YOLOv8 sont chargés à la demande. Le fichier `yolov8n.pt` est déjà présent à la racine du projet.


## Nouveau : modèle HOG + SVM (comptage de pièces appris)

Cette fonctionnalité ajoute un vrai modèle d'apprentissage automatique, sans rien retirer des méthodes existantes.

### Principe

```text
image -> cercles candidats (Hough très sensible, ~200 par image)
      -> chaque candidat : découpe 64x64 -> descripteur HOG (1764 valeurs)
      -> SVM linéaire -> score "pièce / pas pièce"
      -> score >= seuil, puis suppression des doublons (NMS)
      -> 2e passe : cohérence de taille
      -> nombre de pièces
```

- **HOG** (Histogram of Oriented Gradients) : 9 orientations, cellules 8x8, blocs 2x2 (`scikit-image`).
- **SVM** : `StandardScaler` + `LinearSVC` (`scikit-learn`), classes équilibrées.
- **Pseudo-annotation** : le CSV `datasete/coins_count_values.csv` donne seulement le *nombre* de pièces par image, pas leur position. On génère les cercles candidats, on garde les N plus nets (N = nombre vrai du CSV) comme exemples positifs, et les autres candidats deviennent des exemples négatifs. Les images ambiguës sont écartées.
- **Augmentation** : rotations et miroir des pièces (une pièce tournée reste une pièce).
- **Cohérence de taille** : les pièces d'une même image ont des tailles proches. Après la première passe, les candidats un peu sous le seuil (jusqu'à seuil − 0,6) sont aussi acceptés si leur rayon est à ±15 % du rayon médian des pièces déjà trouvées. Réglage choisi sur la validation (MAE test 0,66 → 0,60). Dans l'interface, ces pièces sont entourées en bleu.
- **Découpage** : 70 % entraînement / 15 % validation / 15 % test, stratifié par pays. `C` et le seuil de décision sont choisis sur la validation ; le test n'est utilisé qu'à la fin.

### Résultats (218 images de test jamais vues)

| Méthode | MAE (pièces) | RMSE | Comptage exact | Erreur ≤ 1 pièce |
|---|---|---|---|---|
| **HOG + SVM** | **0,60** | **1,33** | **69,7 %** | **86,7 %** |
| Hough seul (détecteur existant) | 9,42 | 17,16 | 30,7 % | 40,4 % |

Entraînement : 942 images acceptées, 18 652 exemples positifs (avec augmentation) et 37 342 négatifs. Classification des découpes en validation : F1 = 0,91.
Détails par pays : `resultats_hog_svm/comparaison.csv`, graphique `resultats_hog_svm/comparaison_mae.png`, exemples `resultats_hog_svm/exemples_test.png`.

### Utilisation dans l'interface

1. Section **Modèle HOG + SVM (pièces)** : **Entraîner le modèle HOG + SVM** (inutile si `models/hog_svm_coins.joblib` existe déjà).
2. Choisir la méthode **Pièces : modèle HOG + SVM (appris)**, puis une image : les 4 panneaux montrent l'image, ses caractéristiques HOG, les candidats (vert = acceptés par le SVM, rouge = rejetés) et le résultat.
3. Le curseur **Seuil de décision SVM** rend le modèle plus ou moins strict.
4. **Évaluer sur le test (comparaison)** affiche le tableau des métriques et le graphique.
5. Le mode lot, la webcam/vidéo, l'export et la correction manuelle fonctionnent aussi avec ce modèle.

### En ligne de commande

```powershell
python train_hog_svm.py                    # entraîne + évalue (compare à Hough et AUTO)
python train_hog_svm.py --sans-auto        # plus rapide
python train_hog_svm.py --eval-seulement   # évalue le modèle déjà entraîné
```

Le premier entraînement prend environ 15 à 20 minutes (recherche des candidats sur 1444 images, mise en cache dans `.cache_candidats/`) ; les suivants sont beaucoup plus rapides.

### Limites

- Des petits cercles dans du texte ou des logos (« O », « C ») sont parfois comptés comme des pièces.
- **Tas de pièces qui se chevauchent** : c'est la principale limite. Hough propose des cercles mal placés quand les pièces se recouvrent, et le SVM, entraîné surtout sur des pièces isolées, rejette les pièces partiellement cachées. Pour ces images, un détecteur appris sur des boîtes annotées à la main (par exemple YOLOv8 ré-entraîné sur les pièces) serait la suite logique.
- La pseudo-annotation n'est pas parfaite (environ 1 image acceptée sur 10 contient une erreur) : une annotation manuelle de boîtes améliorerait encore le modèle.

## Prérequis

- Windows 10 ou 11 ;
- Python 3.10 ou plus récent recommandé ;
- `pip` ;
- webcam facultative ;
- connexion Internet lors du premier chargement d'un modèle YOLOv8 absent.

## Installation

Depuis le dossier du projet :

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Si PowerShell bloque l'activation de l'environnement virtuel, exécutez :

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

Puis activez à nouveau `.venv`.

## Lancement

Avec l'environnement virtuel activé :

```powershell
python app.py
```

Alternative compatible avec le lanceur Python Windows :

```powershell
py -I app.py
```

`app.py` initialise les paramètres OpenCV/FFmpeg puis lance l'interface Tkinter.

## Utilisation rapide

1. Lancez l'application.
2. Cliquez sur **Choisir une image** pour traiter une image.
3. Sélectionnez **AUTO** ou une méthode manuelle.
4. Utilisez **Histogramme des tailles** pour visualiser les objets détectés.
5. Utilisez **Exporter (image + CSV)** pour sauvegarder le résultat.
6. Pour plusieurs images, choisissez **tout un dossier (mode lot)**.
7. Pour une webcam ou une vidéo, cliquez sur **Webcam / Vidéo**.
8. Activez YOLOv8 dans la section dédiée si nécessaire.

## Calibration avec un dataset

Le bouton **Choisir dossier dataset + entrainer** analyse les images du dossier sélectionné avec la segmentation watershed. Les seuils estimés sont enregistrés dans :

```text
seuils_entrainement.json
```

Le dataset fourni se trouve dans `datasete/coins_images/`. Le dossier peut contenir des images `.jpg`, `.jpeg`, `.png`, `.bmp`, `.tif` ou `.tiff`.

La calibration produit notamment :

- aire minimale et maximale ;
- circularité minimale et maximale ;
- distance minimale entre objets ;
- nombre d'images et d'objets analysés ;
- chemin du dossier source.

## Arborescence

```text
mixt/
├── app.py                         # Point d'entrée de l'application
├── requirements.txt               # Dépendances Python
├── yolov8n.pt                     # Poids YOLOv8 nano
├── seuils_entrainement.json       # Seuils calibrés, s'il existe
├── src/
│   ├── ui.py                      # Interface Tkinter
│   ├── video.py                   # Webcam et vidéos
│   ├── auto_engine.py             # Sélection automatique de méthode
│   ├── yolo_engine.py             # Détection YOLOv8
│   ├── calibration.py             # Calibration sur dataset
│   ├── export.py                  # Exports et traitement par lot
│   ├── stats.py                   # Histogrammes
│   ├── drawing.py                 # Affichage OpenCV
│   ├── ui_hog_svm.py              # Interface du modèle HOG + SVM
│   ├── ml/                        # Modèle HOG + SVM
│   │   ├── candidates.py          # Cercles candidats (Hough) + NMS
│   │   ├── features.py            # Descripteur HOG
│   │   ├── dataset.py             # Lecture du CSV, split, pseudo-annotation
│   │   ├── hog_svm.py             # Entraînement / prédiction
│   │   └── evaluate.py            # Métriques et comparaison
│   └── detectors/                 # Détecteurs OpenCV
├── train_hog_svm.py               # Entraînement + évaluation en ligne de commande
├── models/hog_svm_coins.joblib    # Modèle entraîné
├── resultats_hog_svm/             # Métriques, graphiques, exemples
└── datasete/                      # Images utilisées pour la calibration
```

## Dépendances principales

- [OpenCV](https://opencv.org/) : traitement d'image et vidéo ;
- [NumPy](https://numpy.org/) : calcul numérique ;
- [Matplotlib](https://matplotlib.org/) : histogrammes ;
- [Ultralytics](https://github.com/ultralytics/ultralytics) : YOLOv8 ;
- [scikit-learn](https://scikit-learn.org/) : SVM ;
- [scikit-image](https://scikit-image.org/) : descripteur HOG ;
- Tkinter : interface graphique, généralement inclus avec Python sous Windows.

## Résultats générés

Les exports sont créés dans le dossier choisi par l'utilisateur :

- une image PNG annotée ;
- un fichier CSV contenant le nombre total et les informations des objets détectés.

Le fichier `seuils_entrainement.json` est également généré ou mis à jour lors d'une calibration.

## Limites connues

- Les images fixes utilisent les détecteurs OpenCV ; YOLOv8 est prévu pour la webcam et les vidéos.
- La qualité de détection dépend de l'éclairage, du contraste, de la séparation des objets et de leur taille.
- Les modèles YOLOv8 supplémentaires (`yolov8s`, `yolov8m`, etc.) peuvent être téléchargés automatiquement par Ultralytics.
- Le modèle HOG + SVM est évalué automatiquement sur le dataset (voir plus haut) ; les autres méthodes se valident via l'interface.
- `opencv-python` est limité à la version 4.x : OpenCV 5.1 a retiré le détecteur de visages en cascade utilisé par le mode Visages.

## Publier le projet sur GitHub

Depuis le dossier du projet :

```powershell
git init
git add .
git commit -m "Initial commit"
git branch -M main
git remote add origin https://github.com/<utilisateur>/<depot>.git
git push -u origin main
```

Remplacez `<utilisateur>/<depot>` par l'URL de votre dépôt GitHub.

Avant le premier `git add`, vérifiez que les fichiers volumineux ou sensibles ne sont pas inclus. Le `.gitignore` du projet exclut les caches Python, les environnements virtuels et les fichiers temporaires.

## Licence

Aucune licence n'est définie pour le moment. Ajoutez un fichier `LICENSE` avant une distribution publique si nécessaire.
