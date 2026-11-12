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
- calibration de seuils géométriques à partir d'un dataset.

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
│   └── detectors/                 # Détecteurs OpenCV
└── datasete/                      # Images utilisées pour la calibration
```

## Dépendances principales

- [OpenCV](https://opencv.org/) : traitement d'image et vidéo ;
- [NumPy](https://numpy.org/) : calcul numérique ;
- [Matplotlib](https://matplotlib.org/) : histogrammes ;
- [Ultralytics](https://github.com/ultralytics/ultralytics) : YOLOv8 ;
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
- Aucun test automatisé n'est fourni actuellement ; la validation se fait principalement via l'interface.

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
