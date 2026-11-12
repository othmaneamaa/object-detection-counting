# Dossier `datasete` — Datasets pour l'entraînement (Sujet 10, étape 3)

Ce dossier doit contenir les images de référence utilisées pour entraîner les seuils géométriques nominaux (aire min/max, circularité min/max, distance min entre objets) via le bouton **"Choisir dossier dataset + entrainer"** dans l'interface.

## Datasets suggérés

Vous pouvez télécharger (depuis Kaggle ou toute autre source) :

1. **Coins Dataset** — pièces de monnaie sur fond uni, idéal pour le filtrage par aire et circularité.
2. **Fruit Images for Object Detection** — pommes, oranges, bananes, etc., pour tester la détection d'objets de formes variées.

## Structure attendue

```
datasete/
├── Coins_Dataset/        # images de pièces de monnaie (.jpg, .png, ...)
├── Fruit_Images/         # images de fruits (.jpg, .png, ...)
└── README.md             # ce fichier
```

## Utilisation

Dans l'application :
1. Cliquez sur **"Choisir dossier dataset + entrainer"**
2. Sélectionnez le sous-dossier (ex: `datasete/Coins_Dataset`)
3. Le programme analyse toutes les images, déduit les seuils optimaux et les applique aux réglages
4. Les seuils sont sauvegardés dans `seuils_entrainement.json` à la racine du projet

> ⚠️ Ce dossier est volontairement vide : téléchargez vous-même les datasets depuis les sources mentionnées ci-dessus et placez les images dans les sous-dossiers appropriés.
