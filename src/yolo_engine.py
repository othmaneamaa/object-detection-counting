"""
Module YOLOv8 pour le projet Mixe (fusion Projet A + Projet B).

Fournit detect_yolov8(frame, model_variant, conf, class_filter) qui retourne
(image_annotee, n_objets, liste_objets) avec un format compatible avec le reste
du programme : objets = [(x, y, w, h, aire), ...].

Les poids YOLOv8 (yolov8n.pt, yolov8s.pt, ...) sont charges automatiquement
par ultralytics (telechargement depuis le depot Ultralytics si absent).
"""

import cv2

# Chargement paresseux de ultralytics : evite d'importer YOLO au lancement
# de l'appli Tkinter si l'utilisateur n'utilise jamais la video YOLOv8.
_YOLO = None


def _import_yolo():
    global _YOLO
    if _YOLO is None:
        from ultralytics import YOLO
        _YOLO = YOLO
    return _YOLO


# Cache des modeles charges (cle = nom de variante, ex "yolov8n")
_modeles = {}


def _obtenir_modele(model_variant):
    """Retourne le modele YOLO charge (mis en cache). Telechargement auto si besoin."""
    if model_variant not in _modeles:
        YOLO = _import_yolo()
        # ultralytics telecharge automatiquement f"{variant}.pt" s'il est absent
        _modeles[model_variant] = YOLO(f"{model_variant}.pt")
    return _modeles[model_variant]


# 80 classes COCO de YOLOv8 (index -> nom)
COCO_CLASSES = {
    0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 4: "airplane",
    5: "bus", 6: "train", 7: "truck", 8: "boat", 9: "traffic light",
    10: "fire hydrant", 11: "stop sign", 12: "parking meter", 13: "bench",
    14: "bird", 15: "cat", 16: "dog", 17: "horse", 18: "sheep", 19: "cow",
    20: "elephant", 21: "bear", 22: "zebra", 23: "giraffe", 24: "backpack",
    25: "umbrella", 26: "handbag", 27: "tie", 28: "suitcase", 29: "frisbee",
    30: "skis", 31: "snowboard", 32: "sports ball", 33: "kite",
    34: "baseball bat", 35: "baseball glove", 36: "skateboard", 37: "surfboard",
    38: "tennis racket", 39: "bottle", 40: "wine glass", 41: "cup",
    42: "fork", 43: "knife", 44: "spoon", 45: "bowl", 46: "banana",
    47: "apple", 48: "sandwich", 49: "orange", 50: "broccoli", 51: "carrot",
    52: "hot dog", 53: "pizza", 54: "donut", 55: "cake", 56: "chair",
    57: "couch", 58: "potted plant", 59: "bed", 60: "dining table",
    61: "toilet", 62: "tv", 63: "laptop", 64: "mouse", 65: "remote",
    66: "keyboard", 67: "cell phone", 68: "microwave", 69: "oven",
    70: "toaster", 71: "sink", 72: "refrigerator", 73: "book", 74: "clock",
    75: "vase", 76: "scissors", 77: "teddy bear", 78: "hair drier", 79: "toothbrush",
}

# Classes principales proposees pour le filtre (sous-ensemble des COCO)
YOLO_CLASSES_PRINCIPALES = [
    "person", "car", "dog", "cat", "truck", "bicycle", "motorcycle",
    "bus", "bottle", "bird", "horse", "sheep", "cow", "airplane",
    "train", "boat", "traffic light", "stop sign", "backpack",
    "handbag", "suitcase", "cup", "bottle", "laptop", "cell phone",
    "chair", "couch", "potted plant", "dining table", "tv",
]


def detect_yolov8(frame, model_variant="yolov8n", conf=0.5, class_filter=None):
    """
    Detecte les objets sur une frame avec YOLOv8.

    Paramètres
    ----------
    frame : ndarray (BGR)
        Image à traiter.
    model_variant : str
        "yolov8n", "yolov8s", "yolov8m", "yolov8l" ou "yolov8x".
    conf : float
        Seuil de confiance (0.1 à 1.0).
    class_filter : list[str] | None
        Liste de noms de classes COCO à garder. None = toutes les classes.

    Retour
    ------
    (image_annotee, n_objets, liste_objets)
        - image_annotee : ndarray BGR avec boîtes + labels dessinés
        - n_objets : int, nombre d'objets détectés
        - liste_objets : [(x, y, w, h, aire), ...] compatible avec stats/export
    """
    model = _obtenir_modele(model_variant)

    # Inférence sur la frame (verbose=False pour ne pas polluer la console)
    results = model.predict(frame, conf=conf, verbose=False)[0]

    image_annotee = frame.copy()
    liste_objets = []
    n_objets = 0

    if results.boxes is not None and len(results.boxes) > 0:
        boxes = results.boxes
        # xyxy en pixels, conf, cls
        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        clss = boxes.cls.cpu().numpy().astype(int)

        noms_classes = model.names  # dict index -> nom COCO du modèle chargé

        for i in range(len(xyxy)):
            x1, y1, x2, y2 = xyxy[i]
            confidence = float(confs[i])
            cls_id = int(clss[i])
            nom_classe = noms_classes.get(cls_id, COCO_CLASSES.get(cls_id, str(cls_id)))

            # Filtrage par classe si demandé
            if class_filter is not None and len(class_filter) > 0:
                if nom_classe not in class_filter:
                    continue

            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
            w = max(0, x2 - x1)
            h = max(0, y2 - y1)
            aire = w * h

            # Dessin boite + label (style proche du projet B, couleurs par classe)
            couleur = (0, 255, 0)  # vert par défaut
            cv2.rectangle(image_annotee, (x1, y1), (x2, y2), couleur, 2)
            label = f"{nom_classe} {confidence:.2f}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(image_annotee, (x1, y1 - th - 8), (x1 + tw, y1), couleur, -1)
            cv2.putText(image_annotee, label, (x1, y1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

            liste_objets.append((x1, y1, w, h, aire))
            n_objets += 1

    return image_annotee, n_objets, liste_objets