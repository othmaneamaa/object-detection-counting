"""
Object Detection and Counting - Version Mixe (fusion Projet A + Projet B)

Lancement : py -I app.py

Structure :
  app.py              -> lanceur Tkinter
  src/config.py       -> constantes
  src/drawing.py      -> utilitaires d'affichage OpenCV
  src/detectors/      -> methodes de detection classiques (cercles, watershed, visages)
  src/auto_engine.py  -> moteur AUTO (recherche rapide, OpenCV classique)
  src/stats.py        -> histogramme des tailles d'objets
  src/export.py       -> export image + CSV, mode lot
  src/yolo_engine.py  -> NOUVEAU : detection YOLOv8 pour la video/webcam
  src/ui.py           -> interface Tkinter (bouton YOLOv8 ajoute)
  src/video.py        -> VideoWindow (webcam / video, YOLOv8 ou classique)

Comportement :
  - Images fixes : detections classiques OpenCV uniquement (AUTO / cercles / watershed / visages).
  - Webcam / Video : choix entre detection classique et YOLOv8.
"""

import os
import sys

# Limite les threads OpenCV / FFmpeg : evite "fctx->async_lock failed"
# (conflit du decodeur FFmpeg multithread sur webcam ET fichiers video).
# Doit etre pose AVANT l'import de cv2.
os.environ["OPENCV_VIDEOIO_PRIORITY_FFMPEG"] = "0"
os.environ["OPENCV_OPENMP_NUM_THREADS"] = "1"

# py -I isole sys.path : on ajoute le dossier du projet manuellement
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.ui import main

if __name__ == "__main__":
    main()