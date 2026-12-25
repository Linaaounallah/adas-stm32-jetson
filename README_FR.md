# ADAS Miniature — prototype vision JetsonNano

Prototype pédagogique de reconnaissance de panneaux pour le ADAS miniature : STOP, 30, 50, 70 avec la méthode par modèles ; tous les panneaux du cahier des charges avec le réseau de neurones (`--cnn`). La Jetson Nano lit la caméra, reconnaît le panneau et envoie le résultat au STM32 central par UART.

**Toute la documentation détaillée est dans [Guide/](Guide/00_LISEZMOI.md)** : installation PC et Jetson, fonctionnement de chaque étape, modifications, tests, réglages, points à valider.

## Architecture
Caméra → masque rouge HSV (CLAHE, morphologie) → zones rondes ou octogonales (enveloppe convexe) et disques blancs entourés de rouge → contenu du panneau isolé et binarisé (Otsu) → corrélation avec les modèles (tolérance de position, rotation, police) → vote 3 sur 5 images → ligne UART toutes les 200 ms.

Deuxième méthode au choix (`--cnn`) : un petit réseau de neurones entraîné sur PC avec une carte NVIDIA (jeu public GTSRB + panneaux dessinés), exporté en ONNX et lu par OpenCV sur la Jetson. Il lit 99,5 % des photos de test GTSRB et 29 classes : limitations 20 à 120, fin de limitation, STOP, cédez le passage, sens interdit, dangers, obligations. La détection cherche le rouge, le bleu et les disques clairs, reconnaît ronds et triangles et utilise la transformée de Hough. Voir `Guide/08_cnn_entrainement.md` et `Guide/10_nouveaux_panneaux.md`.

Avec la méthode par modèles, le score est une corrélation entre 0 et 1 ; avec le réseau, c'est une probabilité.

## Démarrage rapide (Windows, dossier JetsonNano)
```cmd
py -m venv .venv
.venv\Scripts\activate.bat
python -m pip install -r requirements.txt
python -m unittest discover -s tests
python main.py
```
Sans webcam : `python main.py --image dataset/templates/STOP.png`.
Banc d'essai chiffré : `python tools/evaluate.py --sequences 40` (ajouter `--cnn` pour le réseau).
Entraînement du réseau (carte NVIDIA, PyTorch CUDA) : `python tools/train_cnn.py`.
Détection et lecture sur vraies photos GTSRB : `python tools/test_detection_gtsrb.py --lecture` (voir `Guide/09_essais_webcam_et_detection.md`).

Sur la Jetson Nano (JetPack 4.6, ne pas utiliser requirements.txt) : `python3 main.py --csi --port /dev/ttyTHS1`.

## UART (format du nœud central)
115 200 bauds, 8N1, une ligne ASCII toutes les 200 ms :
```
SIGN,30,97     limitation 30 km/h, confiance 97 %
SIGN,STOP,95   STOP
SIGN,NONE,0    rien de validé (sert aussi de heartbeat)
```
Câblage : Jetson broche 8 → PA3, broche 10 ← PA2, broche 6 ↔ GND (masse commune obligatoire).

## Sources
- https://docs.opencv.org/4.x/df/d9d/tutorial_py_colorspaces.html
- https://docs.opencv.org/4.x/d4/d73/tutorial_py_contours_begin.html
- https://docs.opencv.org/4.x/d5/daf/tutorial_py_histogram_equalization.html (CLAHE)
- https://docs.opencv.org/4.x/d7/d4d/tutorial_py_thresholding.html (Otsu)
- https://docs.opencv.org/4.x/d4/dc6/tutorial_py_template_matching.html
- https://pyserial.readthedocs.io/en/latest/shortintro.html
- https://developer.nvidia.com/embedded/jetpack
- https://benchmark.ini.rub.de/gtsrb_news.html (GTSRB)
- https://pytorch.org/get-started/locally/
- https://docs.opencv.org/4.x/d6/d0f/group__dnn.html (cv2.dnn, lecture ONNX)

Usage éducatif uniquement, pas pour un véhicule réel.
