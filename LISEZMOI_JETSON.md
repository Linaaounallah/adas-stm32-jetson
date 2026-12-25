# Vision ADAS sur la Jetson Nano — lire les panneaux et les envoyer au STM32

Version du 07/12/2026. Ce fichier explique en quelques pages ce que fait la partie vision, avec quels logiciels, et **les commandes à taper sur la Jetson** pour tester la caméra, le programme et la liaison avec le nœud central. Le détail de chaque étape est dans le dossier `Guide/` (en particulier le Guide 19).

> Le programme a été testé sur notre Jetson Nano. Les taux de reconnaissance chiffrés ci-dessous ont été mesurés sur PC, sur les jeux de test.

---

## 1. Ce que fait le programme

La caméra filme la route. Pour chaque image, le programme cherche les panneaux, les reconnaît, et envoie toutes les 200 ms une ligne de texte au STM32 central par l'UART :

```text
SIGN,50,94      panneau 50 km/h, confiance 94 %
SIGN,STOP,91    STOP
SIGN,NONE,0     rien de validé (sert aussi de signe de vie)
```

Il reconnaît 28 panneaux : les limitations de 20 à 120, la fin de limitation, STOP, cédez le passage, sens interdit, virages, dangers, écoles, piétons, obligations, contournements et giratoire.

## 2. La méthode, en bref

```text
caméra ──► traitement d'image ──► réseau de neurones ──► vote 3 sur 5 ──► UART vers le STM32
           (où est le panneau ?)  (lequel est-ce ?)      (éviter les erreurs isolées)
```

| Étape | Ce qu'elle fait | Fichier |
|---|---|---|
| 1. Préparer l'image | Flou gaussien 5×5 (enlève le bruit), passage en TSV (teinte, saturation, valeur), CLAHE (égalise la lumière) | `image_processing/detection.py` |
| 2. Masques de couleur | Garde les pixels rouges, bleus et blancs ; **croissance de régions** : un rouge pâle est gardé s'il touche un rouge franc | idem |
| 3. Nettoyer | Ouverture 3×3 (enlève les points isolés), fermeture 5×5 (bouche les trous) | idem |
| 4. Formes | Contours, test cercle ou triangle par l'enveloppe convexe | idem |
| 5. Granulométrie | Une ouverture plus grosse décolle le panneau du poteau ou d'un mur de même couleur | idem |
| 6. Cercles de Hough | Retrouve les panneaux ronds mal découpés et la fin de limitation (sans couleur) | idem |
| 7. Lecture | Chaque zone est réduite à 48×48 et donnée au **petit réseau de neurones** (CNN), qui répond l'une des 29 classes avec une probabilité ; en dessous de 0,80, la zone est refusée | `road_sign_recognition/cnn_classifier.py` |
| 8. Cohérence | Un « 50 » doit être dans un cercle rouge, un « obligation » dans un cercle bleu… sinon refusé | `road_sign_recognition/classifier.py` |
| 9. Vote | Le panneau n'est validé que s'il est lu sur 3 des 5 dernières images | `road_sign_recognition/vote.py` |
| 10. UART | Ligne `SIGN,x,y` toutes les 200 ms, 115 200 bauds | `uart_communication/link.py` |

Les étapes 1 à 6 viennent du cours de vision industrielle (TSV, morphologie, croissance de régions, granulométrie, Hough). Le réseau de neurones fait la lecture, car la simple comparaison avec des dessins ne marchait pas sur de vraies photos (6,7 % de panneaux lus avec le code de départ).

**Le réseau** : 6 couches de convolution 3×3, puis 2 couches entièrement connectées, soit 1,47 million de paramètres. Il est entraîné sur PC avec 83 580 images : panneaux allemands (GTSRB), photos françaises (Panoramax), photos belges (BelgiumTSC) et découpes de scènes de rue (GTSDB). Il est enregistré au format ONNX (`models/panneaux_cnn.onnx`), et la Jetson le lit avec OpenCV : elle n'a besoin ni de PyTorch ni d'internet.

**Résultats sur PC** (300 scènes de rue jamais vues) : 63 % des panneaux proches lus, 0 fausse alerte. Les panneaux de moins de 24 pixels (trop loin) ne sont pas lus.

Le programme est volontairement **simple** : un seul petit réseau, lu par OpenCV, derrière un traitement d'image classique. La Jetson n'a besoin d'aucune bibliothèque en plus de celles de JetPack.

## 3. Les logiciels

| Logiciel | Où | À quoi il sert |
|---|---|---|
| JetPack 4.6 (Ubuntu 18.04) | Jetson | Système de la Jetson Nano, avec Python 3.6 et OpenCV 4.1.1 déjà installés |
| Python 3 | Jetson et PC | Langage du programme |
| OpenCV (`cv2`) | Jetson et PC | Caméra, traitement d'image, lecture du réseau ONNX (`cv2.dnn`) |
| NumPy | Jetson et PC | Calcul sur les tableaux de pixels |
| pyserial | Jetson et PC | Envoi sur l'UART vers le STM32 |
| GStreamer (`nvarguscamerasrc`) | Jetson | Lecture de la caméra CSI (déjà dans JetPack) |
| v4l-utils | Jetson | Liste les webcams USB |
| VS Code | PC | Éditeur du code et lecture des guides (`Ctrl+Maj+V` pour l'aperçu Markdown) |
| PyTorch + carte NVIDIA | PC seulement | Entraînement du réseau (inutile pour l'utiliser) |

## 4. Ce que contient le paquet

| Dossier | Contenu |
|---|---|
| `JetsonNano/` | Le programme : `main.py`, `camera/`, `image_processing/`, `road_sign_recognition/`, `uart_communication/` |
| `JetsonNano/models/` | Le réseau entraîné (`panneaux_cnn.onnx` + `.txt`) ; l'ancien réseau dans `essai3_petit_fr/` |
| `JetsonNano/dataset/templates/` | Dessins de panneaux pour les tests (STOP, 30, 50, 70) |
| `JetsonNano/tests/` | 10 tests automatiques |
| `JetsonNano/tools/` | Scripts d'entraînement et de mesure (pour le PC) |
| `JetsonNano/essais/` | Résultats bruts des mesures |
| `Guide/` | Les guides détaillés (00 à 19, sans le 17 sur YOLO, archivé), le résumé du travail et le dossier complet |

Les photos d'entraînement (plusieurs gigaoctets) ne sont pas dans le paquet.

---

## 5. Sur la Jetson : les commandes, dans l'ordre

Toutes les commandes se tapent dans un terminal de la Jetson (`Ctrl+Alt+T`), ou par SSH depuis le PC.

### 5.1 Vérifier le système (une fois)

```bash
python3 -c "import cv2; print(cv2.__version__)"
```

Attendu : `4.1.1`. Sinon, JetPack n'est pas le bon (il faut JetPack 4.6.x).

### 5.2 Installer les paquets (une fois)

```bash
sudo apt update
sudo apt install python3-serial python3-numpy v4l-utils
```

**Ne pas** faire `pip install -r requirements.txt` sur la Jetson. Ce fichier sert au PC, et il remplacerait l'OpenCV de NVIDIA, qui est le seul à savoir lire la caméra CSI.

### 5.3 Copier le projet (une fois)

Depuis le PC, dans PowerShell, à côté du dossier `JetsonNano` (remplacer l'utilisateur et l'adresse de la Jetson, que donne `hostname -I` sur la Jetson) :

```powershell
scp -r JetsonNano utilisateur@192.168.1.50:~/adas/
```

On peut aussi copier le dossier avec une clé USB, dans `~/adas/`. Ensuite, sur la Jetson :

```bash
cd ~/adas/JetsonNano
```

Toutes les commandes suivantes se lancent depuis ce dossier.

### 5.4 Mode performance (à chaque démarrage)

```bash
sudo nvpmodel -m 0
sudo jetson_clocks
```

La carte passe en mode 10 W, fréquences au maximum : plus d'images par seconde.

### 5.5 Tester la caméra

**Caméra CSI** (nappe sur le connecteur J13) :

```bash
gst-launch-1.0 nvarguscamerasrc ! nvoverlaysink
```

L'image doit s'afficher en plein écran (`Ctrl+C` pour arrêter). Puis par notre code :

```bash
python3 camera/camera_test.py --csi
```

Une fenêtre « Camera » s'ouvre ; touche `q` pour quitter. Si la caméra est « occupée » après un plantage :

```bash
sudo systemctl restart nvargus-daemon
```

**Webcam USB** : lister les caméras, puis tester (`/dev/video0` → numéro 0) :

```bash
v4l2-ctl --list-devices
```

```bash
python3 camera/camera_test.py
```

### 5.6 Tester le programme sans caméra

```bash
python3 main.py --image dataset/templates/STOP.png --sans-ecran
```

Attendu (mesuré sur PC) : `UART: SIGN,STOP,91`. Avec les autres dessins :

| Image | Résultat attendu |
|---|---|
| `dataset/templates/STOP.png` | `SIGN,STOP,91` |
| `dataset/templates/30.png` | `SIGN,30,80` |
| `dataset/templates/50.png` | `SIGN,50,94` |
| `dataset/templates/70.png` | `SIGN,70,96` |
| `dataset/templates/_INTERDIT.png` | `SIGN,NONE,0` (dessin de rejet, normal) |

Le dernier nombre peut varier de quelques points entre le PC et la Jetson. Le nom du panneau, lui, doit être le même.

### 5.7 Lancer les tests automatiques

```bash
python3 -m unittest discover -s tests
```

Attendu : `Ran 10 tests` puis `OK`. Pour un test, `skipped` est acceptable : il signale un fichier facultatif absent.

### 5.8 Lancer le programme avec la caméra

```bash
python3 main.py --csi
```

Une fenêtre montre l'image et les panneaux trouvés (rectangle), et le terminal affiche les lignes `UART: SIGN,...`. Montrer un panneau imprimé (ou sur un téléphone) à 30–50 cm. Touche `q` pour quitter. Ici l'UART est **simulé** : les lignes sont seulement affichées.

Avec une webcam USB, enlever `--csi` (et ajouter `--camera 1` si ce n'est pas la caméra 0) :

```bash
python3 main.py
```

### 5.9 Mesurer la vitesse

```bash
python3 main.py --csi --log mesures.csv
```

Le fichier `mesures.csv` donne, image par image, le temps de chaque étape et le résultat. Si la carte est trop lente, essayer sans la transformée de Hough :

```bash
python3 main.py --csi --rapide
```

### 5.10 Brancher l'UART vers le STM32 central

**Une fois** : libérer le port série de la Jetson, puis redémarrer :

```bash
sudo systemctl stop nvgetty
sudo systemctl disable nvgetty
sudo usermod -aG dialout $USER
sudo reboot
```

**Câblage** (les deux cartes en 3,3 V, masse commune obligatoire) :

| Jetson Nano (J41) | STM32F407 central |
|---|---|
| broche 8 (TX) | PA3 (USART2_RX) |
| broche 10 (RX) | PA2 (USART2_TX) |
| broche 6 (GND) | GND |

**Test du port sans le STM32** : relier la broche 8 à la broche 10 avec un fil, puis

```bash
python3 -c "import serial; s=serial.Serial('/dev/ttyTHS1',115200,timeout=1); s.write(b'SIGN,30,97\n'); print(s.readline())"
```

Attendu : `b'SIGN,30,97\n'`.

**Fonctionnement réel** :

```bash
python3 main.py --csi --port /dev/ttyTHS1
```

Sans écran (Jetson pilotée par SSH) :

```bash
python3 main.py --csi --port /dev/ttyTHS1 --sans-ecran
```

### 5.11 Résumé des options de `main.py`

| Option | Effet |
|---|---|
| *(aucune)* | Webcam USB 0, traitement d'image + réseau, UART simulé |
| `--csi` | Caméra CSI de la Jetson |
| `--camera N` | Webcam USB numéro N |
| `--image fichier` | Une seule image, sans caméra |
| `--port /dev/ttyTHS1` | Envoi réel vers le STM32 |
| `--sans-ecran` | Pas de fenêtre (SSH) |
| `--log fichier.csv` | Journal des temps et résultats |
| `--rapide` | Sans Hough, plus rapide |
| `--modeles` | Ancienne lecture par comparaison avec les dessins, sans réseau |

### 5.12 En cas de problème

| Symptôme | Cause probable | Que faire |
|---|---|---|
| `Camera inaccessible` | Mauvaise caméra ou caméra occupée | Vérifier `--csi` ; `sudo systemctl restart nvargus-daemon` |
| `ATTENTION : image uniforme depuis 2 s` | Caméra masquée ou bloquée | Retirer le cache, vérifier la nappe |
| `Reseau indisponible` | `models/panneaux_cnn.onnx` absent | Recopier le dossier `models/` |
| `Permission denied: '/dev/ttyTHS1'` | Droits sur le port série | Refaire le § 5.10 (dialout + redémarrage) |
| Le STM32 ne réagit pas | Câblage ou masse | Croiser TX/RX, relier les masses ; tester en boucle |
| Très peu d'images par seconde | Mode 5 W | Refaire le § 5.4 ; essayer `--rapide` |

---

## 6. Sur le PC (Windows)

Dans PowerShell, depuis le dossier `JetsonNano` :

```powershell
py -3.13 -m venv .venv
```

```powershell
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

```powershell
.venv\Scripts\python.exe main.py --image dataset\templates\STOP.png --sans-ecran
```

```powershell
.venv\Scripts\python.exe main.py
```

Installation complète, entraînement et mesures : Guides 01, 08 et 19.

## 7. Pour aller plus loin

| Guide | Sujet |
|---|---|
| `Guide/00_LISEZMOI.md` | Sommaire |
| `Guide/02_installation_Jetson_Nano.md` | Installation Jetson détaillée, démarrage automatique au boot |
| `Guide/19_traitement_image_pas_a_pas.md` | Chaque étape du traitement, formules, réseau de neurones expliqué, résultats |
