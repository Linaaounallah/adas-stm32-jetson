# 02 — Installation sur la Jetson Nano et liaison avec le STM32 central

Rien de ce fichier n'a encore été exécuté sur la carte : les commandes sont celles de la documentation NVIDIA et des forums, à vérifier à la première installation.

## 1. Système

La Jetson Nano 4 Go fonctionne avec **JetPack 4.6.x** (Ubuntu 18.04, Python 3.6, OpenCV 4.1.1 déjà compilé avec GStreamer). NVIDIA ne la prend pas en charge avec JetPack 5 ou 6.

1. Télécharger l'image « Jetson Nano Developer Kit SD Card Image » (JetPack 4.6.x) sur le site NVIDIA.
2. L'écrire sur une carte microSD de 32 Go ou plus avec balenaEtcher.
3. Premier démarrage avec écran et clavier : langue, compte utilisateur, réseau.
4. Alimentation : 5 V / 4 A par le jack, cavalier J48 en place. Par micro-USB, la carte peut s'éteindre quand le processeur est très chargé.

Vérifier OpenCV :
```bash
python3 -c "import cv2; print(cv2.__version__)"
```
Attendu : `4.1.1`.

## 2. Paquets

```bash
sudo apt update
sudo apt install python3-serial python3-numpy v4l-utils
```

| Paquet | Pourquoi |
|---|---|
| `python3-serial` | pyserial, pour l'UART vers le STM32 |
| `python3-numpy` | normalement déjà présent ; la commande le confirme |
| `v4l-utils` | outil `v4l2-ctl` pour lister et régler les webcams USB |
| `python3-pil` (facultatif) | seulement pour lancer le banc d'essai `tools/evaluate.py` avec une police TrueType |

**Ne pas** faire `pip install -r requirements.txt` sur la Jetson. Ce fichier est pour le PC : `opencv-python` remplacerait l'OpenCV de NVIDIA (qui gère la caméra CSI par GStreamer), et il n'existe pas en version récente pour Python 3.6 sur processeur ARM.

Le code a été vérifié compatible avec la syntaxe Python 3.6 et avec les fonctions de NumPy 1.13 (version d'Ubuntu 18.04). Il n'a pas encore tourné sur une vraie Jetson.

## 3. Copier le projet

Depuis le PC (remplacer l'adresse et l'utilisateur) :
```cmd
scp -r JetsonNano utilisateur@192.168.1.50:~/adas/
```
Ne pas copier le dossier `.venv` du PC. Une clé USB convient aussi.

Le dossier `dataset/` fait maintenant plusieurs gigaoctets (photos d'entraînement) : la Jetson n'en a besoin que pour `dataset/templates/`. Le plus simple est de copier `JetsonNano` sans `dataset/`, puis `dataset/templates/` seul. Dans `models/`, la Jetson n'utilise que `panneaux_cnn.onnx` et `panneaux_cnn.txt`. Aucune bibliothèque en plus de JetPack n'est nécessaire (YOLO et onnxruntime ne sont plus utilisés depuis le 07/12/2026).

## 4. Mode performance

```bash
sudo nvpmodel -m 0
sudo jetson_clocks
```
`nvpmodel -m 0` passe la carte en mode 10 W (au lieu de 5 W) ; `jetson_clocks` fixe les fréquences au maximum. Gain d'images par seconde immédiat. À refaire après chaque redémarrage (ou à mettre dans le service du paragraphe 9).

## 5. Caméra

**Caméra CSI (IMX219, nappe sur le connecteur J13)** :
```bash
gst-launch-1.0 nvarguscamerasrc ! nvoverlaysink
```
Affiche l'image plein écran (`Ctrl+C` pour arrêter). Si la caméra est « occupée » après un plantage :
```bash
sudo systemctl restart nvargus-daemon
```
Dans le projet, l'option `--csi` ouvre cette caméra par une chaîne GStreamer (`camera/acquisition.py`, fonction `pipeline_csi`) qui livre des images 640 × 480 en BGR.

**Webcam USB** :
```bash
v4l2-ctl --list-devices
```
Le numéro de `/dev/videoN` se passe avec `--camera N`.

Test de la caméra seule, depuis `JetsonNano` :
```bash
python3 camera/camera_test.py --csi
```

## 6. UART

La Jetson utilise l'UART des broches 8 et 10 de l'en-tête J41, vue par Linux comme `/dev/ttyTHS1`. Par défaut, une console de connexion (service `nvgetty`) occupe ce port. Il faut la désactiver et donner à l'utilisateur le droit d'ouvrir les ports série :

```bash
sudo systemctl stop nvgetty
sudo systemctl disable nvgetty
sudo usermod -aG dialout $USER
sudo reboot
```

Test en boucle, sans le STM32 : relier la broche 8 à la broche 10 avec un fil, puis
```bash
python3 -c "import serial; s=serial.Serial('/dev/ttyTHS1',115200,timeout=1); s.write(b'SIGN,30,97\n'); print(s.readline())"
```
Attendu : `b'SIGN,30,97\n'`. Si rien ne revient, voir le fichier 06 (repli possible sur un adaptateur USB-série, `/dev/ttyUSB0`).

## 7. Câblage vers le STM32 central

Le nœud central (`central-node/Node_central_ADAS`, fichier `config_adas.h`) reçoit la Jetson sur **USART2 : PA2 = TX, PA3 = RX, 115 200 bauds, 8N1**.

| Jetson Nano (J41) | Signal | STM32F407 central |
|---|---|---|
| broche 8 (UART1_TXD) | Jetson → STM32 | PA3 (USART2_RX) |
| broche 10 (UART1_RXD) | STM32 → Jetson | PA2 (USART2_TX) |
| broche 6 (GND) | masse | GND |

Les deux cartes sont en logique 3,3 V : pas d'adaptateur de niveau. La **masse commune est obligatoire**, sinon les octets reçus sont faux. Le sens actuel n'utilise que Jetson → STM32 ; le fil retour est prévu pour un futur acquittement.

## 8. Lancer

Depuis `~/adas/JetsonNano` :

| Commande | Usage |
|---|---|
| `python3 main.py --csi` | Essai avec fenêtre, UART simulé |
| `python3 main.py --csi --port /dev/ttyTHS1` | Fonctionnement réel avec le STM32 |
| `python3 main.py --csi --port /dev/ttyTHS1 --sans-ecran` | Sans écran (connexion SSH) |
| `python3 main.py --csi --log mesures.csv` | Campagne de mesures : FPS, temps de chaque étape, résultat par image |
| `python3 main.py --csi --rapide` | Traitement d'image sans Hough, si la carte est trop lente |

## 9. Démarrage automatique (facultatif, pour la démonstration)

Créer `/etc/systemd/system/adas-vision.service` :
```ini
[Unit]
Description=ADAS vision Jetson
After=nvargus-daemon.service

[Service]
User=utilisateur
WorkingDirectory=/home/utilisateur/adas/JetsonNano
ExecStartPre=/usr/bin/sudo /usr/bin/jetson_clocks
ExecStart=/usr/bin/python3 main.py --csi --port /dev/ttyTHS1 --sans-ecran
Restart=on-failure

[Install]
WantedBy=multi-user.target
```
Puis :
```bash
sudo systemctl daemon-reload
sudo systemctl enable --now adas-vision
journalctl -u adas-vision -f
```
La dernière commande affiche en direct les lignes `UART: SIGN,...` envoyées. Remplacer `utilisateur` par le nom du compte. `ExecStartPre` demande que `jetson_clocks` soit autorisé sans mot de passe (`sudo visudo`) ; sinon supprimer cette ligne et lancer `jetson_clocks` à la main.
