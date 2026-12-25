# 06 — Réglages et dépannage

## Paramètres réglables

Après chaque changement : relancer `python -m unittest discover -s tests`, `python tools\evaluate.py` **et** `python tools\test_detection_gtsrb.py` (vraies photos) pour vérifier qu'on n'a rien dégradé.

| Paramètre | Fichier | Valeur | Augmenter… | Diminuer… |
|---|---|---|---|---|
| `ROUGE_BAS`, `ROUGE_HAUT` | `image_processing/red_detection.py` | H 0–12 et 160–179, S ≥ 60, V ≥ 25 | (S, V) : moins de faux rouges, panneaux sombres perdus | (S, V) : panneaux ternes trouvés, plus de faux candidats |
| `TAILLE_MIN` | idem | 24 px | panneaux lointains ignorés | détection plus loin, lecture moins fiable |
| `REMPLISSAGE_MIN` | idem | 0,70 | moins d'objets parasites, panneaux vus de biais perdus | plus de formes acceptées (un carré vaut 0,64 : ne pas descendre sous 0,66) |
| `ANNEAU` | idem | 1,45 | plus de fond autour d'une limitation trouvée par son disque blanc | anneau rouge coupé |
| `MARGE` | idem | 0,08 | plus de fond autour du panneau | anneau parfois coupé |
| `SEUIL` | `road_sign_recognition/classifier.py` | 0,55 | moins de fausses lectures, plus de UNKNOWN | l'inverse |
| `ECART` | idem | 0,05 | moins de risque de confondre 30 et 50, plus de UNKNOWN | l'inverse ; **0,04 testé sans confusion, ne pas descendre plus bas sans essais** |
| `ROTATIONS` | idem | −8° à 8° | tolère plus d'inclinaison, démarrage plus lent | plus rapide |
| `FLOU` | idem | 1,5 px | tolère plus de différences de police, distingue moins bien les chiffres | l'inverse |
| `Vote(taille, minimum)` | `main.py` | 5, 3 | (minimum) : plus sûr, plus lent à valider | plus réactif, plus de risque |
| `SEUIL` (réseau) | `road_sign_recognition/cnn_classifier.py` | 0,80 | moins de lectures douteuses, plus de UNKNOWN | l'inverse ; le vote 3 sur 5 protège en plus |
| `CADRAGE` (réseau) | idem | 48/56 | **ne pas changer seul** : doit rester égal au recadrage de `train_cnn.py` | — |
| `PLAGES["bleu"]` | `image_processing/detection.py` | H 100–125, S ≥ 70, V ≥ 20 | moins de ciel et de vêtements pris pour un panneau | obligations à l'ombre trouvées |
| `TRIANGLE_MIN` | idem | 0,80 | moins de formes prises pour un triangle | cédez et danger vus de biais trouvés |
| `AGRANDIR_TROU` | idem | rond 1,45, triangles 1,6 | plus de fond autour d'un panneau trouvé par son fond blanc | bord rouge coupé |
| `MAX_COULEUR`, `MAX_CLAIRES` | idem | 3, 1 | plus de panneaux par image, plus de temps de calcul | plus rapide |
| Seuils de Hough (`22` couleur, `30` gris) | idem, `zones_hough_couleur`, `zones_claires` | 22, 30 | moins de faux cercles | plus de cercles, plus de calcul |
| Disque clair : `s.mean() > 90`, `v.std() < 12`, contraste `+ 10` | idem, `zones_claires` | 90, 12, 10 | (90) fins de limitation de nuit trouvées ; (12, 10) moins de disques clairs parasites | l'inverse |
| `--rapide` | `main.py` | désactivé | — | sans Hough : environ 2,5 fois plus rapide, mais pas de fin de limitation |
| `PERIODE_S` | `uart_communication/link.py` | 0,2 s | moins de trafic ; **rester sous 1 s** (timeout du central) | plus réactif |

## Ajouter un panneau

**Avec le réseau** (fichier 10) : ajouter la classe dans `road_sign_recognition/classes.py` (liste `CLASSES`, regroupement GTSRB, `ZONE_ATTENDUE`), puis relancer `tools/train_cnn.py`. Si le panneau n'existe pas dans GTSRB, l'ajouter aux panneaux dessinés (`DESSINS_PAR_CLASSE`) ou, mieux, fournir des photos.

**Avec les modèles** :

1. Mettre une image nette du panneau, sur fond blanc, cadrée au plus près, dans `dataset/templates/`, nommée d'après le label envoyé : `20.png`, `90.png`…
2. Le nom doit être `STOP` ou un nombre : c'est ce que le central sait lire.
3. Un modèle à refuser (panneau hors périmètre) prend un nom commençant par `_` : `_CEDEZ.png`.
4. Relancer les tests et le banc d'essai avec `--classes STOP,30,50,70,20`.

Le mieux : photographier les panneaux imprimés de la démonstration avec la caméra du prototype, et utiliser ces photos comme modèles.

## Problèmes courants

| Symptôme | Cause probable | Solution |
|---|---|---|
| `Camera inaccessible` sur PC | Mauvais numéro, caméra prise par une autre application | `--camera 1`, fermer Teams/Zoom/navigateur |
| `Camera inaccessible` avec `--csi` | Nappe mal branchée, démon bloqué | Tester `gst-launch-1.0 nvarguscamerasrc ! nvoverlaysink`, puis `sudo systemctl restart nvargus-daemon` |
| Image grise avec un cadenas, message `camera bloquee ou masquee ?` | Webcam bloquée par Windows | Touche caméra du clavier (F8/F10 selon le PC), cache coulissant, Paramètres → Confidentialité et sécurité → Caméra (autoriser l'accès et les applications de bureau), fermer Teams/Zoom |
| Fenêtre noire ou plantage en SSH | Pas d'écran | Ajouter `--sans-ecran` |
| Panneau non validé, on ne sait pas pourquoi | — | Lancer avec `--log essai.csv --zones zones` : la colonne `zones` dit si une zone rouge a été trouvée, `choix_zone1` et `score_zone1` ce que le classifieur en pense même quand il refuse ; le dossier `zones` montre les découpes |
| Aucun cadre autour du panneau | Rouge hors des seuils (impression, éclairage) | Afficher le masque pour régler : dans `main.py`, importer `detect_red` depuis `image_processing.red_detection` et ajouter `cv2.imshow("rouge", detect_red(frame))` ; baisser S ou V |
| Cadre orange, jamais vert | Contenu non reconnu | Panneau trop petit (s'approcher) ; police trop différente : prendre une photo du vrai panneau comme modèle |
| 30 et 50 souvent UNKNOWN | Chiffres proches, `ECART` trop strict pour ces panneaux | Modèles photographiés ; éventuellement `ECART = 0.04` après essais |
| Central en vitesse dégradée, alerte « Jetson perdue » | Rien reçu depuis 1 s | Vérifier `--port`, câblage TX→RX, masse commune, débit 115 200 |
| Rien reçu sur `/dev/ttyTHS1` | Console `nvgetty` active, droits | Voir fichier 02 § 6 ; sinon adaptateur USB-série (`--port /dev/ttyUSB0`) |
| Caractères illisibles côté STM32 | Masse non commune, mauvais débit, horloge du STM32 | Masse commune ; vérifier `UART_BAUD` et l'horloge dans `config_adas.h` |
| Panneau vu mais le central ne réagit pas | Confiance sous `CONFIANCE_MIN` (70) | Regarder la ligne `UART: SIGN,...` dans le terminal ; si la confiance est faible, améliorer le modèle ou l'éclairage |
| `panneaux_cnn.onnx introuvable` avec `--cnn` | Réseau pas entraîné ou pas copié | `tools\train_cnn.py` sur le PC, puis copier `models/` |
| `torch.cuda.is_available()` donne `False` | PyTorch installé sans CUDA, ou pilote ancien | Réinstaller avec `--index-url https://download.pytorch.org/whl/cu128` ; mettre à jour le pilote NVIDIA |
| Mémoire de la carte graphique insuffisante pendant l'entraînement | Lot trop grand | `--lot 128` |
| FPS faible sur la Jetson | Mode 5 W | `sudo nvpmodel -m 0` puis `sudo jetson_clocks` |
