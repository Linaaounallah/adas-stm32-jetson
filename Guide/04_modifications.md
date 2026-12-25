# 04 — Modifications par rapport au ZIP d'origine

Le ZIP d'origine est conservé intact dans `projet/ADAS/adas_zip_original/` pour comparaison. L'architecture des dossiers, les noms des modules et les classes (`Classifier`, `Link`, `candidates`, `open_camera`) sont gardés.

## Fichier par fichier

| Fichier | Avant | Après | Pourquoi |
|---|---|---|---|
| `image_processing/red_detection.py` | Seuil HSV fixe, fermeture 3 × 3, filtre sur aire et rapport | Flou, CLAHE, seuils élargis, ouverture puis fermeture 5 × 5, filtre de rondeur, marge de 8 %, 3 candidats au plus | Panneaux sombres manqués ; objets rouges carrés acceptés ; anneau coupé au bord de la boîte |
| `road_sign_recognition/classifier.py` | Image entière en 96 × 96, seuil fixe gris > 160, différence pixel à pixel | Contenu isolé dans la forme rouge, seuil d'Otsu, recadrage, flou, corrélation avec tolérance de position et de rotation, séparation fond blanc / fond rouge, modèles de rejet `_` ; nouvelle fonction `recognize` | Le seuil fixe échouait dès que l'éclairage changeait ; la différence pixel à pixel échouait dès que la boîte était décalée ou que la police différait |
| `road_sign_recognition/vote.py` | — (compteur dans `main.py`) | Nouveau : vote 3 sur 5 | Une image ratée ne remet plus tout à zéro |
| `uart_communication/link.py` | `SIGN,STOP,0.950` (score décimal), envoi seulement sur détection | `SIGN,STOP,95` (entier 0–100), `SIGN,NONE,0`, envoi toutes les 200 ms | Le central lit un entier : avec `0.950` il lisait une confiance de 0 et **ignorait tous les panneaux**. Sans envoi périodique, il déclarait la Jetson perdue au bout de 1 s et restait en vitesse dégradée |
| `camera/acquisition.py` | Webcam USB seulement | Ajout de la caméra CSI par GStreamer (`csi=True`) | Caméra de la Jetson |
| `camera/camera_test.py` | Webcam seulement | Option `--csi` | Idem |
| `main.py` | Compteur de 3 images, renvoi toutes les 2 s | `recognize`, vote, envoi périodique, options `--csi`, `--log`, `--sans-ecran`, affichage du FPS et du panneau validé | Fonctionnement réel avec le central, mesures pour le rapport |
| `tools/generate_signs.py` | Génère 4 modèles | Ajoute `_INTERDIT`, accepte une liste de modèles en argument | Rejet du sens interdit ; éviter de réécraser les modèles fournis |
| `tools/evaluate.py` | — | Nouveau : banc d'essai chiffré | Mesurer avant/après au lieu de supposer |
| `tests/test_pipeline.py` | 1 test sur les modèles | 6 tests : modèles, scènes perturbées, vote, format UART du central, envoi périodique | Détecter toute régression |
| `dataset/templates/_INTERDIT.png` | — | Nouveau modèle de rejet | Le ZIP prenait un sens interdit pour un STOP dans 15 % des cas |
| `requirements.txt` | OpenCV < 5 | OpenCV < 6, ajout de Pillow | Pillow sert au banc d'essai ; OpenCV 5 testé sur PC |

## Incompatibilités corrigées avec le nœud central

Ces deux points auraient empêché toute démonstration, même avec une reconnaissance parfaite :

1. **Format de la confiance.** `jetson_lit_ligne()` dans `decision.c` lit la confiance avec `strtol` (entier). La ligne `SIGN,STOP,0.950` donnait une confiance de 0, inférieure au seuil de 70 : le panneau était ignoré.
2. **Heartbeat.** Le central attend une ligne au moins toutes les secondes (`TIMEOUT_JETSON_MS = 1000`). Le ZIP n'envoyait rien tant qu'aucun panneau n'était vu : alerte « Jetson perdue » et vitesse bridée à 10 km/h en permanence.

## Ajouts du 02/12/2026 (après-midi) : réseau de neurones

| Fichier | Nouveau ou modifié | Rôle |
|---|---|---|
| `tools/train_cnn.py` | nouveau | Entraînement du CNN sur PC (PyTorch, carte NVIDIA), test GTSRB, export ONNX |
| `road_sign_recognition/cnn_classifier.py` | nouveau | Lecture du réseau par OpenCV, même interface `predict(roi)` que `Classifier` |
| `models/` | rempli | `panneaux_cnn.onnx`, `panneaux_cnn.txt`, rapports et courbes |
| `main.py` | modifié | Option `--cnn` |
| `tools/evaluate.py` | modifié | Option `--cnn`, temps moyen par scène |
| `tests/test_pipeline.py` | modifié | Classe `CnnTest` (2 tests, ignorés si le réseau n'existe pas) |
| `.gitignore` | nouveau | Exclut `.venv/` et `dataset/gtsrb/` (350 Mo + cache) |

Explications complètes : fichier 08.

## Ajouts du 02/12/2026 (soir) : détection sur vraies images

| Fichier | Nouveau ou modifié | Rôle |
|---|---|---|
| `image_processing/red_detection.py` | modifié | Seuils S ≥ 60, V ≥ 25 ; critère de forme sur l'enveloppe convexe (`rond`, `REMPLISSAGE_MIN`) au lieu de `RONDEUR_MIN` ; recherche du disque blanc intérieur (`ANNEAU`) ; suppression des doublons |
| `tools/test_detection_gtsrb.py` | nouveau | Mesure la détection, puis toute la chaîne (`--lecture`), sur les vraies photos du test GTSRB, avec la cause de chaque échec |
| `main.py` | modifié | Journal `--log` : colonnes `zones`, `choix_zone1`, `score_zone1` ; option `--zones dossier` qui enregistre les zones vues |
| `essais/` | nouveau | Journaux des deux essais webcam |

Explications et mesures : fichier 09.

## Ajouts du 02/12/2026 (nuit) : tous les panneaux du cahier des charges

| Fichier | Nouveau ou modifié | Rôle |
|---|---|---|
| `road_sign_recognition/classes.py` | nouveau | Les 29 classes, le regroupement des 43 sortes GTSRB, la zone (couleur, forme) attendue pour chaque classe |
| `image_processing/detection.py` | nouveau | Zones rouges et bleues (contours extérieurs et trous), formes rond / triangle pointe en haut / pointe en bas, transformée de Hough sur les masques et sur l'image en gris (fin de limitation) |
| `image_processing/red_detection.py` | modifié | Ne garde que `detect_red` et `candidates` (rouge seul), utilisés par la méthode par modèles et les outils |
| `road_sign_recognition/classifier.py` | modifié | `recognize` utilise toutes les zones et refuse une lecture incompatible avec la couleur et la forme de la zone (`coherent`) |
| `tools/train_cnn.py` | modifié | 29 classes, 90 et 110 dessinés (700 chacun), négatifs bleus et disques clairs, cache GTSRB par numéro d'origine, matrice de confusion lisible |
| `tools/test_detection_gtsrb.py` | réécrit | Mesure par classe du projet (26 classes présentes dans GTSRB), couleur et forme vérifiées |
| `tools/evaluate.py` | modifié | Dessins de cédez, danger, obligation, fin de limitation pour le banc |
| `main.py` | modifié | Option `--rapide` (sans Hough) ; alerte « image uniforme depuis 2 s » quand la caméra est bloquée |
| `tests/test_pipeline.py` | modifié | Tests de détection couleur + forme et scène vide (10 tests) |
| `models/panneaux_cnn.onnx` | remplacé | Réseau à 29 classes ; l'ancien à 11 classes est dans `essai2_11_classes/` (supprimé) |
| `essais/` | complété | Mesures finales sur vraies photos (`detection_gtsrb_26_classes.txt`, `lecture_gtsrb_reseau_29_classes.txt`) |

Explications et mesures : fichier 10.

## Ajouts du 02/12/2026 (soir) : photos françaises et YOLO

| Fichier | Nouveau ou modifié | Rôle |
|---|---|---|
| `image_processing/detection.py` | modifié | Ouverture 3 × 3 au lieu de 5 × 5 : les triangles français à bord fin sont trouvés (34,6 % → 54,5 %) |
| `road_sign_recognition/classes.py` | modifié | `classe_panoramax` : codes officiels français (B14-50, AB4…) → classes du projet |
| `road_sign_recognition/yolo_detector.py` | nouveau (supprimé le 07/12/2026) | Lit un fichier ONNX YOLO11n (onnxruntime ou `cv2.dnn`), décode les 8 400 prédictions, NMS ; `reconnait_yolo` donne la même sortie que `recognize` |
| `main.py` | modifié | Option `--yolo {hybride, seul, non}`, `hybride` par défaut : YOLO trouve, le réseau lit, le traitement d'image prend le relais si rien n'est lu ; retour automatique au traitement d'image si YOLO ne se charge pas |
| `tools/preparer_panoramax.py` | nouveau | Découpe les photos françaises Panoramax avec notre détection (cache 56 × 56) |
| `tools/train_cnn.py` | modifié | Options `--modele {petit, resnet}`, `--francais`, `--dossier` ; validation et test sur photos françaises |
| `tools/preparer_yolo_gtsdb.py`, `tools/train_yolo.py` | nouveaux (supprimés le 07/12/2026) | Scènes GTSDB au format YOLO ; entraînement YOLO11n et export ONNX dans `models/` |
| `tools/comparer_methodes.py`, `tools/test_tailles_yolo.py` (supprimés le 07/12/2026), `tools/test_scenes_gtsdb.py` | nouveaux | Comparaison des méthodes sur 300 scènes, selon la taille du panneau, sur scènes complètes |
| `tests/test_pipeline.py` | modifié | 4 tests du décodage YOLO (14 tests) |
| `models/panneaux_cnn.onnx` | remplacé | Petit CNN appris aussi sur les photos françaises ; l'ancien est dans `essai2b_gtsrb_29_classes/` (supprimé) |
| `models/yolo_panneau.onnx`, `models/yolo_classes.onnx` | nouveaux | Les deux YOLO11n entraînés |

Explications et mesures : fichiers 16 et 17.

## Ce qui n'a pas changé

- Depuis le 07/12/2026, la méthode est le traitement d'image + le réseau, sans YOLO (Guide 19) ; modèles dessinés : `--modeles`. YOLO n'est plus utilisé depuis le 07/12/2026 : l'option `--yolo` est retirée de `main.py` et ses fichiers ont été supprimés. Il reste 10 tests automatiques (les 4 tests YOLO sont archivés).
- La méthode par modèles reconnaît toujours STOP, 30, 50 et 70 ; les autres panneaux demandent le réseau.
- Les modèles `30.png`, `50.png`, `70.png` et `STOP.png` du ZIP sont gardés tels quels.
