# Guide — partie vision du ADAS miniature (Jetson Nano)

Version du 02/12/2026. Ce dossier explique en détail la version améliorée du code `JetsonNano/` : ce qui a changé, pourquoi, comment l'installer, le lancer, le tester et le régler.


## Ordre de lecture

| Fichier | Contenu |
|---|---|
| [01_installation_PC_Windows.md](01_installation_PC_Windows.md) | Logiciels à installer sur le PC, commandes, premier lancement |
| [02_installation_Jetson_Nano.md](02_installation_Jetson_Nano.md) | Préparation de la Jetson : JetPack, paquets, caméra, UART, câblage vers le STM32 central |
| [03_fonctionnement_detaille.md](03_fonctionnement_detaille.md) | Chaque étape du traitement d'image et de la reconnaissance, avec le pourquoi |
| [04_modifications.md](04_modifications.md) | Ce qui a changé par rapport au ZIP d'origine, fichier par fichier |
| [05_tests_et_resultats.md](05_tests_et_resultats.md) | Banc d'essai, tests unitaires, résultats avant/après, limites |
| [06_reglages_et_depannage.md](06_reglages_et_depannage.md) | Paramètres réglables et solutions aux problèmes courants |
| [08_cnn_entrainement.md](08_cnn_entrainement.md) | Réseau de neurones : logiciels, commandes, entraînement sur la carte NVIDIA du PC, résultats, utilisation sur la Jetson |
| [09_essais_webcam_et_detection.md](09_essais_webcam_et_detection.md) | Essais webcam, diagnostic sur vraies photos, correction de la détection, mesures avant/après |
| [10_nouveaux_panneaux.md](10_nouveaux_panneaux.md) | Tous les panneaux du cahier des charges : détection par couleur (rouge, bleu, clair), par forme (rond, triangles) et par transformée de Hough, réseau à 29 classes, mesures |
| [16_sources_et_plan_amelioration.md](16_sources_et_plan_amelioration.md) | Projets GitHub semblables, rapports, jeux de photos (panneaux français Panoramax, scènes GTSDB), méthodes publiées et plan pour réentraîner le réseau |
| [19_traitement_image_pas_a_pas.md](19_traitement_image_pas_a_pas.md) | **Méthode par défaut (sans YOLO)** expliquée étape par étape avec formules, code et figures ; deux améliorations tirées du cours (croissance de régions, granulométrie) ; nouvelles données (BelgiumTSC, scènes GTSDB) ; réseau de neurones expliqué pour débutant ; réentraînement (6 essais, essai 9 en service) ; toutes les commandes et logiciels |

### Pour débuter : comprendre depuis zéro, avec les formules

Ces trois fichiers reprennent tout le projet pour quelqu'un qui débute : chaque opération expliquée en mots simples, sa formule mathématique, un exemple chiffré vérifié avec OpenCV, et le lien avec le cours de vision industrielle (M. Charfi, ENSIT). **Ouvrir avec l'aperçu Markdown de VS Code (`Ctrl+Maj+V`) pour voir les formules.**

| Fichier | Contenu |
|---|---|
| [11_comprendre_traitement_image.md](11_comprendre_traitement_image.md) | Image numérique, flou gaussien, RVB → TSV, CLAHE, seuillage, morphologie, contours, formes, moments, transformée de Hough, Otsu, corrélation ZNCC, vote, UART ; tableau de correspondance avec les diapositives du cours |
| [12_comprendre_IA.md](12_comprendre_IA.md) | IA et apprentissage, neurone, ReLU, convolution, BatchNorm, MaxPool, softmax, entropie croisée, descente de gradient, rétropropagation, AdamW, augmentation, évaluation, export vers la Jetson |
| [13_code_python_explique.md](13_code_python_explique.md) | Le code Python de la Jetson, fichier par fichier, lignes importantes commentées |

## Résumé en une page

La chaîne de traitement du ZIP est conservée : **caméra → masque rouge HSV → contours → zone du panneau → comparaison avec des modèles → validation sur plusieurs images → UART**. Aucune bibliothèque nouvelle n'est nécessaire sur la Jetson : seulement OpenCV, NumPy et pyserial, déjà prévus.

Les améliorations portent sur la robustesse :

1. **Détection** : contraste rehaussé dans les zones sombres (CLAHE), nettoyage du masque, rejet des formes ni rondes ni octogonales, marge autour du panneau, plusieurs candidats essayés au lieu d'un seul.
2. **Reconnaissance** : on ne compare plus toute l'image du panneau, mais uniquement son **contenu** (chiffres ou lettres), isolé à l'intérieur de la forme rouge, binarisé avec un seuil automatique (Otsu) puis recadré à taille fixe. La comparaison tolère un décalage, une rotation de ±8° et une police différente.
3. **Rejet** : un modèle « sens interdit » sert à refuser ce panneau rond rouge qui n'est pas dans le périmètre obligatoire.
4. **Validation** : vote « 3 sur 5 dernières images » au lieu de « 3 images identiques de suite ».
5. **UART** : format aligné sur le code du nœud central (`SIGN,30,97`), envoi toutes les 200 ms, y compris `SIGN,NONE,0` qui sert de heartbeat.
6. **Outils** : caméra CSI de la Jetson, fichier de mesures CSV, mode sans écran, banc d'essai chiffré, tests unitaires.

Résultats sur le banc d'essai (scènes de synthèse jamais utilisées pour les réglages) :

| Mesure | ZIP d'origine | Version améliorée |
|---|---|---|
| Panneau lu correctement, image par image | 6,7 % | **86,7 %** |
| Panneau validé sur une séquence de 10 images (panneau qui s'approche) | 0 à 17,5 % selon la classe | **92,5 à 97,5 %** |
| Panneau confondu avec un autre | 0 | **0** |
| Fausse alerte sur un sens interdit, un bloc rouge ou une scène vide | 5,0 % | **0 %** |
| Temps de traitement d'une image 320 × 240 sur PC | — | 2,6 ms |

### Deuxième méthode : réseau de neurones (option `--cnn`)

Un petit CNN (1,5 million de paramètres) entraîné sur le PC avec la carte NVIDIA, sur le jeu public GTSRB (vraies photos) complété par des panneaux dessinés. Il remplace uniquement l'étape « comparaison avec des modèles » ; détection rouge, vote et UART ne changent pas, et la Jetson le lit avec OpenCV sans rien installer de plus. Détails, commandes et explications : fichier 08.

| Mesure | Modèles | CNN |
|---|---|---|
| Vraies photos GTSRB (12 630 images de test) | — | **99,8 %** |
| Banc d'essai, image par image | 86,7 % | **93,8 %** |
| Banc d'essai, séquences validées | 92,5 à 97,5 % | **97,5 %** |
| Images avant validation | 3,1 à 5,7 | **3,0 à 3,1** |
| Classes lues | STOP, 30, 50, 70 | STOP, 20, 30, 50, 60, 70, 80, 100, 120 (fin de limitation reconnue par le réseau mais pas encore détectée) |
| Confusions entre panneaux | 0 | 0 |

### Essais webcam et vraies photos (fichier 09)

Le premier essai webcam a montré que seul le STOP était bien trouvé. Mesurée sur 4 440 vraies photos GTSRB, la **détection rouge ne trouvait que 16 % des panneaux** : le banc de synthèse ne montrait pas ce défaut. Après correction (enveloppe convexe, disque blanc intérieur, seuils réglés sur photos) :

| Vraies photos GTSRB | Avant | Après |
|---|---|---|
| Panneau trouvé par la détection | 16,4 % | **79,1 %** |
| Panneau lu, une seule image, réseau | 16,1 % | **75,7 %** |
| Panneau lu, une seule image, modèles | 6,4 % | 20,8 %, avec **391 vitesses confondues** |
| Fausse alerte sur 8 190 photos d'autres panneaux (réseau) | 0 % | 0,06 % |

La méthode par modèles ne connaît que 30, 50 et 70 : sur de vraies photos, elle lit souvent un 80 ou un 60 comme une autre vitesse. Le réseau est nettement plus sûr ; le choix de la méthode par défaut est à faire (fichier 07).

### Tous les panneaux du cahier des charges (fichier 10)

Ajout de 90, 110, fin de limitation (obligatoires) et des panneaux optionnels d'EXG-33 : cédez le passage, dangers (virages, piétons, école), sens interdit, obligations de direction. La détection cherche maintenant trois couleurs (rouge, bleu, disque clair), reconnaît la forme (rond, triangle pointe en haut ou en bas) et rattrape les contours coupés par la transformée de Hough. Le réseau passe à 29 classes, et sa réponse n'est acceptée que si elle correspond à la couleur et à la forme de la zone.

| Mesure | Résultat |
|---|---|
| Réseau, test officiel GTSRB (12 630 photos, 29 classes) | **99,47 %** |
| Panneau trouvé par la détection, 10 290 vraies photos de 26 classes | **78,9 %** |
| Panneau lu dès une image (détection + réseau) | **71,2 %**, 0,2 % de confusions |
| Fausses alertes sur 2 340 photos de panneaux hors projet | 0,21 % |
| Banc de synthèse : 90, 110, cédez, danger, obligation, sens interdit | **100 %** |
| Temps par image 640 × 480 sur PC (complet / `--rapide`) | 22,6 ms / 8,9 ms |

Les nouveaux panneaux ne sont lus que par le réseau (`--cnn`) : la méthode par modèles ne connaît que STOP, 30, 50 et 70.

Du 02/12/2026 au soir au 07/12/2026, la méthode par défaut était YOLO + réseau (fichier 17, supprimé). **Depuis le 07/12/2026, elle redevient traitement d'image + réseau, sans YOLO** (fichier 19) . YOLO n'est plus utilisé depuis le 07/12/2026 : l'option `--yolo` est retirée de `main.py` et ses fichiers ont été supprimés.

### Nettoyage du 07/12/2026

Le projet ne garde que ce qui sert au programme actuel (traitement d'image + petit réseau, sans YOLO) :

| Gardé | Supprimé (envoyé à la Corbeille de Windows) |
|---|---|
| `main.py`, `camera/`, `image_processing/`, `road_sign_recognition/`, `uart_communication/` | YOLO : `yolo_detector.py`, `train_yolo.py`, `preparer_yolo_gtsdb.py`, `test_tailles_yolo.py`, `comparer_methodes.py`, réseaux `yolo_*.onnx`, Guide 17 et ses images, 4 tests YOLO |
| `models/panneaux_cnn.*` (réseau en service = essai 9), `models/essai9_petit_autre10/`, `models/essai3_petit_fr/` (pour revenir en arrière) | Anciens réseaux : essais 1, 2, 2b, 4 (ResNet), 5, 6, 7 et 8 |
| `tools/` : entraînement, préparation des données, mesures, figures, comparaison des réseaux | Anciens paquets du 02/12/2026 (`pour_le_groupe/`, ZIP `ADAS-Miniature-VSCode_groupe.zip` et `-ameliore.zip`) |
| `tests/` : 10 tests, tous OK | |
| `essais/` : mesures brutes, `Guide/` : guides 00 à 19 (sans le 17) | |

Les résultats des essais supprimés restent écrits dans le Guide 19 (§ 15.8 et 15.9) et dans `essais/comparaison_reseaux_decoupes.txt`. Le ZIP du groupe est refait à partir du projet nettoyé : `projet/ADAS/ADAS-Vision-Jetson_groupe_2026-12-07.zip`, avec `LISEZMOI_JETSON.md` (logiciels, méthode, commandes Jetson).

Ces chiffres viennent d'images de synthèse. Ils ne remplacent pas la campagne avec la caméra du prototype et des panneaux imprimés exigée par EXG-61 (voir le fichier 05).

## Démarrage rapide

PC Windows, depuis le dossier `JetsonNano` :
```cmd
py -m venv .venv
.venv\Scripts\activate.bat
python -m pip install -r requirements.txt
python -m unittest discover -s tests
python main.py
```

Jetson Nano, depuis le dossier `JetsonNano` :
```bash
python3 main.py --csi --port /dev/ttyTHS1
```
