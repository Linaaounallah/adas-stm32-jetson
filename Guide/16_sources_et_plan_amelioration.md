# 16 — Projets semblables, sources et plan pour améliorer le réseau

Version du 02/12/2026. Projets publics proches du nôtre, ce qu'on peut leur reprendre, et le plan proposé pour ajouter des photos et réentraîner le réseau. **Rien n'est encore téléchargé ni réentraîné** : le plan attend la validation.

> **Mise à jour du 02/12/2026 (soir).** Le plan a été suivi : Panoramax et GTSDB téléchargés, réseau réentraîné avec les photos françaises, ResNet réduit essayé, YOLO11n entraîné sur GTSDB et comparé. Résultats et choix : fichier 17.

## 1. Projets GitHub proches

| Projet | Ce qu'il fait | Ce qu'on peut en reprendre |
|---|---|---|
| [vietanhdev/open-adas](https://github.com/vietanhdev/open-adas) | Système ADAS complet sur Jetson Nano, avec détection des panneaux | Organisation d'un ADAS sur Nano, utilisation de ResNet-18 pour classer les panneaux |
| [cannonyao/jetson-car](https://github.com/cannonyao/jetson-car) | Voiture Jetson Nano qui lit des panneaux et commande ses moteurs (L298N), basée sur jetson-inference | Montage proche de notre maquette |
| [dusty-nv/jetson-inference](https://github.com/dusty-nv/jetson-inference) | Bibliothèque officielle NVIDIA pour l'inférence sur Jetson (TensorRT) | Piste pour accélérer le réseau sur la Jetson plus tard |
| [HO4X/TSR_JetsonTX2](https://github.com/HO4X/TSR_JetsonTX2) | Classification des 43 classes GTSRB avec MobileNet sur Jetson TX2 | Réseau léger de type MobileNet |
| [aarcosg/tsr-torch](https://github.com/aarcosg/tsr-torch) | Réseaux avec « spatial transformer » sur GTSRB | Méthode parmi les plus précises sur GTSRB (voir section 3) |
| [citlag/European-Traffic-Sings](https://github.com/citlag/European-Traffic-Sings) | Jeu de panneaux de six pays européens, dont des photos françaises prises à Belfort (UTBM) | Panneaux français ; accès sur demande, usage académique |

Rapports et articles à lire :

- NVIDIA, [projet du mois : aide à la conduite avec une Jetson Nano](https://developer.nvidia.com/blog/jetson-project-of-the-month-driver-assistance-system-using-jetson-nano/), et la [page du projet ADAS](https://developer.nvidia.com/embedded/community/jetson-projects/adas)
- [Reconnaissance de panneaux en temps réel, ICTC 2024 (PDF)](https://taiduc1001.github.io/assets/pdf/ICTC_2024_TrafficSignRealTime.pdf)
- [Rapport d'un projet de voiture RC autonome, université du Tennessee (PDF)](https://nics.utk.edu/wp-content/uploads/sites/46/2023/02/RC-Report.pdf)
- [Mémoire de master 2024, université de Valence (PDF)](https://www.uv.es/lapeva/Thesis/TFM_2024_Yanzhang_Song.pdf)
- Houben et al., [German Traffic Sign Detection Benchmark, IJCNN 2013 (PDF)](https://www.ini.rub.de/upload/file/1470692848_e7f65a6c27d4c0ec0c71/HoubenEtAl_GTSDB_IJCNN2013.pdf), et Stallkamp et al., [GTSRB, IJCNN 2011 (PDF)](https://www.ini.rub.de/upload/file/1470692848_f03494010c16c36bab9e/StallkampEtAl_GTSRB_IJCNN2011.pdf)
- [Réseaux Inception pour les panneaux, arXiv 1511.02992](https://arxiv.org/pdf/1511.02992)

## 2. Photos à ajouter

| Jeu | Contenu | Taille | Licence | Intérêt pour nous |
|---|---|---|---|---|
| [Panoramax, panneaux français classés](https://huggingface.co/datasets/Panoramax/classified_fr_road_signs) | Plus de 66 000 panneaux **français** découpés, plus de 250 classes aux codes officiels (A = danger, B = prescription) | 742 Mo (`train.zip` 590 Mo, `val.zip` 152 Mo) | etalab-2.0 (libre) | Comble le principal manque : vraie fin de limitation française, 90 et 110 en photos (aujourd'hui appris seulement sur des dessins), panneaux français de danger et d'obligation |
| [GTSDB](https://benchmark.ini.rub.de/gtsdb_dataset.html) | 900 scènes routières entières 1360 × 800 avec la position de chaque panneau | environ 1,6 Go | académique | Mesurer la **détection** sur de vraies scènes complètes (aujourd'hui elle est mesurée sur des découpes GTSRB), et compter les fausses alertes sur de vrais fonds de rue |
| BelgiumTS ([page ETH Zurich](http://btsd.ethz.ch/shareddata/)) | Panneaux belges, de dessin très proche des panneaux français | non indiquée | académique | Optionnel si Panoramax ne suffit pas |

Panoramax publie aussi [un classifieur YOLOv8](https://huggingface.co/Panoramax/classify_fr_road_signs) entraîné sur ce jeu (précision annoncée 98,7 %, mesurée par ses auteurs). Il ne peut pas tourner tel quel sur notre Jetson (OpenCV 4.1.1, Python 3.6), mais il confirme que ces photos permettent d'apprendre les panneaux français.

## 3. Méthodes qui marchent, et ce qu'on peut garder sur la Jetson

| Méthode | Résultat publié | Utilisable avec OpenCV 4.1.1 sur la Jetson ? |
|---|---|---|
| Petit CNN + BatchNorm + augmentation (notre réseau) | 99,47 % sur GTSRB (nos mesures, 29 classes) | Oui, déjà en place |
| Plus de données réelles du pays visé | Réduit l'écart entre l'entraînement et la caméra | Oui : ne change que le fichier ONNX |
| ResNet-18 réduit (blocs résiduels) | Utilisé par open-adas sur Jetson Nano | Oui : convolutions, BatchNorm, additions, moyenne globale, toutes lues par OpenCV 4.1 (à vérifier par un essai) |
| Spatial transformer (STN) | 99,67 à 99,81 % sur GTSRB | **Non** : l'opération `grid_sample` n'existe pas dans OpenCV 4.1.1 |
| MobileNetV2 | Réseau léger classique sur Jetson | Incertain : la fonction ReLU6 est exportée en `Clip` d'une façon qu'OpenCV 4.1.1 lit mal |
| YOLO (détection par réseau) | Très bon sur scènes complètes | Non sans changer l'approche (détection par couleur et forme, notée en traitement d'image) et sans TensorRT |
| Négatifs difficiles : les fausses alertes réelles réinjectées dans la classe AUTRE | Méthode standard | Oui |
| Moyenne de plusieurs réseaux (ensemble) | Souvent un peu plus précis qu'un seul réseau | Possible mais multiplie le temps de calcul |

## 4. Plan proposé

1. Télécharger Panoramax (742 Mo) et GTSDB (1,6 Go) dans `dataset/`, chacun dans son dossier.
2. Faire correspondre les codes français à nos 29 classes (B14 = limitation, B33 = fin de limitation, AB4 = stop, AB3a = cédez le passage, B1 = sens interdit, A13a = école, A13b = piétons, A1a/A1b/A1c = virages, B21… = obligations) et compter les photos par classe.
3. Mesurer **le réseau actuel** sur les photos françaises de validation : c'est la référence « avant ».
4. Réentraîner deux réseaux sur GTSRB + Panoramax + dessins + négatifs : le petit CNN actuel, plus longtemps, et un ResNet-18 réduit en 48 × 48.
5. Garder celui qui fait le mieux sur les photos françaises jamais vues, à condition que son fichier ONNX se charge avec OpenCV 4.1.1 (vérifié sur le PC avec Python 3.6 et `opencv-python 4.1.1.26`).
6. Mesurer la chaîne complète sur les 900 scènes GTSDB : panneaux trouvés, lus, fausses alertes.
7. Tout noter ici et dans les fichiers 05 et 08, avec les mesures avant/après.
