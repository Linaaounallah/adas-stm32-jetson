# 08 — Réseau de neurones (CNN) : entraînement sur PC, utilisation sur la Jetson

Ce fichier explique la deuxième méthode de reconnaissance ajoutée au projet : un petit réseau de neurones convolutif (CNN) entraîné sur le PC avec la carte graphique NVIDIA, puis lu par OpenCV dans le programme. Il répond à la ligne « modèle de classification, par exemple CNN » du tableau § 9 du cahier des charges.

La méthode par modèles (fichiers 03 à 06) reste en place et reste la méthode par défaut. Le CNN s'active avec l'option `--cnn`. Les deux sont comparées chiffres à l'appui au § 6.

> **Mise à jour du 02/12/2026 (nuit).** Le réseau livré a maintenant **29 classes** : toutes les limitations de 20 à 120, fin de limitation, STOP, cédez le passage, sens interdit, dangers, obligations, AUTRE. Les § 4 à 6 ci-dessous décrivent le réseau à 11 classes (essai 2), dont la méthode est inchangée. Ce qui change et les nouveaux résultats sont au fichier 10, § 4. L'ancien réseau est gardé dans `essai2_11_classes/` (supprimé).

> **Mise à jour du 02/12/2026 (soir).** Le réseau livré a été réentraîné avec en plus 50 223 photos françaises (Panoramax) : 97,47 % sur des photos françaises jamais vues, contre 29,9 % de lecture avant. Commande : `python tools/train_cnn.py --modele petit --francais --dossier models/essai3_petit_fr`. Le réseau à 29 classes appris sur GTSRB seul est gardé dans `essai2b_gtsrb_29_classes/` (supprimé). La méthode par défaut n'est plus les modèles : c'est le traitement d'image + ce réseau, sans YOLO depuis le 07/12/2026. Nouvel entraînement avec les photos belges et les scènes GTSDB : Guide 19.

> **Mise à jour du 07/12/2026.** Le réseau en service est maintenant l'**essai 9** : mêmes couches, appris en plus sur 3 020 photos belges (BelgiumTSC) et 1 646 découpes des scènes GTSDB 0 à 599, avec 10 % des tirages réservés à la classe AUTRE. Commande : `python tools/train_cnn.py --modele petit --francais --belge --scenes --part-autre 0.10 --dossier models/essai9_petit_autre10`. Sur les 300 scènes de rue jamais vues : 63,3 % des panneaux proches lus (62,0 % avant), 0 fausse alerte (6 avant). L'essai 3 reste dans `models/essai3_petit_fr/`. Détail et comparaison des 6 essais : Guide 19 § 15.8 et 15.9.

## 1. Ce qui change, ce qui ne change pas

| Étape | Méthode par modèles | Méthode CNN |
|---|---|---|
| Caméra, masque rouge, zones candidates | `red_detection.py` | **identique** |
| Lecture du contenu de la zone | `classifier.py` : corrélation avec les images de `dataset/templates/` | `cnn_classifier.py` : réseau `models/panneaux_cnn.onnx` |
| Score envoyé | corrélation (0 à 1) | probabilité donnée par le réseau (0 à 1) |
| Vote 3 sur 5, UART `SIGN,30,97` toutes les 200 ms | `vote.py`, `link.py` | **identique** |
| Bibliothèques sur la Jetson | OpenCV, NumPy, pyserial | **les mêmes** (le réseau est lu par `cv2.dnn`) |

PyTorch ne sert qu'à l'entraînement, sur le PC. La Jetson ne reçoit qu'un fichier `.onnx` de quelques mégaoctets et un fichier texte avec les noms des classes.

## 2. Logiciels installés sur le PC et pourquoi

| Logiciel | Version installée | Rôle | Pourquoi celui-là |
|---|---|---|---|
| Pilote NVIDIA | 581.86 (CUDA 13.0) | Donne accès à la carte graphique | Déjà présent sur le PC. `nvidia-smi` affiche la version |
| Python | 3.13 | Langage du projet | Déjà installé ; PyTorch fournit des paquets pour 3.13 |
| PyTorch | 2.11.0 + cu128 | Construction et entraînement du réseau | Bibliothèque la plus documentée pour ce genre de travail ; la version `cu128` embarque CUDA 12.8, compatible avec un pilote 13.0, donc **rien d'autre à installer** (pas de CUDA Toolkit, pas de cuDNN) |
| torchvision | 0.26.0 + cu128 | Téléchargement de GTSRB | Contient un lecteur tout prêt du jeu de données GTSRB |
| onnx | 1.23 | Export du réseau | Format standard lisible par OpenCV, TensorRT, etc. |
| OpenCV, NumPy, Pillow, pyserial | ceux de `requirements.txt` | Reste du programme | Inchangés |

Carte utilisée pour les essais : NVIDIA GeForce RTX 3050 Laptop, 6 Go.

## 3. Installation, commande par commande

Depuis le dossier `JetsonNano`, dans PowerShell :

```powershell
py -3.13 -m venv .venv
```
Crée un environnement Python isolé dans `.venv` : les paquets du projet ne se mélangent pas avec le reste du PC.

```powershell
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements.txt
```
Installe OpenCV, NumPy, Pillow et pyserial (comme au fichier 01).

```powershell
.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
```
Installe PyTorch **avec CUDA**. L'option `--index-url` est indispensable : sans elle, pip installe la version « processeur seul » et la carte graphique n'est pas utilisée. Téléchargement d'environ 2,5 Go.

> **État au 02/12/2026 (soir).** Une fois les entraînements finis, PyTorch et Ultralytics ont été désinstallés du `.venv` pour libérer 4,5 Go (le dossier est passé de 4 814 à 309 Mo). Le programme, les tests et tous les outils de mesure marchent sans eux ; seuls `tools/train_cnn.py` et `tools/train_yolo.py` en ont besoin. Pour réentraîner : la commande ci-dessus, puis `.venv\Scripts\python.exe -m pip install ultralytics` pour YOLO (Guide 17 (supprimé), § 7). Les scènes GTSDB au format YOLO ont aussi été mises à la Corbeille : `python tools/preparer_yolo_gtsdb.py` les recrée.

```powershell
.venv\Scripts\python.exe -m pip install onnx
```
Nécessaire à l'export du réseau.

Vérification :
```powershell
.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```
Doit afficher `True` et le nom de la carte. Si c'est `False` : pilote NVIDIA trop ancien (mettre à jour par GeForce Experience ou nvidia.com) ou PyTorch installé sans `--index-url`.

## 4. Les données : GTSRB

GTSRB (*German Traffic Sign Recognition Benchmark*) est le jeu public de référence pour la reconnaissance de panneaux : environ 39 000 photos d'entraînement et 12 600 de test, 43 sortes de panneaux, prises en conditions réelles (nuit, flou de bougé, contre-jour, panneaux sales). Les panneaux allemands ont la même forme que les panneaux tunisiens et français pour les classes du cahier des charges.

Il est téléchargé automatiquement par torchvision au premier lancement de l'entraînement, dans `dataset/gtsrb/` (environ 350 Mo, ignoré par git grâce à `.gitignore`).

Regroupement des 43 classes GTSRB en 11 classes pour le projet (essai 2 ; le regroupement en 29 classes est dans `road_sign_recognition/classes.py`, fichier 10) :

| Classe du projet | Classes GTSRB | Envoyé au central |
|---|---|---|
| 20, 30, 50, 60, 70, 80, 100, 120 | 0, 1, 2, 3, 4, 5, 7, 8 | `SIGN,<vitesse>,<confiance>` |
| STOP | 14 | `SIGN,STOP,<confiance>` |
| FIN (fin de limitation) | 6 (fin du 80) et 32 (fin de toutes les interdictions) | `SIGN,NONE,0` tant que le central n'a pas de mot-clé pour ce panneau (fichier 07) |
| AUTRE | les 31 autres panneaux + exemples négatifs fabriqués | `SIGN,NONE,0` |

Pourquoi une classe AUTRE : un réseau de classification choisit toujours une réponse parmi ses classes. Sans classe « rien de connu », un panneau « cédez le passage » ou un objet rouge serait forcément lu comme une vitesse. La classe AUTRE apprend à dire « ce n'est aucun des panneaux du cahier des charges ».

Exemples négatifs ajoutés (3 000) : moitié de fonds aléatoires avec une tache rouge (ce que la détection rouge peut envoyer par erreur), moitié de vrais panneaux mal cadrés, décalés de 40 à 60 % (ce que donne une zone candidate mal placée).

**Panneaux dessinés ajoutés (2 700)** : 300 par classe pour les 8 vitesses et STOP, dessinés dans une scène complète (fond, éclairage, flou, bruit, compression JPEG), puis retrouvés par la vraie détection rouge du programme et découpés comme elle le fait. Les polices utilisées (Verdana, Tahoma, Calibri, Segoe UI, Trebuchet, Franklin Gothic, Corbel, Candara) sont **différentes** de celles du banc d'essai (Bahnschrift, Arial) : le banc mesure donc le réseau sur des polices qu'il n'a jamais vues. Pourquoi ces images sont nécessaires : voir § 6.

Il n'y a pas de 90 ni de 110 dans GTSRB. Le réseau à 29 classes les apprend sur 700 dessins chacun (fichier 10) ; des photos restent préférables (§ 9).

## 5. L'entraînement, étape par étape

Commande :
```powershell
.venv\Scripts\python.exe tools\train_cnn.py
```
Options : `--epochs 30` (nombre de passages sur les données, 20 par défaut), `--lot 256` (images traitées ensemble), `--seuil 0.8` (seuil de confiance utilisé dans le rapport), `--seed 0` (tirage aléatoire reproductible).

Ce que fait le script `tools/train_cnn.py` :

1. **Chargement** : toutes les images sont réduites à 56 × 56 pixels et gardées en mémoire (environ 400 Mo). Le premier lancement télécharge et décompresse GTSRB puis lit 39 000 petits fichiers : compter 15 minutes. Le résultat est mis en cache dans `dataset/gtsrb/cache_56_numeros.npz` (numéros GTSRB d'origine, valable quel que soit le regroupement des classes) ; les lancements suivants chargent tout en quelques secondes.
2. **Séparation entraînement / validation sans fuite** : GTSRB range ses photos par « pistes » de 30 images du **même panneau physique** filmé en s'approchant. Si on tirait la validation au hasard, une photo presque identique serait des deux côtés et la précision mesurée serait trop belle. Ici, une piste sur dix part entière en validation.
3. **Tirage équilibré** : GTSRB contient 2 000 images de 50 mais seulement 200 de 20. Chaque lot est tiré pour que toutes les classes soient vues aussi souvent.
4. **Augmentation**, calculée sur la carte graphique à chaque lot : rotation ± 10°, zoom 0,80 à 1,15, décalage ± 8 %, luminosité, contraste, saturation, flou, bruit. Le réseau voit ainsi des variantes qu'il n'a jamais vues telles quelles, ce qui l'empêche d'apprendre par cœur. **Jamais de miroir** : il inverserait les chiffres.
5. **Réseau** `PetitCNN` : trois blocs de deux convolutions 3 × 3 (32, 64 puis 128 filtres), chacune suivie d'une normalisation (BatchNorm) et d'une ReLU, un sous-échantillonnage (MaxPool) par bloc, puis deux couches entièrement connectées avec Dropout. Environ 1,47 million de paramètres. Il est volontairement fait uniquement de couches que l'importeur ONNX d'OpenCV 4.1 (celui de JetPack 4.6) sait lire.
6. **Optimisation** : AdamW, taux d'apprentissage en « un cycle » (monte puis redescend), lissage des étiquettes 0,05 (le réseau évite d'être sûr à 100 %, ce qui rend la probabilité plus honnête).
7. **Choix du meilleur état** : à chaque époque, précision mesurée sur la validation ; on garde la meilleure.
8. **Test final** sur le jeu de test officiel GTSRB, jamais utilisé avant : précision par classe, matrice de confusion, erreurs critiques (une vitesse lue à la place d'une autre).
9. **Export ONNX** (opset 11) puis **vérification** : le fichier est relu avec OpenCV et ses sorties sont comparées à celles de PyTorch.

Fichiers produits dans `models/` :

| Fichier | Contenu |
|---|---|
| `panneaux_cnn.onnx` | Le réseau, à copier sur la Jetson |
| `panneaux_cnn.txt` | Les 11 noms de classes, dans l'ordre des sorties |
| `entrainement.csv` | Perte et précisions à chaque époque (courbe d'apprentissage pour le rapport) |
| `rapport_test.txt` | Résultats sur le test officiel |
| `confusion_test.png` | Matrice de confusion |
| `entrainement_log.txt` | Tout ce que le script a affiché |

## 6. Résultats

### Sur de vraies photos : jeu de test officiel GTSRB (12 630 images jamais vues)

| Classe | 20 | 30 | 50 | 60 | 70 | 80 | 100 | 120 | FIN | STOP | AUTRE |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Lue correctement (%) | 100 | 100 | 99,9 | 99,1 | 99,4 | 99,7 | 100 | 100 | 97,1 | 100 | 99,9 |

- Précision globale : **99,79 %**.
- Une vitesse lue à la place d'une autre : 5 images sur 4 170. Avec le seuil de 0,80, une seule de ces erreurs passe ; les autres deviennent `UNKNOWN`, puis le vote 3 sur 5 les écarte.
- Avec le seuil de 0,80 : 98,65 % des images sont acceptées, et 99,99 % des images acceptées sont justes.
- Matrice de confusion : `models/confusion_test.png`. Les rares erreurs partent presque toutes vers AUTRE, c'est-à-dire un refus, ce qui est le côté sûr.

### Sur le banc d'essai (scènes dessinées, graine 7, 120 scènes par classe)

| Mesure | Méthode par modèles | CNN, essai 1 (GTSRB seul) | CNN, essai 2 (version livrée) |
|---|---|---|---|
| Panneau lu correctement, image par image | 86,7 % | 48,1 % | **93,8 %** |
| STOP | 61,7 % | 1,7 % | **87,5 %** |
| 30 / 50 / 70 | 95,8 / 93,3 / 95,8 % | 55,8 / 47,5 / 87,5 % | **96,7 / 95,0 / 95,8 %** |
| Panneau confondu avec un autre | 0 | 0 | 0 |
| Fausse alerte (sens interdit, bloc rouge, scène vide) | 0 % | 0 % | 0,3 % (1 bloc rouge lu « 20 » sur 360 scènes, image isolée) |
| Séquence de 10 images validée (vote 3 sur 5) | 92,5 à 97,5 % | 7,5 à 87,5 % | **97,5 %** pour chaque classe |
| Images avant validation | 3,1 à 5,7 (STOP) | — | **3,0 à 3,1** |
| Temps par zone candidate sur PC | 1,8 ms | 0,8 ms | 0,8 ms |

Avec les neuf classes (`--classes STOP,20,30,50,60,70,80,100,120`, 80 scènes par classe) : **93,9 %** image par image, 0 confusion, 0 fausse alerte, et **100 %** des séquences validées (20 par classe), en 3 images environ. La méthode par modèles ne sait pas lire 20, 60, 80, 100 ni 120.

### Ce que montre l'essai 1, et pourquoi l'essai 2

Le premier réseau, entraîné sur GTSRB seul, lisait 99,8 % des vraies photos mais refusait presque tous les STOP dessinés. En regardant ses sorties, la bonne classe arrivait souvent en tête, mais avec une confiance trop faible, et le STOP partait vers AUTRE. Deux causes :

1. **Le cadrage** : les photos GTSRB sont cadrées plus serré que les zones trouvées par la détection rouge (qui ajoute 8 % de marge). Corrigé en gardant la même partie centrale à l'entraînement et dans le programme (`CADRAGE`), et en élargissant le zoom de l'augmentation.
2. **Le style des images** : les exemples négatifs « tache rouge à plat » ressemblent à un STOP imprimé, qui est lui aussi un aplat de rouge. Le réseau avait appris « rouge uni = AUTRE ». Corrigé en ajoutant des panneaux dessinés à l'entraînement (§ 4).

C'est un cas classique d'écart de domaine : un réseau excellent sur les photos qu'il connaît peut se tromper sur des images d'un autre type. Les panneaux du prototype seront imprimés et filmés par une autre caméra que celles de GTSRB : d'où l'importance de la campagne de photos réelles (§ 9).

### Limites à garder en tête

- Le banc d'essai est moins indépendant pour le réseau que pour la méthode par modèles : les panneaux dessinés de l'entraînement utilisent le même générateur de fonds et d'éclairage que le banc. Seules les polices et le tirage aléatoire diffèrent. La mesure vraiment indépendante sur photos réelles est celle de GTSRB.
- Rien n'a encore été mesuré sur la Jetson ni avec la caméra du prototype et des panneaux imprimés (EXG-61).
- Le seuil de 0,80 a été choisi sur GTSRB ; à revoir avec les vraies photos du prototype.

## 7. Utiliser le réseau dans le programme

Sur PC, depuis `JetsonNano` :
```powershell
.venv\Scripts\python.exe main.py --cnn
```
Webcam du PC, lecture par le réseau. Le reste (cadre vert ou orange, vote, ligne `UART: SIGN,...`) est identique à la méthode par modèles. Pour tester sans panneau imprimé : afficher une photo de panneau sur un téléphone devant la webcam.

```powershell
.venv\Scripts\python.exe main.py --cnn --image dataset\templates\STOP.png
```
Une seule image, sans caméra.

```powershell
.venv\Scripts\python.exe tools\evaluate.py --cnn --sequences 40
.venv\Scripts\python.exe tools\evaluate.py --cnn --classes STOP,20,30,50,60,70,80,100,120
```
Banc d'essai avec le réseau ; la deuxième commande ajoute les vitesses que la méthode par modèles ne connaît pas.

```powershell
.venv\Scripts\python.exe -m unittest discover -s tests
```
Les tests du réseau (`CnnTest`) ne tournent que si `models/panneaux_cnn.onnx` existe ; sinon ils sont signalés « skipped ».

Fonctionnement de `road_sign_recognition/cnn_classifier.py` :

1. Garde la partie centrale de la zone candidate (`CADRAGE = 48/56`), exactement comme à l'entraînement.
2. `cv2.dnn.blobFromImage` : redimensionne à 48 × 48, passe de BGR (OpenCV) à RVB (PyTorch), ramène les pixels entre −1 et 1.
3. `net.forward()` donne 11 nombres (logits) ; la fonction softmax les transforme en probabilités qui somment à 1.
4. Si la classe la plus probable est AUTRE, ou si sa probabilité est sous `SEUIL = 0,80` : réponse `UNKNOWN`.

Le score envoyé au central (`SIGN,30,97`) est alors une **probabilité** estimée par le réseau, ce qui correspond mieux au mot « confiance » du cahier des charges que la corrélation de la méthode par modèles.

## 8. Sur la Jetson Nano

Rien à installer de plus : OpenCV 4.1.1 de JetPack lit le fichier ONNX.

```bash
scp -r models/ <utilisateur>@<ip-jetson>:~/ADAS/JetsonNano/
python3 main.py --csi --port /dev/ttyTHS1 --cnn
```
Seuls `panneaux_cnn.onnx` et `panneaux_cnn.txt` sont nécessaires ; `dataset/gtsrb/` et `.venv/` ne doivent **pas** être copiés.

Temps de calcul mesuré sur le PC (processeur, OpenCV) : 0,8 ms par zone candidate avec tous les cœurs, 2,9 ms avec un seul. Le réseau fait environ 90 millions de multiplications par zone. Sur les quatre cœurs ARM de la Jetson, il faut s'attendre à quelques dizaines de millisecondes par zone : **à mesurer** avec `--log` (colonne `reconnaissance_ms`). Si c'est trop lent : limiter à une zone candidate par image, ou passer par TensorRT (§ 9).

## 9. Pour aller plus loin

| Amélioration | Comment | Intérêt |
|---|---|---|
| Photos du prototype | Enregistrer les zones candidates vues par la caméra CSI (ajouter un `cv2.imwrite` dans `recognize`), les trier par classe dans des dossiers, les ajouter à l'entraînement | Le réseau apprend la caméra, l'éclairage et les panneaux imprimés réels : c'est l'amélioration qui compte le plus |
| 90 et 110 km/h | Même méthode, ou panneaux dessinés (`panneaux_dessines` dans `train_cnn.py`) | Ces vitesses n'existent pas dans GTSRB |
| Fin de limitation | La classe FIN existe déjà dans le réseau ; il manque une détection de cercle sans rouge (transformée de Hough) et le mot-clé côté central | EXG-31 |
| TensorRT | `trtexec --onnx=panneaux_cnn.onnx --saveEngine=panneaux.trt --fp16` sur la Jetson | Calcul sur le GPU de la Jetson, plusieurs fois plus rapide |
