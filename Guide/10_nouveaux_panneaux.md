# 10 — Nouveaux panneaux : détection multi-couleurs et multi-formes, réseau à 29 classes

Version du 02/12/2026 (soir). Ce fichier décrit l'ajout de tous les panneaux du cahier des charges, obligatoires et optionnels. C'est la partie la plus riche du projet en traitement d'image et en IA ; chaque choix est justifié et mesuré.

## 1. Panneaux demandés par le cahier des charges

| Famille (CdC § 3) | Niveau | Avant | Maintenant |
|---|---|---|---|
| Limitations 20 à 120 km/h (EXG-30) | obligatoire | 20, 30, 50, 60, 70, 80, 100, 120 | **+ 90 et 110** |
| Fin de limitation (EXG-31) | obligatoire | reconnue par le réseau mais jamais détectée (pas de rouge) | **détectée** (Hough sur l'image en gris) |
| STOP (EXG-32) | obligatoire | oui | oui |
| Cédez le passage (EXG-33) | optionnel | non | **oui** |
| Danger : virage, école, passage piéton (EXG-33) | optionnel | non | **oui** : virage à gauche, à droite, double virage, piétons, école (enfants), autres dangers |
| Sens interdit (EXG-33) | optionnel | refusé volontairement | **oui** |
| Obligation de direction (EXG-33) | optionnel | non | **oui** : à droite, à gauche, tout droit, tout droit ou à droite, tout droit ou à gauche, contourner par la droite, par la gauche, giratoire |

La liste complète des 29 classes du réseau est dans `road_sign_recognition/classes.py`, seul endroit où elle est écrite. L'entraînement, la reconnaissance et les outils de mesure la lisent tous.

## 2. Ce que la nouvelle détection doit résoudre

L'ancienne détection ne cherchait que des **zones rouges, rondes ou octogonales**. Elle ne pouvait donc pas trouver :

| Panneau | Pourquoi l'ancienne détection échoue |
|---|---|
| Cédez le passage, danger | Triangle : remplissage du cercle englobant 0,41, refusé (seuil 0,70) |
| Obligations | Bleu |
| Fin de limitation | Ni rouge ni bleu : blanc, gris, noir |
| Sens interdit | La barre blanche coupe le disque rouge en deux demi-disques, qui ne sont pas ronds |

## 3. La détection, étape par étape (`image_processing/detection.py`)

Chaque zone trouvée porte trois informations : sa boîte, sa **couleur** (`rouge`, `bleu`, `clair`) et sa **forme** (`rond`, `triangle_haut`, `triangle_bas`, `hough`).

### 3.1 Masques de couleur

| Couleur | Plage HSV (OpenCV, H de 0 à 179) | Pourquoi |
|---|---|---|
| Rouge | H 0–12 et 160–179, S ≥ 60, V ≥ 25 | Réglé sur vraies photos (fichier 09). S ≥ 60 limite la peau sans la supprimer (peau claire : H = 10, S = 67) : la forme, le réseau et le vote font le reste |
| Bleu | H 100–125, S ≥ 70, V ≥ 20 | Bleu des panneaux, y compris à l'ombre. Le ciel passe aussi (H = 106, S = 105) : il n'a pas de contour rond, et le réseau a appris des taches bleues comme AUTRE |

Même préparation que pour le rouge : flou gaussien, passage en HSV, CLAHE sur V, ouverture puis fermeture morphologiques.

### 3.2 Reconnaissance de la forme : fonction `forme`

Tout se juge sur l'**enveloppe convexe** du contour, insensible au bord dentelé d'une vraie photo (fichier 09).

| Test | Calcul OpenCV | Résultat |
|---|---|---|
| Rond (disque, octogone) | `cv2.minEnclosingCircle` : surface de l'enveloppe ≥ 0,70 × surface du cercle | `rond` |
| Triangle | `cv2.minEnclosingTriangle` : surface de l'enveloppe ≥ 0,80 × surface du triangle | triangle |
| Sens de la pointe | Ordonnées des 3 sommets triées : si le sommet isolé est en bas | `triangle_bas` (cédez), sinon `triangle_haut` (danger) |

Valeurs de remplissage du cercle englobant : disque 1,0 ; octogone 0,90 ; carré 0,64 ; triangle 0,41. Un triangle remplit environ 100 % de son triangle englobant, un disque 60 %.

### 3.3 Contours extérieurs et trous : fonction `zones_couleur`

`cv2.findContours` avec `RETR_CCOMP` donne les contours extérieurs **et les trous**.

- **Contour extérieur rond ou triangulaire** : le panneau entier (STOP, sens interdit plein, obligation bleue, anneau isolé).
- **Trou rond ou triangulaire dans le rouge** : le fond blanc d'une limitation, d'un cédez le passage ou d'un danger. La zone du panneau est le trou agrandi autour de son **centre de gravité** (`cv2.moments`) : 1,45 fois pour un disque, 1,6 fois pour un triangle. Agrandir autour du centre de gravité est exact pour un triangle comme pour un cercle, car le bord rouge et le fond blanc ont le même centre de gravité.

Intérêt des trous : le fond blanc reste net et bien formé même quand le bord rouge touche un poteau, un toit ou un autre panneau.

### 3.4 Transformée de Hough sur les masques de couleur : `zones_hough_couleur`

`cv2.HoughCircles` cherche des cercles par vote : chaque point de bord vote pour les centres possibles, et un centre qui reçoit assez de votes donne un cercle. Le cercle est donc trouvé **même si son contour est coupé ou collé à autre chose**.

Appliquée au masque rouge, puis au masque bleu, sur une copie réduite à 320 pixels de large (rapide). Un cercle est gardé si au moins 25 % du disque est de la couleur (un anneau en remplit environ 35 %).

Ces zones ont la forme `hough` : Hough trouve aussi un cercle dans un triangle, donc seule la couleur de ces zones est sûre (§ 3.6).

Effet mesuré sur vraies photos : sens interdit de 34 % à 79 %, STOP de 75 % à 84 %, obligations de 45–75 % à 60–95 %.

### 3.5 Disques clairs (fin de limitation) : `zones_claires`

La fin de limitation n'a pas de couleur. On cherche des cercles par Hough sur l'image en **niveaux de gris** (après CLAHE), puis on ne garde que ceux dont l'intérieur est :

| Condition | Pourquoi |
|---|---|
| Peu saturé : S moyen ≤ 90 | Blanc, gris ou noir ; 90 et non 60 car, de nuit, ces panneaux paraissent bleutés (mesuré : 42 % → 62 % de fins de limitation trouvées) |
| Plus clair que l'anneau qui l'entoure, d'au moins 10 | Contraste relatif : valable de jour comme de nuit, contrairement à un seuil fixe de luminosité |
| Non uni : écart-type de V ≥ 12 | Il y a des bandes ou un chiffre ; une assiette ou une lampe unie est écartée |

Un disque clair qui recouvre une zone rouge est ignoré : c'est le fond blanc d'une limitation, déjà trouvé. Une seule zone claire est gardée par image.

### 3.6 Fusion détection + réseau : contrôle de cohérence

`road_sign_recognition/classes.py` donne pour chaque classe la zone où elle peut se trouver (`ZONE_ATTENDUE`). Dans `recognize`, une lecture du classifieur n'est acceptée que si la zone est compatible (fonction `coherent`) :

| Classe lue | Zone acceptée |
|---|---|
| Vitesses, STOP, sens interdit | rouge, rond (ou Hough rouge) |
| Cédez le passage | rouge, triangle pointe en bas (ou Hough rouge) |
| Dangers | rouge, triangle pointe en haut (ou Hough rouge) |
| Obligations | bleu, rond (ou Hough bleu) |
| Fin de limitation | clair, rond |

Exemple : si le réseau lit « STOP » dans un cercle bleu, la lecture est refusée. Les deux sources d'information, géométrique et apprise, se vérifient l'une l'autre.

La méthode par modèles (sans classe de rejet) n'utilise que les zones de contours : dans une zone de Hough mal cadrée, elle a lu un 30 comme un 70 pendant les tests (`Classifier.accepte_hough = False`).

### 3.7 Ordre et nombre de zones

Zones de contours d'abord (forme sûre), puis zones de Hough, chacune de la plus grande à la plus petite. Les doublons (recouvrement > 50 %) sont supprimés. Au plus 3 zones colorées et 1 zone claire par image : c'est le nombre maximal de passages dans le réseau.

## 4. Le réseau à 29 classes (`tools/train_cnn.py`)

Même réseau, même méthode qu'au fichier 08 ; seules les données changent.

| Donnée | Rôle |
|---|---|
| GTSRB, 43 sortes regroupées en 28 classes + AUTRE | Vraies photos de tous les panneaux du cahier des charges (tableau dans `classes.py`) |
| Panneaux dessinés : 300 par vitesse et STOP, **700 pour 90 et 110** | 90 et 110 n'existent pas dans GTSRB : ils viennent uniquement de dessins (polices différentes de celles du banc) |
| 3 000 exemples négatifs | Un quart de taches rouges, un quart de **taches bleues** (ciel, vêtements), un quart de **disques clairs** (assiette, horloge, lampe), un quart de panneaux mal cadrés |

Le cache GTSRB garde maintenant les numéros GTSRB d'origine (`cache_56_numeros.npz`) : on peut changer le regroupement des classes sans relire les 39 000 fichiers.

Commande (25 époques, environ 4 minutes sur la RTX 3050) :
```powershell
.venv\Scripts\python.exe tools\train_cnn.py --epochs 25
```

### Résultats sur le test officiel GTSRB (12 630 photos)

Précision globale : **99,47 %** (11 classes : 99,79 %). À un seuil de 0,80 : 97,1 % des images acceptées, dont 99,98 % justes.

| Classe | Lue | Classe | Lue |
|---|---|---|---|
| 20, 30, 50, 100 | 99,9 à 100 % | CEDEZ | 99,7 % |
| 60, 70, 80, 120 | 98,6 à 99,7 % | INTERDIT | 100 % |
| FIN | 99,1 % | VIRAGE_GAUCHE, VIRAGE_DROITE, ECOLE | 100 % |
| STOP | 100 % | DANGER | 99,7 % |
| Obligations (7 classes) | 100 % | DOUBLE_VIRAGE | 92,2 % |
| GIRATOIRE | 96,7 % | **PIETONS** | **51,7 %** (48 % lus DANGER) |

Les confusions qui restent sont entre panneaux de danger (piétons ou double virage lus « danger »). L'action du cahier des charges est la même pour tous ces triangles (réduire la vitesse) : sans conséquence pour le véhicule. Aucune limitation n'est confondue avec un autre type de panneau. Dans GTSRB, les photos de piétons et de danger général sont petites et se ressemblent (personnage noir ou point d'exclamation dans un triangle).

Matrice de confusion : `essai2b_gtsrb_29_classes/confusion_test.png` (supprimé) (ce réseau a depuis été remplacé par celui du Guide 17 (supprimé), appris aussi sur des photos françaises). L'ancien réseau à 11 classes est gardé dans `essai2_11_classes/` (supprimé) pour comparaison.

## 5. Résultats de la chaîne complète

### Vraies photos GTSRB (détection + réseau, une seule image)

```powershell
.venv\Scripts\python.exe tools\test_detection_gtsrb.py
.venv\Scripts\python.exe tools\test_detection_gtsrb.py --lecture
```
Résultats complets enregistrés dans `essais/detection_gtsrb_26_classes.txt` et `essais/lecture_gtsrb_reseau_29_classes.txt`.

| Mesure, 10 290 photos de 26 classes | Résultat |
|---|---|
| Panneau trouvé avec la bonne couleur et la bonne forme | **78,9 %** (fin de limitation 62,4 %) |
| Panneau lu correctement dès une image | **71,2 %** |
| Refusées (UNKNOWN, rattrapées ou non par les images suivantes) | 28,7 % |
| Confusions | 0,2 % : 9 sur 18 entre panneaux de danger ; 3 entre vitesses (80 lu 50 deux fois, 60 lu 50 une fois) |
| Fausses alertes sur 2 340 photos de panneaux hors projet | 0,21 % |

Points faibles : 120 (45 %), fin de limitation (45 %), double virage (36 %), contourner par la droite (53 %). Ce sont surtout des photos de nuit très sombres. Ces chiffres portent sur **une seule image** : dans le programme, le vote 3 sur 5 sur les images suivantes rattrape une partie des refus, tandis qu'une confusion isolée est écartée.

### Banc de synthèse

| Graine 7 | Image par image | Séquences validées | Confusions, fausses alertes |
|---|---|---|---|
| STOP, 30, 50, 70 (120 scènes chacun) | **99,6 %** | 100 %, en 3 images | 0, 0 % |
| 90, 110, CEDEZ, DANGER, OBLIG_TOUT_DROIT, INTERDIT (80 chacun) | **100 %** | 100 %, en 3 images | 0, 0 % |
| FIN dessinée | 2,5 % | 5 % | 0 |

Les dessins de cédez, danger, obligation et fin de limitation **ne servent pas à l'entraînement** : le réseau ne les a jamais vus. La fin de limitation dessinée (bandes noires épaisses) ressemble trop peu au vrai panneau, que le réseau lit à 99 % sur les photos GTSRB une fois la zone trouvée : c'est l'écart de domaine du fichier 08, dans l'autre sens.

### Temps de calcul (PC, processeur, image 640 × 480)

| Mode | Temps par image | Ce qui est fait |
|---|---|---|
| Réseau, complet | 22,6 ms | Contours rouge et bleu, 3 transformées de Hough, jusqu'à 4 passages dans le réseau |
| Réseau, `--rapide` | 8,9 ms | Sans Hough : ni fin de limitation, ni rattrapage des contours coupés |
| Modèles | 8,8 ms | Contours seulement |

Sur la Jetson Nano, le processeur est plusieurs fois plus lent : **à mesurer** avec `--log`. Si le mode complet est trop lent, `--rapide` garde toutes les familles sauf la fin de limitation.

## 6. Ce qui est envoyé au nœud central

Le central (`jetson_lit_ligne`) ne connaît que `STOP` et les nombres. `link.ligne` envoie donc :

| Lu | Ligne UART |
|---|---|
| 20 à 120, dont **90 et 110** | `SIGN,90,97` |
| STOP | `SIGN,STOP,95` |
| Tous les autres panneaux | `SIGN,NONE,0`, affichés à l'écran et écrits dans le journal |

Envoyer `SIGN,CEDEZ,95` ferait rejeter la ligne par le central. Les mots-clés à ajouter côté central sont proposés au fichier 07.

## 7. Commandes utiles

```powershell
.venv\Scripts\python.exe main.py --cnn
.venv\Scripts\python.exe main.py --cnn --rapide
.venv\Scripts\python.exe tools\evaluate.py --cnn --classes 90,110,CEDEZ,DANGER,OBLIG_TOUT_DROIT,FIN,INTERDIT --sequences 20
.venv\Scripts\python.exe -m unittest discover -s tests
```

Tests ajoutés (10 au total, tous OK) : `DetectionTest.test_couleur_et_forme` (STOP, 50, cédez, danger, obligation, fin de limitation trouvés avec la bonne couleur et la bonne forme dans au moins 9 scènes sur 10), `DetectionTest.test_scene_vide` (aucune zone sur un fond uni).

## 8. Limites et suite

- 90 et 110 ne viennent que de dessins : à vérifier en priorité avec de vrais panneaux imprimés.
- Les panneaux de danger allemands de GTSRB diffèrent un peu des panneaux français (école, piétons) ; idem pour la fin de limitation française (bande grise avec le chiffre). Photos du prototype à ajouter à l'entraînement (fichier 08, § 9).
- Fausses alertes sur un vrai décor (bureau, visage, vêtements) non mesurées : la webcam était bloquée pendant les essais 2 et 3 (fichier 09).
- Temps de calcul sur la Jetson non mesuré.
