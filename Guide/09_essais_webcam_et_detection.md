# 09 — Essais webcam, diagnostic sur vraies photos et correction de la détection

Ce fichier raconte, dans l'ordre, les essais faits le 02/12/2026 avec la webcam du PC, ce qu'ils ont révélé, comment le défaut a été trouvé et corrigé, et les mesures avant/après. Il sert aussi de méthode : c'est la démarche à refaire avec la caméra du prototype.

## 1. Essai webcam n° 1

Commande, depuis `JetsonNano` :
```powershell
.venv\Scripts\python.exe main.py --cnn --log webcam_cnn.csv
```
Panneaux affichés sur un téléphone devant la webcam. Journal gardé dans `essais/webcam_essai1.csv`.

| Mesure | Résultat |
|---|---|
| Durée, images | 264 s, 7 910 images |
| STOP présenté | lu sur 401 images sur 415 (97 %), confiance 0,93 à 0,98 |
| Délai entre première lecture et validation | 140 ms |
| Fausse validation | aucune |
| Lecture fausse isolée | « 20 » sur 2 images, écartée par le vote |
| Temps de reconnaissance sur PC | 5,8 ms (médiane), environ 60 images/s |
| Autres panneaux | **rien de validé pendant 200 s** |

Le journal de l'époque ne permettait pas de savoir pourquoi : aucune zone rouge trouvée, ou zone refusée par le réseau ? Le score enregistré valait 0 dans les deux cas.

## 2. Outils de diagnostic ajoutés

**Journal enrichi** (`main.py --log`) : trois colonnes de plus.

| Colonne | Contenu |
|---|---|
| `zones` | Nombre de zones rouges candidates trouvées dans l'image |
| `choix_zone1` | Classe préférée du classifieur pour la plus grande zone, **même s'il la refuse** |
| `score_zone1` | Probabilité (réseau) ou corrélation (modèles) de ce choix |

**Option `--zones dossier`** : enregistre deux découpes par seconde, nommées `<label>_<score>_<temps>.png`. On voit exactement ce que le classifieur a reçu. Ces images serviront aussi à entraîner le réseau sur la vraie caméra (fichier 08, § 9).

```powershell
.venv\Scripts\python.exe main.py --cnn --log essai.csv --zones zones_essai
```

## 3. Essai webcam n° 2

Même commande avec les outils de diagnostic (`essais/webcam_essai2.csv`) : 1 973 images, **0 zone rouge trouvée sur toutes les images**.

**Explication trouvée plus tard** : la fenêtre affichait une image grise avec un cadenas. C'est l'image que Windows envoie quand la webcam est bloquée (touche caméra du clavier, cache coulissant, réglage « Confidentialité et sécurité → Caméra », ou caméra prise par une autre application). L'essai n° 2 et l'essai n° 3 (`essais/webcam_essai3.csv`, 566 s) n'ont donc vu **aucun panneau** : leurs chiffres ne mesurent pas la détection.

Pour que cela ne se reproduise pas sans qu'on le voie, `main.py` affiche maintenant `ATTENTION : image uniforme depuis 2 s, camera bloquee ou masquee ?` quand l'écart-type des pixels reste sous 4 pendant 60 images.

L'essai n° 2 a quand même eu une utilité : il a conduit à mesurer la détection sur de vraies photos (§ 4), et cette mesure, indépendante de la webcam, a révélé un vrai défaut.

## 4. Mesure de la détection sur de vraies photos

Pour mesurer sans dépendre de la webcam, nouvel outil `tools/test_detection_gtsrb.py`. Il prend les photos réelles du test GTSRB (déjà téléchargé pour l'entraînement), agrandit chaque panneau à environ 100 pixels, l'entoure de bord prolongé pour simuler une scène, lance la détection du programme et dit si le panneau est trouvé. Sinon, il donne la cause :

| Cause | Signification |
|---|---|
| `pas_de_rouge` | Moins de 5 % du panneau dans le masque rouge |
| `trop_petit` | Zone plus petite que `TAILLE_MIN` |
| `proportions` | Zone trop allongée : l'anneau touche un autre objet |
| `pas_rond` | Zone refusée par le critère de forme |
| `mal_placee` | Une zone existe mais ne recouvre pas le panneau |

```powershell
.venv\Scripts\python.exe tools\test_detection_gtsrb.py
.venv\Scripts\python.exe tools\test_detection_gtsrb.py --exemples diag
```
La seconde commande enregistre, pour chaque cause, quelques photos ratées à côté de leur masque rouge.

Résultat avec la détection d'alors, sur les 4 440 photos de vitesses et de STOP : **16,4 % des panneaux trouvés**. Causes : `pas_rond` 1 807, `pas_de_rouge` 1 154, `proportions` 500, `mal_placee` 250.

Ce que montrent les photos ratées :

1. **`pas_rond`** : l'anneau rouge est bien dans le masque, mais son bord est dentelé (pixels, bruit, compression). Le critère de rondeur 4π·aire/périmètre² dépend du périmètre, gonflé par les dents : un vrai cercle tombait sous 0,80. Sur les dessins du banc de synthèse, les bords étaient lisses, d'où un défaut invisible.
2. **`pas_de_rouge`** : panneaux à l'ombre, de nuit ou en contre-jour, dont le rouge reste sous S ≥ 70 ou V ≥ 50.
3. **`proportions`, `mal_placee`** : l'anneau touche un poteau, un toit rouge ou une zone sombre, et le contour devient une forme quelconque.

Le banc de synthèse (fichier 05) donnait 86,7 % de lectures correctes alors que, sur vraies photos, le panneau n'était même pas trouvé dans 84 % des cas. Leçon : **un banc de synthèse ne suffit pas, il faut toujours une mesure sur de vraies images.**

## 5. Variantes essayées

Sur 150 photos par classe (1 350 photos), même outil :

| Variante | Panneaux trouvés | Remarque |
|---|---|---|
| Détection d'origine | 17,4 % | |
| Forme jugée sur l'enveloppe convexe | 48,5 % | corrige `pas_rond` |
| + disque blanc intérieur | 58,6 % | corrige une partie de `proportions` |
| + S ≥ 50, V ≥ 30 | 72,5 % | |
| + S ≥ 70, V ≥ 30 | 70,1 % | |
| + S ≥ 60, V ≥ 30 | 71,6 % | |
| **+ S ≥ 60, V ≥ 25 (retenu)** | **77,3 %** | |
| + S ≥ 40, V ≥ 25 | 77,9 % | rejeté : la peau (visage devant la webcam) passerait le seuil |
| + mesure « rouge relatif » (le rouge nettement au-dessus du vert et du bleu) | 77,2 % | rejeté : la peau passe aussi, et le code est plus long |

Ce qui a été retenu, dans `image_processing/red_detection.py` (détails au fichier 03, § 2) :

1. **Critère de forme sur l'enveloppe convexe** : surface de l'enveloppe divisée par celle du plus petit cercle qui l'entoure, au moins 0,70. Disque 1,0 ; octogone 0,90 ; carré 0,64.
2. **Disque blanc intérieur** : `cv2.RETR_CCOMP` donne aussi les trous du masque. Un trou rond est le disque blanc d'une limitation ; la zone vaut 1,45 fois son diamètre. Il reste net même quand l'anneau touche autre chose.
3. **Seuils** S ≥ 60 et V ≥ 25.
4. **Doublons** : l'anneau et son trou donnent la même zone, gardée une fois.

## 6. Résultats avant/après

### Détection seule, 4 440 vraies photos GTSRB

| Classe | 20 | 30 | 50 | 60 | 70 | 80 | 100 | 120 | STOP | Total |
|---|---|---|---|---|---|---|---|---|---|---|
| Avant (%) | 25,0 | 32,5 | 12,8 | 12,9 | 7,3 | 19,5 | 10,2 | 6,0 | 30,4 | **16,4** |
| Après (%) | 86,7 | 92,8 | 88,1 | 76,4 | 73,5 | 86,7 | 68,9 | 54,4 | 74,8 | **79,1** |

### Chaîne complète (détection + lecture), une seule image

```powershell
.venv\Scripts\python.exe tools\test_detection_gtsrb.py --lecture
.venv\Scripts\python.exe tools\test_detection_gtsrb.py --lecture --modeles
```

| Vraies photos GTSRB | Réseau avant | Réseau après | Modèles avant | Modèles après |
|---|---|---|---|---|
| Panneaux lus correctement (4 440) | 16,1 % | **75,7 %** | 6,4 % | 20,8 % |
| Vitesse lue à la place d'une autre | 0 | 1 | 128 | **391** |
| Fausse alerte sur 8 190 photos d'autres panneaux | 0 % | 0,06 % | 0 % | 0,11 % |

Ces chiffres portent sur **une seule image**. Dans le programme, le vote 3 sur 5 se fait sur des images successives du même panneau, ce qui augmente la part de panneaux validés.

La méthode par modèles n'a de modèle que pour 30, 50 et 70. Sur vraies photos, un 80 est lu comme une autre vitesse 210 fois sur 630, un 60 77 fois sur 450. Ce n'est pas un défaut de la détection : plus la détection trouve de panneaux, plus ces erreurs apparaissent. Avec le réseau, la même photo donne 80 ou `UNKNOWN`.

### Banc de synthèse (pas de régression)

| Graine 7, 120 scènes par classe | Modèles avant | Modèles après | Réseau avant | Réseau après |
|---|---|---|---|---|
| Image par image | 86,7 % | 88,8 % | 93,8 % | **98,5 %** |
| STOP | 61,7 % | 73,3 % | 87,5 % | **95,0 %** |
| 30 | 95,8 % | 82,5 % | 96,7 % | **100 %** |
| Séquences validées | 92,5 à 97,5 % | 92,5 à 97,5 % | 97,5 % | **100 %** |
| Confusions, fausses alertes | 0, 0 % | 0, 0 % | 0, 0,3 % | 0, 0 % |

Seule baisse : le 30 avec la méthode par modèles (95,8 → 82,5 % image par image, 97,5 → 92,5 % en séquence). Les 8 tests automatiques passent.

## 7. Limites

- Les photos GTSRB sont agrandies puis entourées de bord prolongé : la scène autour du panneau n'est pas une vraie scène. Les fausses alertes sur un décor réel (visage, vêtements rouges, objets du bureau) ne sont pas encore mesurées.
- Le 120 reste la classe la plus difficile à trouver (54 %) : beaucoup de photos de nuit dans GTSRB pour ce panneau.
- Un écran de téléphone n'est pas un panneau imprimé : reflets, moirage, rouge plus vif.
- Rien n'est encore mesuré sur la Jetson ni avec la caméra du prototype.

## 8. Prochain essai webcam

```powershell
.venv\Scripts\python.exe main.py --cnn --log essais\webcam_essai3.csv --zones essais\zones_essai3
```
Présenter dans l'ordre, environ 10 s chacun, téléphone immobile à 30–50 cm : 50, 80, 30, STOP, un objet rouge, puis le visage seul devant la caméra (fausses alertes). Fermer avec **q**. Le journal et les découpes permettent de refaire l'analyse ci-dessus.
