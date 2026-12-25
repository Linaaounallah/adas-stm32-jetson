# 05 — Tests et résultats

> **Mise à jour du 07/12/2026.** Les tests unitaires passent avec le nouveau réseau (essai 9) : **10 tests OK**, les 4 tests YOLO ayant été supprimés avec YOLO. Les mesures du nouvel entraînement et la comparaison avec l'ancien réseau sont au Guide 19 § 15.9 ; les résultats bruts dans `essais/comparaison_reseaux_decoupes.txt`, `scenes_test300_par_reseau.txt` et `lecture_par_reseau.txt`.

## 1. Tests automatiques

```cmd
python -m unittest discover -s tests -v
```

| Test | Ce qu'il vérifie |
|---|---|
| `test_templates` | Chaque modèle posé sur fond blanc est reconnu ; `_INTERDIT` donne UNKNOWN |
| `test_scenes_perturbees` | 100 scènes de synthèse : au moins 75 % de bonnes lectures, aucune confusion, aucune fausse alerte sur 75 scènes négatives |
| `test_une_image_ratee_ne_remet_pas_a_zero` | Le vote valide 30 malgré une image ratée au milieu |
| `test_score_moyen` | Le score validé est la moyenne des images retenues |
| `test_format_du_noeud_central` | Les lignes respectent exactement ce que lit `jetson_lit_ligne()` du central |
| `test_envoi_periodique` | Une ligne au plus toutes les 200 ms |

| `CnnTest.test_sorties_connues_du_central` | Chaque classe du réseau donne une ligne que le central sait lire (FIN et AUTRE donnent `SIGN,NONE,0`) |
| `CnnTest.test_scenes_perturbees` | Le réseau : au moins 75 % de bonnes lectures, aucune confusion, au plus 2 fausses alertes sur 75 |

État au 02/12/2026 sur PC (Python 3.13, OpenCV 5.1) : **14 tests OK** (dont 4 pour le décodage YOLO, Guide 17 (supprimé) § 9), revérifié après le passage à YOLO. Tous les fichiers se compilent aussi avec Python 3.6 (version de JetPack 4.6).

## 2. Banc d'essai `tools/evaluate.py`

### Principe

Le banc fabrique des scènes 320 × 240 : un panneau sur un fond aléatoire (dégradé, texture ou taches de couleur dont certaines rouges), puis il dégrade l'image comme une vraie caméra.

| Variation | Plage |
|---|---|
| Taille du panneau | 55 à 150 px |
| Rotation | ±10° |
| Écrasement horizontal (perspective) | 85 à 100 % |
| Rouge du panneau | teintes et intensités variées |
| Police des chiffres | Bahnschrift (proche de la DIN des panneaux), Arial, Arial gras — **différentes de celle des modèles** |
| Luminosité | ×0,45 à ×1,3, décalage ±20 |
| Flou | σ de 0 à 1,4 px |
| Bruit | écart-type de 0 à 8 |
| Compression JPEG | qualité 45 à 92 |

Scènes négatives (doivent donner UNKNOWN) : sens interdit, bloc rouge rectangulaire, scène sans panneau.

Les réglages (`SEUIL`, `ECART`) ont été choisis sur un tirage (graine 1). Les résultats ci-dessous sont mesurés sur un **autre tirage** (graine 7), jamais utilisé pour régler : ils ne sont pas « appris par cœur ».

### Image par image (120 scènes par classe)

| Classe | ZIP d'origine | Version améliorée |
|---|---|---|
| STOP | 7,5 % | 61,7 % |
| 30 | 0,0 % | 95,8 % |
| 50 | 3,3 % | 93,3 % |
| 70 | 7,5 % | 95,8 % |
| **Moyenne** | **6,7 %** | **86,7 %** |
| Confusions (mauvaise classe) | 0 | 0 |
| Fausses alertes sur sens interdit | 15,0 % | 0 % |
| Fausses alertes sur bloc rouge et scène vide | 0 % | 0 % |

Commande : `python tools\evaluate.py` (et `--root` vers le ZIP d'origine pour la colonne de gauche).

### Séquences : panneau qui s'approche (40 séquences par classe)

10 images par séquence, le panneau passe de 50 à 140 px ; le fond, la police et l'éclairage restent les mêmes, seul le bruit change d'une image à l'autre.

| Classe | ZIP (3 images consécutives) | Amélioré (vote 3 sur 5) | Images avant validation |
|---|---|---|---|
| STOP | 17,5 % | **92,5 %** | 5,7 |
| 30 | 0,0 % | **97,5 %** | 3,3 |
| 50 | 0,0 % | **97,5 %** | 3,5 |
| 70 | 12,5 % | **97,5 %** | 3,1 |
| Validations fausses | 0 | **0** | — |

Commande : `python tools\evaluate.py --n 10 --sequences 40`.

À 15 images par seconde, 3 à 6 images représentent 0,2 à 0,4 s entre l'apparition du panneau et sa validation.

### Temps de calcul

2,6 ms par image 320 × 240 sur le PC de développement. **Non mesuré sur la Jetson** : son processeur est plusieurs fois plus lent et la caméra livre du 640 × 480. Mesurer avec `python3 main.py --csi --log mesures.csv` (colonnes `reconnaissance_ms` et `fps`).

### Comparaison avec le réseau de neurones

Résultats complets et explications dans le fichier 08, § 6. En résumé, sur le même banc (graine 7) : 93,8 % image par image contre 86,7 %, séquences 97,5 % pour chaque classe, validation en 3 images au lieu de 3 à 6, 0 confusion. Le réseau lit 99,8 % des 12 630 photos réelles du test GTSRB.

### Après la correction de la détection (fichier 09)

| Banc de synthèse, graine 7 | Modèles | Réseau |
|---|---|---|
| Image par image | 86,7 % → **88,8 %** | 93,8 % → **98,5 %** |
| Séquences validées | 92,5 à 97,5 % (30 : 92,5 %) | **100 %** |
| Confusions, fausses alertes | 0, 0 % | 0, 0 % |

Sur les vraies photos GTSRB, la chaîne complète passe de 16,1 % à **75,7 %** de panneaux lus dès une seule image avec le réseau (fichier 09).

### Avec tous les panneaux du cahier des charges (fichier 10)

| Mesure | Résultat |
|---|---|
| Tests automatiques | 14 tests, tous OK (dont 4 pour YOLO) |
| Réseau à 29 classes, test officiel GTSRB | 99,47 % (piétons 51,7 %, lus « danger ») |
| Détection, 10 290 vraies photos de 26 classes | 78,9 % trouvés avec la bonne couleur et la bonne forme |
| Banc de synthèse STOP, 30, 50, 70 | 99,6 % image par image, 100 % des séquences |
| Banc de synthèse 90, 110, cédez, danger, obligation tout droit, sens interdit | 100 % image par image et en séquence |
| Fin de limitation dessinée | 2,5 % (dessin trop éloigné du vrai panneau, voir fichier 10) |

## 3. Limites honnêtes

- Les scènes sont des images de synthèse. Elles imitent les défauts d'une caméra mais pas tout : reflets sur papier glacé, panneau partiellement caché, contre-jour fort, flou de bougé. **Ce banc a caché un défaut majeur** : la détection ne trouvait que 16 % des panneaux sur de vraies photos (fichier 09). Toute modification doit désormais être vérifiée aussi avec `tools/test_detection_gtsrb.py`.
- Le STOP reste la classe la plus difficile image par image (61,7 %). Le vote compense (92,5 % sur séquence), mais c'est la première chose à vérifier avec de vrais panneaux.
- Les modèles et les panneaux de test sont dessinés par ordinateur. Un panneau imprimé en couleur sur une imprimante de bureau a un rouge différent : régler éventuellement les seuils HSV (fichier 06).

## 4. Campagne à faire avec le prototype (EXG-61)

| Paramètre | Valeurs proposées |
|---|---|
| Distance caméra–panneau | 20, 40, 60 cm |
| Angle | 0°, 20°, 40° |
| Éclairage | jour, néon, faible lumière |
| Répétitions | 20 présentations par panneau et par condition |
| Scène sans panneau | 2 minutes, pour compter les fausses alertes |

Enregistrer chaque essai avec `--log`, puis calculer dans un tableur : taux de validation correcte par classe, confusions, fausses alertes, délai entre l'apparition du panneau et la première ligne `SIGN` correcte.
