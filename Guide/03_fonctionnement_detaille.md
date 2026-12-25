# 03 — Fonctionnement détaillé

> **Mise à jour du 02/12/2026 (soir).** Ce fichier décrit la chaîne d'origine, centrée sur le rouge et la méthode par modèles. Depuis, la détection cherche aussi le bleu et les disques clairs, reconnaît les triangles et utilise la transformée de Hough (`image_processing/detection.py`) ; `red_detection.py` ne sert plus qu'aux outils. Voir le fichier 10 pour la détection actuelle et le contrôle de cohérence avec le réseau. Les étapes [3] à [8] ci-dessous restent valables.

```
image caméra
   │
   ▼
[1] masque rouge (detect_red) ──► [2] zones candidates (candidates)
                                         │  jusqu'à 3 zones, la plus grande d'abord
                                         ▼
                                 [3] intérieur du panneau (interieur)
                                         ▼
                                 [4] contenu : chiffres ou lettres (signature)
                                         ▼
                                 [5] comparaison aux modèles (Classifier.scores)
                                         ▼
                                 [6] décision image : label ou UNKNOWN (predict)
                                         ▼
                                 [7] vote sur 5 images (Vote)
                                         ▼
                                 [8] ligne UART toutes les 200 ms (Link)
```

## [1] Masque rouge — `image_processing/red_detection.py`, `detect_red`

| Opération | Pourquoi |
|---|---|
| Flou gaussien 5 × 5 | Réduit le bruit du capteur avant de seuiller |
| Passage en HSV | La teinte (H) sépare la couleur de l'éclairage (V) : un rouge sombre reste rouge |
| CLAHE sur V | Égalisation locale du contraste : un panneau à l'ombre redevient assez lumineux pour passer le seuil |
| Deux plages de teinte : 0–12 et 160–179 | Le rouge est à cheval sur 0 et 180 dans le cercle des teintes d'OpenCV |
| Saturation ≥ 60, luminosité ≥ 25 | Exclut le gris, le blanc et le noir. Seuils réglés sur les vraies photos GTSRB (fichier 09) : ils gardent les panneaux ternes, à l'ombre ou en contre-jour. La saturation ne descend pas sous 60 pour limiter les tons de peau. Elle ne les supprime pas : une peau claire (R, V, B) = (230, 190, 170) donne H = 10, S = 67 et passe le masque. Ce sont ensuite la forme, la lecture (classe AUTRE du réseau, seuils) et le vote qui l'écartent |
| Ouverture morphologique (noyau elliptique 5 × 5) | Efface les petits points rouges isolés |
| Fermeture morphologique | Referme les trous de l'anneau rouge (reflet, chiffre qui touche l'anneau) |

## [2] Zones candidates — `candidates`

Version du 02/12/2026 après les essais webcam (fichier 09). Deux sortes de contours sont examinées.

**Contours extérieurs** (panneau entier : STOP plein, anneau rouge isolé) :

| Filtre | Valeur | Pourquoi |
|---|---|---|
| Plus petit côté ≥ 24 px | `TAILLE_MIN` | En dessous, les chiffres ne sont pas lisibles |
| Rapport largeur/hauteur entre 0,7 et 1,4 | `proportions_ok` | Un panneau rond ou octogonal est à peu près carré, même vu de biais |
| Remplissage ≥ 0,70 | `REMPLISSAGE_MIN`, fonction `rond` | Surface de l'**enveloppe convexe** du contour divisée par la surface du plus petit cercle qui l'entoure : 1 pour un disque, 0,90 pour un octogone, 0,64 pour un carré, 0,41 pour un triangle |
| Zone carrée, 8 % de marge | `MARGE` | L'anneau rouge entier reste dans la zone découpée |

Pourquoi l'enveloppe convexe : l'ancienne formule de rondeur (4π·aire/périmètre²) fonctionnait sur les dessins aux bords lisses, mais sur une vraie photo le bord du masque est dentelé. Le périmètre mesuré est alors gonflé et un vrai panneau rond était refusé. L'enveloppe convexe efface ces dents.

**Trous dans le rouge** (le disque blanc d'une limitation de vitesse), obtenus avec `cv2.RETR_CCOMP` qui donne aussi les contours intérieurs :

| Filtre | Valeur | Pourquoi |
|---|---|---|
| Plus petit côté ≥ 0,6 × 24 px | — | Le disque intérieur est plus petit que le panneau |
| Proportions et remplissage ≥ 0,75 | — | Le disque blanc est bien rond |
| Zone = 1,45 × le diamètre du trou | `ANNEAU` | Ajoute l'anneau rouge (rayon extérieur ≈ 1,25 × rayon intérieur) et la marge |

Pourquoi les trous : sur une vraie photo, l'anneau rouge touche souvent un autre objet rouge ou sombre (poteau, toit, second panneau). Le contour extérieur devient alors une forme quelconque, refusée. Le disque blanc intérieur, lui, reste rond et bien séparé.

Les zones qui se recouvrent à plus de 50 % (l'anneau et son trou donnent la même zone) ne sont gardées qu'une fois.

Le ZIP ne classait que la plus grande zone. Ici, jusqu'à 3 zones sont essayées, de la plus grande à la plus petite : un objet rouge plus gros que le panneau ne le masque plus.

## [3] Intérieur du panneau — `road_sign_recognition/classifier.py`, `interieur`

La zone est mise à 96 × 96 pixels. On recalcule le masque rouge dans cette zone, on prend le plus grand contour et son **enveloppe convexe** : c'est le contour extérieur du panneau (cercle ou octogone), même si l'anneau est interrompu. Cette enveloppe est rétrécie d'environ 6 pixels (érosion) pour exclure l'anneau rouge et le liseré blanc du STOP. Si aucun rouge n'est trouvé, on prend un disque central par défaut.

Pourquoi ne pas prendre simplement un disque fixe ? Parce que la boîte détectée n'est jamais exactement centrée ni de la bonne taille : un disque fixe coupait les chiffres ou englobait l'anneau. Mesurer la forme réelle supprime ce problème.

## [4] Contenu du panneau — `signature`

1. **Type de fond** : si plus de la moitié de l'intérieur est rouge, c'est un panneau à fond rouge (STOP, sens interdit) ; sinon un panneau à fond blanc (limitation).
2. **Seuil automatique d'Otsu**, calculé uniquement sur l'intérieur. Otsu choisit le seuil qui sépare au mieux les deux populations de pixels (fond et caractères). Comme il est recalculé à chaque image, il suit l'éclairage. Le ZIP utilisait un seuil fixe (gris > 160) : une image un peu sombre faisait tout basculer.
3. **Polarité** : sur fond blanc, les caractères sont les pixels sombres (et non rouges) ; sur fond rouge, ce sont les pixels clairs.
4. **Nettoyage** (`nettoie`) : sur fond rouge, tout morceau qui touche le bord de l'intérieur est un reste du liseré blanc et il est effacé ; ensuite, tout morceau plus petit que 20 % du plus gros est du bruit ou un reflet et il est effacé.
5. **Recadrage** sur les caractères, cadre de 15 % ajouté (sinon une barre pleine de sens interdit deviendrait une image uniforme), mise à la taille fixe 40 × 24, léger flou (σ = 1,5 px).

Le recadrage rend la signature indépendante de la distance et de la position du panneau. Le flou absorbe les différences d'épaisseur de trait et de police entre les modèles et un panneau réel imprimé.

## [5] Comparaison — `Classifier.scores`

Chaque modèle de `dataset/templates` est passé dans exactement la même chaîne ([2] à [4]) au démarrage, sous 5 angles (−8°, −4°, 0°, 4°, 8°). La signature de la zone est comparée à chaque modèle par **corrélation normalisée** (`cv2.matchTemplate`, méthode `TM_CCOEFF_NORMED`) avec une tolérance de ±2 pixels de décalage. La corrélation vaut 1 pour deux images identiques, 0 pour deux images sans rapport ; elle ne dépend pas de la luminosité moyenne.

Un panneau à fond blanc n'est comparé qu'aux modèles à fond blanc, et inversement : un STOP ne peut jamais être pris pour une limitation.

## [6] Décision sur une image — `predict`

| Règle | Valeur | Effet |
|---|---|---|
| Meilleure corrélation ≥ `SEUIL` | 0,55 | Refuse ce qui ne ressemble à aucun modèle |
| Avance sur la deuxième classe ≥ `ECART` | 0,05 | Refuse les cas ambigus (30 / 50 par exemple) plutôt que de risquer une mauvaise vitesse |
| Modèle gagnant dont le nom commence par `_` | `_INTERDIT` | Modèle de rejet : la zone est déclarée UNKNOWN |

Le score renvoyé est la corrélation. **Ce n'est pas une probabilité** : c'est une mesure de ressemblance entre 0 et 1.

## [7] Vote — `road_sign_recognition/vote.py`

Les 5 derniers résultats sont gardés. Une classe est **validée** si elle apparaît au moins 3 fois parmi eux ; son score est la moyenne de ses scores. Sinon le résultat est `NONE`.

Le ZIP exigeait 3 images identiques **consécutives** : une seule image ratée remettait le compteur à zéro. Sur un panneau qui s'approche, le vote valide la bonne classe dans 92,5 à 97,5 % des séquences, contre 0 à 17,5 % (fichier 05).

## [8] Envoi UART — `uart_communication/link.py`

Format attendu par le nœud central (`decision.c`, fonction `jetson_lit_ligne`) :

| Ligne | Sens |
|---|---|
| `SIGN,30,97` | limitation 30 km/h, confiance 97 % |
| `SIGN,STOP,95` | STOP |
| `SIGN,NONE,0` | rien de validé |

Une ligne part toutes les 200 ms, même quand rien n'est vu. Raison : le central déclare la Jetson perdue au bout de 1 s de silence (`TIMEOUT_JETSON_MS`) et passe alors en vitesse dégradée. `SIGN,NONE,0` sert donc de heartbeat. Il sert aussi au central à savoir que le STOP a quitté le champ : le STOP suivant sera bien pris en compte.

La confiance envoyée est la corrélation × 100, arrondie. Le central ignore les panneaux en dessous de 70 (`CONFIANCE_MIN`).

## Ce que le code ne fait pas (volontairement)

- Il ne fait que signaler le panneau au nœud central.
- Il ne lit que les panneaux à bord rouge. Le panneau « fin de limitation » (gris et noir, sans rouge) n'est pas vu : voir le fichier 07.
- Il ne contient pas de réseau de neurones entraîné. C'est une méthode de traitement d'image classique ; le fichier 07 explique comment le passage à un CNN pourrait se faire sans changer le reste.
